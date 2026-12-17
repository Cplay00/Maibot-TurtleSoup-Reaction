"""决策 Provider：Jev（系统一 API）与 Maibot-LLM 降级模拟，可按 config 切换。

两个实现返回同一形状：{answers, usage, output_len}——answers 的后处理
（枚举校验/锁存/星级）统一在 judge.py，对 Provider 无感。

降级 Provider 的泄题防线（PLAN §3.4 / COOP §3.2）：
1. P0 强不变量：模型自由文本【永不】进入发送管道与玩家可见面——本 Provider
   返回值只携带 answers（枚举+数值）与 output_len，原始文本在解析后立即丢弃；
2. 解析失败的原始输出只记 output_len/error_kind（调用方负责）；
3. state 是否含汤底由 fallback_state_truth 配置控制（默认 include，因 P0
   不变量已使泄题路径架构性不存在；exclude 供高安全部署）。
"""

from __future__ import annotations

import json
from typing import Any

from .client import SystemOneClient, SystemOneError

# 批 C #11：唯一允许的兜底指令头。刻意保持**极简且带辨识标记**——
# 它只保证"能拿到 JSON"，绝不假装自己是一份完整判定规则。这样一旦线上真的
# 落到这条路径，判定质量下降会立刻在日志/准确率上可见，而不是被一份
# 看起来像样的旧指令头掩盖（那正是删除两份硬编码常量的原因）。
_MINIMAL_HEADER = (
    "【降级指令头：prompts.json 的判定指令未能加载】\n"
    "你是海龟汤游戏的判定引擎。根据给定上下文对每个问题作出判断。"
    "只输出一个 JSON 对象，形如 {\"answers\": {<问题id>: <答案>}}，不要输出任何其他文字。"
    "noul 类型输出 0~1 的数字；choice 类型从该题 criteria 的键中选一个，"
    "并给出 confidence（0~1 小数）。"
)


class DecisionProviderBase:
    """Provider 协议：judge(state, questions) -> {answers, usage, output_len}。"""

    # 该 Provider 是否【保证】为 choice 类问题产出 confidence。
    # Jev（系统一）原生返回 confidence；降级 Provider 依赖提示词约束，模型可能不遵守。
    # judge.py 的低置信兜底只在 guarantees_confidence=True 时把「缺 confidence」当作
    # 异常；否则缺置信按「无从判断，不触发兜底」处理（避免把整局判定都打成 ❔）。
    guarantees_confidence: bool = False

    # Round 28：是否允许 judge.py 在四问不成立时**再发一次请求**（加严格试）。
    # 用户 2026-11-12 要求主通道"只调用一次"——maibot_llm 关掉本项后，一次判定
    # 最多一次模型调用（provider 内部重试也同步关掉），失败直接按 ❔ 兜底。
    # Jev 保持 True：它极少触发重试，且重试几乎不增加玩家可感知延迟。
    allows_retry: bool = True

    async def judge(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError


class JevProvider(DecisionProviderBase):
    """系统一（Jev/TypeSafe）原生 Provider：state 可安全携带汤底（模型只出决策）。"""

    guarantees_confidence = True

    def __init__(self, client: SystemOneClient | None) -> None:
        self._client = client

    async def judge(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise SystemOneError("invalid_request", "Jev 配置不完整")
        return await self._client.query(state, questions)

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()


def _clamp_int(value: Any) -> int:
    """把不可信数值收敛为非负整数；非法/负数/布尔一律 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    try:
        number = int(value)
    except (OverflowError, ValueError, TypeError):
        return 0
    return max(0, number)


def _classify_host_error(error: Any) -> str:
    """把宿主返回的 error 归一成稳定的错误类别（SEC-010）。

    只产出固定枚举字符串，**绝不携带原始文本**——宿主 error 里可能含上游
    响应体（甚至回显 prompt 片段），那是 P0 红线禁止外泄的内容。
    """
    text = str(error or "").lower()
    if not text:
        return "host_error"
    if "429" in text or "rate" in text or "limit" in text or "quota" in text:
        return "rate_limited"
    if "401" in text or "403" in text or "auth" in text or "unauthorized" in text:
        return "auth_failed"
    if "404" in text or "not found" in text or "model" in text and "exist" in text:
        return "model_not_found"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    return "host_error"


# 这些宿主错误重试没有意义，只会多打一次（也可能放大限流）。
_NON_RETRYABLE_HOST_ERRORS = frozenset({"auth_failed", "model_not_found"})


def _extract_usage_stats(result: Any) -> dict[str, int]:
    """从 Host 的 llm.generate 返回里取用量与缓存命中（Round 29）。

    Host 侧 `to_capability_payload()` 透传的字段：
      prompt_tokens / completion_tokens / total_tokens
      prompt_cache_hit_tokens / prompt_cache_miss_tokens

    取不到一律记 0（不影响判定流程）。
    """
    if not isinstance(result, dict):
        return {"prompt_tokens": 0, "completion_tokens": 0,
                "cache_hit_tokens": 0, "cache_miss_tokens": 0}
    return {
        "prompt_tokens": _clamp_int(result.get("prompt_tokens")),
        "completion_tokens": _clamp_int(result.get("completion_tokens")),
        "cache_hit_tokens": _clamp_int(result.get("prompt_cache_hit_tokens")),
        "cache_miss_tokens": _clamp_int(result.get("prompt_cache_miss_tokens")),
    }


def _empty_response_kind(stats: dict[str, int]) -> str:
    """空响应时区分根因（Round 29 / B 项）。
    部分推理模型会把输出额度全用在 reasoning_content，正文为空。
    后者若只报 "empty_response"，从日志完全看不出是「额度被思考吃光」，
    因此单独给一个 error_kind，便于运维判断该调大 max_tokens 还是换模型。

    判断依据（无法直接拿到 reasoning_tokens 时的保守推断）：
      completion_tokens 已用满且 > 0 ⇒ 大概率是被截断在思考阶段。
    """
    completion = stats.get("completion_tokens", 0)
    # max_tokens 未知（不在 stats 里），只用「有产出但正文为空」这个特征。
    # Host 若未透传 completion_tokens（=0），则退回通用错误。
    if completion > 0:
        return "reasoning_exhausted"
    return "empty_response"


class MaibotLLMProvider(DecisionProviderBase):
    """降级 Provider：ctx.llm.generate + 受控 JSON 输出模拟同一判定协议。

    枚举/数值的最终校验在 judge.py 统一执行；本类只负责产出结构化 JSON
    与五层容错解析，解析后原始文本立即丢弃（P0）。
    instruction_header 必须由 prompts.json 的 judge_direct / judge_escalation 注入。

    Round 28：主通道（provider=maibot_llm）构造时传 max_attempts=1 且
    allows_retry=False，保证一次判定最多一次模型调用（用户要求"只调用一次"）。

    Round 31 批 C（#11）：**删除了两份硬编码指令头**。此前
    `_DIRECT_INSTRUCTION_HEADER` 是 R28 的短稿（1311 字），而 prompts.json 的
    `judge_direct` 是后来扩写并实测调优过的版本（1893 字）——两份并存意味着
    "prompts 加载异常时会静默降级到一份从未在基准上验证过的弱提示词"，且日志里
    看不出任何异常。现在只有 prompts.json 一个来源；缺失时用 `_MINIMAL_HEADER`
    并在 prompt 里留下可辨识标记，绝不再悄悄换成"看起来完整"的另一份。
    """

    def __init__(
        self,
        ctx,
        *,
        task_name: str,
        model_name: str,
        temperature: float | None,
        max_tokens: int,
        rpc_timeout_ms: int = 120000,
        state_truth_mode: str,  # "include" | "exclude"
        instruction_header: str = "",
        max_attempts: int = 2,
    ) -> None:
        self._ctx = ctx
        self._task_name = task_name
        self._model_name = model_name
        self._temperature = temperature  # None ⇒ 调用时不传该参数（Round 6）
        self._max_tokens = max_tokens
        self._rpc_timeout_ms = rpc_timeout_ms  # 放宽插件→宿主 RPC 等待（Round 6 P0 同源问题）
        self._state_truth_mode = state_truth_mode
        # 批 C #11：空 header 不再回落一份"完整但未经验证"的指令头。
        self._instruction_header = instruction_header or _MINIMAL_HEADER
        # Round 28：主通道（maibot_llm）设为 1——用户要求"只调用一次"。
        # 升级通道仍保留 2：它本身只是补救路径，多打一次换来可用结果更划算。
        self._max_attempts = max(1, int(max_attempts))

    # Round 28：主通道单次调用时置 False（见 MaibotLLMProvider 类文档）。
    allows_retry: bool = True

    # Round 28：主通道（maibot_llm）专用——不重试 + 由调用方注入 judge_direct。
    @classmethod
    def for_direct_judgment(
        cls, ctx, *, instruction_header: str = "", **kwargs,
    ) -> MaibotLLMProvider:
        """构造"唯一一次机会"的主通道 Provider：不重试、使用注入的完整指令头。"""
        provider = cls(ctx, instruction_header=instruction_header, max_attempts=1, **kwargs)
        provider.allows_retry = False
        return provider

    # ── 前缀缓存排布（Round 28）────────────────────────────────
    # 实测（2-3 微光手印，真实题目）：一次 request ≈ 4306 字，其中
    #   指令头 1889 + 题目固定段 458 + questions 定义 1601 = 3948 字是稳定的（91%）
    #   易变段（玩家发言/历史/进度）仅 124 字
    # 旧排布把 player_message 放在 state JSON 中间，导致其后 1601 字的 questions
    # 全部落在"变化点"之后 ⇒ 前缀缓存零命中。
    #
    # 新排布：稳定段全部前置且**字节级稳定**，易变段一律放最后：
    #   ①指令头 ②题目固定段 ③questions 定义 ④易变段（发言/历史/进度）
    # 这样同一道题内，除易变段外的 91% 每次都是相同前缀，可被上游缓存复用。
    #
    # 稳定性要求（勿破坏）：
    #   · 稳定段里绝不能出现任何随请求变化的值（时间戳、随机数、请求 id）；
    #   · 字典字段顺序固定（Python 3.7+ 保序，但组装时必须显式按固定顺序取值）；
    #   · 易变段的字段顺序也要固定，否则同一条发言两次请求的前缀也可能不同。
    _STABLE_STATE_KEYS = ("background", "world_rules", "surface", "key_clues", "truth")
    _VOLATILE_STATE_KEYS = ("revealed_hints", "revealed_guidances",
                            "confirmed_clue_indices", "recent_qa", "player_message")

    def _build_prompt(self, state: dict[str, Any], questions: dict[str, Any]) -> str:
        state_view = dict(state) if isinstance(state, dict) else {"state": state}
        if self._state_truth_mode == "exclude":
            state_view.pop("truth", None)  # 高安全部署：降级判定根本不见汤底

        # 线索类问题（clue_N）随「已确认线索」变化——它们一出现/消失，整段就会漂移。
        # 因此把 questions 拆成两段：稳定定义段（四问+praise）+ 易变线索段。
        # 实测：四问+praise 定义约 1601 字，是主体；线索问题通常 1~5 条。
        stable_questions = {k: v for k, v in questions.items() if not k.startswith("clue_")}
        volatile_questions = {k: v for k, v in questions.items() if k.startswith("clue_")}

        # ① 指令头（完全稳定）
        # ② 题目固定段（同题内完全稳定，逐字段按固定顺序写入）
        stable_lines: list[str] = []
        for key in self._STABLE_STATE_KEYS:
            if key in state_view:
                value = json.dumps(state_view[key], ensure_ascii=False)
                stable_lines.append(f"{key}: {value}")
        # ③ 稳定的 questions 定义（四问 + praise）
        questions_json = json.dumps(stable_questions, ensure_ascii=False)
        # ④ 易变段（放最后）：线索问题 + 随发言/进度变化的状态
        volatile_lines: list[str] = []
        if volatile_questions:
            volatile_lines.append(
                "clue_questions: " + json.dumps(volatile_questions, ensure_ascii=False)
            )
        for key in self._VOLATILE_STATE_KEYS:
            if key in state_view:
                value = json.dumps(state_view[key], ensure_ascii=False)
                volatile_lines.append(f"{key}: {value}")
        # 兜底：未在上述两类里的自定义字段（保持确定性顺序）
        known = set(self._STABLE_STATE_KEYS) | set(self._VOLATILE_STATE_KEYS)
        for key in sorted(state_view):
            if key not in known:
                value = json.dumps(state_view[key], ensure_ascii=False)
                volatile_lines.append(f"{key}: {value}")

        return (
            f"{self._instruction_header}\n\n"
            "【题目背景与真相】\n"
            + ("\n".join(stable_lines) if stable_lines else "（无）") + "\n\n"
            "【问题集 questions】\n" + questions_json + "\n\n"
            "【本次待判定内容】\n"
            + ("\n".join(volatile_lines) if volatile_lines else "（无）") + "\n\n"
            "再次强调：只输出 {\"answers\": {…}} 一个 JSON 对象；"
            "choice 的答案必须是 criteria 中存在的键名，并附 confidence（0~1 小数）；"
            "noul 输出 0~1 数字。"
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        """精简容错解析：剥代码围栏 → 首尾大括号截取 → json.loads。"""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            cleaned = cleaned.removeprefix("json")
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("输出中不存在 JSON 对象")
        return json.loads(cleaned[start : end + 1])

    async def judge(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        prompt = self._build_prompt(state, questions)
        last_error = ""
        # Round 29：跨重试累加用量（失败那次的 token 也已经真实花掉了）
        total = {"prompt_tokens": 0, "cache_hit_tokens": 0, "cache_miss_tokens": 0}
        for attempt in range(self._max_attempts):  # 主通道 1 次；升级通道 2 次
            current_prompt = prompt
            if attempt >= 1:
                current_prompt += "\n\n【重申】上一次输出无法解析或格式错误。只输出 {\"answers\": {…}} JSON。"
            generate_params: dict[str, Any] = {
                "prompt": current_prompt,
                "task_name": self._task_name,
                "model_name": self._model_name,
                "max_tokens": self._max_tokens,
                "rpc_timeout_ms": self._rpc_timeout_ms,
            }
            if self._temperature is not None:
                generate_params["temperature"] = self._temperature
            result = await self._ctx.llm.generate(**generate_params)
            raw = ""
            host_error = ""
            if isinstance(result, dict) and result.get("success"):
                raw = str(result.get("response") or "")
            elif isinstance(result, dict):
                # Round 32 修复（SEC-010）：宿主失败时把它给的错误归类下来。
                # 旧实现把 success=False 一律当"空响应"，于是限流(429)/模型名写错/
                # 鉴权失败在日志里全都长得一模一样，还会被当成可重试错误多打一次。
                # 这里只取类型/错误码（不落原文，P0 安全）。
                host_error = _classify_host_error(result.get("error"))
            # Round 29：收集用量与缓存命中。
            # Host 的 to_capability_payload 直接透传 prompt_cache_hit_tokens /
            # prompt_cache_miss_tokens（来自上游 usage.prompt_tokens_details.cached_tokens），
            # 但插件侧此前从未读取 ⇒ 缓存优化无法验证。这里统一取出并累积。
            stats = _extract_usage_stats(result)
            for key in total:
                total[key] += stats[key]
            if not raw:
                last_error = host_error or _empty_response_kind(stats)
                # 硬错误（鉴权/模型不存在）重试没有意义，直接放弃本次尝试。
                if host_error in _NON_RETRYABLE_HOST_ERRORS:
                    break
                continue
            try:
                parsed = self._extract_json(raw)
            except (ValueError, json.JSONDecodeError) as exc:
                last_error = f"malformed: {exc}"
                continue
            answers = parsed.get("answers")
            if not isinstance(answers, dict):
                last_error = "missing_answers_record"
                continue
            usage = parsed.get("usage") or {}
            return {
                "answers": answers,
                "usage": usage if isinstance(usage, dict) else {},
                "output_len": len(raw),  # 原始文本长度（非内容），供日志 error 记账
                # Round 29：缓存与推理用量（下游写日志；纯数值，P0 安全）
                **total,
            }
        raise SystemOneError(
            last_error.split(":")[0], f"降级判定输出无法解析（{last_error}），原始文本已丢弃",
        )
