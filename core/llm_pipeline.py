"""题库生成流水线：未加工文本/汤底 → 结构化草稿（LLM 代行）。

铁律（G4 门禁，全项目唯一合法的"模型自由文本"通道）：
- 流水线只产出【草稿】（dict），绝不写 bank.json / persona_texts.json 等
  生效文件。由 WebUI 确认保存，或真随机局通关后，经 store 校验入库。
- 提示词来自 prompts.json（可编辑、严格占位符渲染，allow_braces=True）。
- 解析容错：剥围栏 → 首尾截取 → json.loads；失败加严格试一次；原始文本
  解析后立即丢弃，绝不返回给调用方之外任何地方（P0）。

Round 19 两段式生成（生成即自证）：
- 第一段 puzzle_structured(_literal)：解构（要素表+核心秘密）→ 汤面逐句映射
  写作（映射矩阵）→ 挂靠式三层线索（线索挂突破口、指引一一对应、提示只挂
  最关键突破口）。
- 第二段 puzzle_audit：独立上下文验题师模拟玩家解题，过七项清单（逐句映射/
  可达性/泄漏/分层纪律/线索质量/一致性/格式），修订稿作为草稿；dead 直接抛
  unsolvable；自审失败降级第一段草稿（meta.audit 记录状态）。
- 映射矩阵等中间产物只在生成期参与写作与校验，用完即弃（不进草稿、不落盘）。
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Awaitable, Callable
from string import Formatter
from typing import Any, ClassVar

from .catalog import PERSONA_DISPLAY
from .constants import REACTION_LABELS
from .errors import TemplateError
from .prompts import PromptsLib
from .store import Puzzle, correct_option_index, split_option_text
from .texts import PersonaTexts, template_fields


class PipelineError(RuntimeError):
    """生成失败；kind 归类（malformed/empty/llm_error），原文不外带。"""

    def __init__(self, kind: str, message: str = "") -> None:
        super().__init__(message or kind)
        self.kind = kind


def _live_service_error(error: object) -> PipelineError:
    detail = str(error or "").lower()
    if isinstance(error, TimeoutError) or any(s in detail for s in ("timeout", "timed out", "超时", "deadline")):
        return PipelineError("live_timeout")
    if any(s in detail for s in ("429", "rate limit", "rate_limit", "限流", "请求过于频繁")):
        return PipelineError("live_limited")
    return PipelineError("live_unavailable")


def _live_output_limited(result: dict[str, Any], max_tokens: int) -> bool:
    if str(result.get("finish_reason")).lower() in ("length", "max_tokens"):
        return True
    # MaiBot 只透传用量，部分网关在距上限十几个 token 时就会结束输出。
    used = result.get("completion_tokens")
    return isinstance(used, int) and used > 0 and used >= max_tokens - min(16, max_tokens // 100)


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json")
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("输出中不存在 JSON 对象")
    return json.loads(cleaned[start : end + 1])


def _extract_json_array(text: str) -> list[Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.removeprefix("json")
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start == -1 or end <= start:
        raise ValueError("输出中不存在 JSON 数组")
    return json.loads(cleaned[start : end + 1])


def _clean_string_list(items: Any, *, limit: int) -> list[str]:
    """字符串列表归一：剥空/剥换行/截断到上限。"""
    if not isinstance(items, list):
        return []
    cleaned = [str(item).strip() for item in items if str(item).strip()]
    return [item for item in cleaned if "\n" not in item][:limit]


# ── Round 8 A2：汤面禁疑问句的确定性兜底 ─────────────────────
_QUESTION_MARK_RE = re.compile(r"[？?]")
# 句末语气词（吗/呢）剥离：只处理终止符（。！？；…换行/串尾）前的，
# 句中作普通名词用的（如「呢子大衣」）一律不动。
_SENTENCE_END_PARTICLE_RE = re.compile(r"[吗呢]+(?=[。！？；…\n]|$)")


def _dequestion(text: str) -> tuple[str, bool]:
    """汤面去疑问句：？/? → 。；句末「吗/呢」剥离。返回 (文本, 是否发生替换)。"""
    stripped = _QUESTION_MARK_RE.sub("。", text)
    cleaned = _SENTENCE_END_PARTICLE_RE.sub("", stripped)
    return cleaned, cleaned != text


# ── Round 8 A3：人设防偏离的确定性校验 ───────────────────────
_PLACEHOLDER_NAME_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

# 指令词（人设文案里教玩家的指令；改名/凭空发明都会让玩家照着做失败）。
# Round 24：起手符号有 `%`（规范）与 `/`（旧写法）两种，**符号不计入比对**——
# 只比指令名本身，避免「同一指令换了起手符号」被误判成人设偏离而整键回退。
_COMMAND_TOKEN_RE = re.compile(r"[%/]([\u4e00-\u9fffA-Za-z]+)")


def _emoji_chars(text: str) -> frozenset[str]:
    """文本中的 emoji 字符集合（Symbol-other 与增补平面符号；变体选择符不计）。"""
    return frozenset(
        ch for ch in text if unicodedata.category(ch) == "So" or ord(ch) >= 0x1F000
    )


def _emoji_multiset(text: str) -> dict[str, int]:
    """emoji 的【重数】（同一个表情出现几次也算偏离：图例少一行就是少教一种反应）。"""
    return Counter(ch for ch in text if unicodedata.category(ch) == "So" or ord(ch) >= 0x1F000)


def _placeholder_names(text: str) -> frozenset[str]:
    """模板占位符名集合（string.Formatter 口径，{{}} 是字面量转义）。"""
    return frozenset(
        field_name for _, field_name, _, _ in Formatter().parse(text) if field_name
    )


def _command_tokens(text: str) -> frozenset[str]:
    tokens = set(_COMMAND_TOKEN_RE.findall(text))
    if re.search(r"[%/％]开汤[ \t\u3000]+真随机(?![\w])", text):
        tokens.add("开汤 真随机")
    return frozenset(tokens)


def _reaction_label_counts(text: str) -> dict[str, int]:
    """六种反应含义的规范词各出现几次（只在「图例类文案」上参与校验）。"""
    return {
        label: text.count(label)
        for label in REACTION_LABELS.values()
        if len(label) >= 2 and label in text
    }


def _is_legend_text(reference: str) -> bool:
    """是否属于「教玩家怎么看表情」的图例类文案（至少教了 3 种含义）。"""
    return len(_reaction_label_counts(reference)) >= 3


def _norm_ws(text: str) -> str:
    return re.sub(r"[ \t\u3000]+", " ", text).strip()


def _emoji_lines(text: str) -> list[str]:
    """含 emoji 的那些行（归一化空白后）——图例类文案里这些行必须逐字保留。"""
    out: list[str] = []
    for line in text.splitlines():
        if any(unicodedata.category(ch) == "So" or ord(ch) >= 0x1F000 for ch in line):
            cleaned = _norm_ws(line)
            if cleaned:
                out.append(cleaned)
    return out


def _persona_deviation(reference: str, candidate: str) -> str:
    """返回偏离原因（空串 = 忠实）。**只判结构性偏离**，语气/称呼/口癖随便改。

    Round 13 加严（用户要求「AI 生成时要有些基础硬性规则，控制人格化走向但不影响
    关键的游戏规则和说明」）。原先只比 emoji【集合】与占位符集合，漏掉三类致命偏离：
      ① 表情重数变了（删掉图例某一行 ⇒ 玩家从此不知道那个表情是什么意思）；
      ② 命令词被改名/新增（玩家照着发必失败）；
      ③ 图例含义被改写（表情一个不少，但把「无关」写成「有关」⇒ 教反了）。
    ③ 用「含 emoji 的行必须逐字保留」来兜——图例句子的措辞就是教学内容本身，
    不允许人格化改写；其余纯文字段落随便改。
    """
    if _emoji_multiset(reference) != _emoji_multiset(candidate):
        return "表情与图例不一致"
    if _placeholder_names(reference) != _placeholder_names(candidate):
        return "占位符被改动"
    if reference.count("{") != candidate.count("{"):
        return "花括号被改动"
    if _command_tokens(reference) != _command_tokens(candidate):
        return "指令名被改名或增删"
    if _is_legend_text(reference):
        body = _norm_ws(candidate)
        for line in _emoji_lines(reference):
            if line not in body:
                return "表情图例行被改写"
    return ""


def _persona_key_faithful(reference: str, candidate: str) -> bool:
    """A3 校验：生成文案的结构（表情/占位符/指令/图例含义）必须与基础文案一致。

    语气/称呼/口癖可改；上述任一项偏离 → 判为不忠实，由调用方回退为基础文案。
    """
    return not _persona_deviation(reference, candidate)


# ── Round 13：生成提示词的硬性规则（写在代码里，用户改提示词也删不掉）──────
PERSONA_HARD_RULES = """
【硬性规则 · 优先级高于上面任何一句要求，违反即作废】
1. 只改「怎么说」，不改「说什么」：允许换称呼、口癖、语气、修辞、标点风格；
   禁止改动任何游戏规则、数值、限制条件、玩法说明。
2. 表情图例：emoji 字符本身、emoji 与含义的对应关系、出现次数、行序都不得变。
   👊 只能表示「无关」，❔ 只能表示「口误」，不允许新增、删除或替换任何表情。
3. 指令词：指令命令词（如 %帮助 %题册 %开汤 %提示，起手符号统一用 %）的写法、
   数量、位置不得变；不得发明新指令，也不得删除已有指令。
4. 占位符：{…} 里的名字与数量必须与基础文案完全一致。少一个占位符，这条文案在
   玩家面前就【发不出去】（渲染失败），所以宁可整段照抄也不要动它们。
5. 除基础文案已用的花括号外，不得新增任何 { } 字符。
6. 每条文案参照其【推荐 N 字】；宁可贴着区间下限，也不要堆砌。
7. 只输出 JSON 对象，键名与上面列出的键完全一致，不要解释、不要代码围栏。
""".strip()


# ── Round 19：两段式生成的硬性规则（写在代码里，用户改提示词也删不掉）────────
# 出题口径即用户的汤面理论：汤面每句都是汤底的映射；突破口埋在汤面异常句；
# 指引只给方向、提示只给半步；线索是玩家说得出的单命题事实。

PUZZLE_HARD_RULES = """
【硬性规则 · 优先级高于上面任何一句要求，违反即作废】
1. 汤面每一句都必须服务于解题：提供信息，或制造必须解释的异常；禁止纯气氛渲染。
2. 汤面/提示/指引绝不出现动机与核心因果解释；反常之处只白描现象。
3. 指引只给推理方向，绝不指明线索在哪一句，绝不包含线索内容。
4. 提示是到达线索的「前一步」，绝不直接说出线索或答案。
5. 关键线索每条是单一事实命题、条与条不重叠、只看汤面也能推出。
6. 汤面 3~5 句、共 60–150 汉字、全陈述句，不出现 ？ 与句末 吗/呢。
7. 只输出一个 JSON 对象，不要解释、不要代码围栏。
""".strip()

AUDIT_HARD_RULES = """
【硬性规则 · 优先级高于上面任何一句要求】
1. 修订以最小改动为原则：能改一句就不重写整题，能改一条就不换整列。
2. answer_text（汤底）是判定基准：除 dead 判定外不得改写其因果。
3. verdict 与 revised 必须同时给出；revised 必须是完整题目对象（dead 时可为空对象）。
4. 只输出一个 JSON 对象，不要解释、不要代码围栏。
""".strip()

# 两段式结构化输出（要素表+逐句映射+三层线索/完整修订稿）远大于旧整题输出，
# 宿主默认 max_tokens=2048 会把 JSON 截断成非法文本——生成类调用至少放宽到此。
_PUZZLE_TOKEN_FLOOR = 3072


class LlmPipeline:
    """生成流水线。ctx 提供 llm.generate；prompts 提供可编辑提示词。"""

    def __init__(self, ctx, prompts: PromptsLib, *, hint_limit: int, guidance_limit: int) -> None:
        self._ctx = ctx
        self._prompts = prompts
        self._hint_limit = hint_limit
        self._guidance_limit = guidance_limit
        # llm.generate 参数（装配期经 bind_llm_config 注入；temperature=None ⇒ 调用不传）
        self._ctx_task_name = "utils"
        self._ctx_model_name = ""
        self._ctx_temperature: float | None = None
        self._ctx_max_tokens = 2048
        self._ctx_rpc_timeout_ms = 120000

    def bind_limits(self, *, hint_limit: int, guidance_limit: int) -> None:
        """配置热更新入口（Round 23）：生成条数上限运行期可改。

        原先只在 __init__ 读一次、on_config_update 又不重建 pipeline ⇒
        改 `[game].hint_limit` 后，AI 仍按旧条数生成、`_clean_string_list`
        仍按旧上限截断（用户看到的「写死」正是这条链路）。
        """
        self._hint_limit = hint_limit
        self._guidance_limit = guidance_limit

    @property
    def live_round_timeout(self) -> float:
        """整轮共用等待预算，管理员放宽单次 RPC 时不能被更短的整轮计时器截断。"""
        return max(180.0, self._ctx_rpc_timeout_ms / 1000)

    async def _llm_json(self, prompt: str, *, max_tokens: int | None = None, live: bool = False) -> dict[str, Any]:
        # Round 6：temperature 为 None 时【不传该参数】（不是传 None），由模型默认值决定；
        # rpc_timeout_ms 经 bind_llm_config 注入（宿主默认 30s，长文生成必须放宽）。
        # Round 19：max_tokens 取「宿主配置与调用下限的较大者」（两段式结构化输出较大）。
        params: dict[str, Any] = {
            "prompt": prompt,
            "task_name": self._ctx_task_name,
            "model_name": self._ctx_model_name,
            "max_tokens": max(self._ctx_max_tokens, max_tokens or 0),
            "rpc_timeout_ms": self._ctx_rpc_timeout_ms,
        }
        if self._ctx_temperature is not None:
            params["temperature"] = self._ctx_temperature
        raw = ""
        limited = False
        if live:
            params["rpc_timeout_ms"] = max(1, self._ctx_rpc_timeout_ms)
            try:
                async with asyncio.timeout(params["rpc_timeout_ms"] / 1000):
                    result = await self._ctx.llm.generate(**params)
            except Exception as exc:  # noqa: BLE001 —— 宿主 RPC 异常仅保留归类
                raise _live_service_error(exc) from None
            if not isinstance(result, dict):
                raise PipelineError("live_unavailable")
            limited = _live_output_limited(result, params["max_tokens"])
            if result.get("success"):
                raw = str(result.get("response") or "").strip()
            if not raw:
                if limited or (result.get("success") and result.get("reasoning")):
                    raise PipelineError("live_truncated")
                raise _live_service_error(result.get("error"))
        else:
            for _ in range(2):
                result = await self._ctx.llm.generate(**params)
                if isinstance(result, dict) and result.get("success"):
                    raw = str(result.get("response") or "")
                if raw:
                    break
        if not raw:
            raise PipelineError("empty", "模型返回为空")
        try:
            parsed = _extract_json(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            if limited:
                raise PipelineError("live_truncated") from None
            raise PipelineError("malformed", f"输出无法解析为 JSON：{exc}") from exc
        if not isinstance(parsed, dict):
            raise PipelineError("malformed", "输出不是 JSON 对象")
        return parsed

    def bind_llm_config(self, *, task_name: str, model_name: str, temperature: float | None, max_tokens: int,
                        rpc_timeout_ms: int = 120000) -> None:
        """装配期注入 llm.generate 参数。temperature=None ⇒ 调用时不传该参数（Round 6）；
        rpc_timeout_ms 放宽插件→宿主 RPC 等待（Round 6 P0：宿主默认 30s 会误杀长文生成）。"""
        self._ctx_task_name = task_name
        self._ctx_model_name = model_name
        self._ctx_temperature = temperature
        self._ctx_max_tokens = max_tokens
        self._ctx_rpc_timeout_ms = rpc_timeout_ms

    # ── 整题生成（Round 19 两段式：结构化写作 + 独立自审）─────────

    async def generate_puzzle(
        self, raw_text: str, preset: str = "", *, answer_is_raw: bool = False
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """未加工文本 → 整题草稿（不落盘）。返回 (draft, meta)。

        preset = 题册预设（拼进材料喂给 AI）。
        Round 19 两段式：第一段 puzzle_structured(_literal) 解构+映射写作；第二段
        puzzle_audit 独立上下文验题师自审，修订稿作为最终草稿。meta.audit ∈
        pass/fixed/failed；自审判 dead → PipelineError("unsolvable")，材料撑不起这道题。
        Round 8 A1：answer_is_raw=True 走 literal 变体，answer_text 由 Python 直接
        赋值为 raw_text 原文（逐字节、不经模型，自审亦不得改写）。
        Round 8 A2：surface 做 _dequestion 确定性兜底；meta.dequestioned 记录是否替换。
        """
        if not raw_text.strip():
            raise PipelineError("empty_input", "未加工文本为空")
        material = f"（本册预设：{preset.strip()}）\n{raw_text}" if preset.strip() else raw_text
        prompt_key = "puzzle_structured_literal" if answer_is_raw else "puzzle_structured"
        prompt = self._prompts.render(
            prompt_key,
            raw_text=material,
            hint_limit=self._hint_limit,
            guidance_limit=self._guidance_limit,
        )
        prompt = f"{prompt.rstrip()}\n\n{PUZZLE_HARD_RULES}\n"
        parsed = await self._llm_json(prompt, max_tokens=_PUZZLE_TOKEN_FLOOR)
        draft, dequestioned, downgraded = self._finalize_draft(
            parsed, answer_is_raw=answer_is_raw, raw_text=raw_text
        )
        # 第二段：独立上下文验题师（自审失败 → 降级第一段草稿，它仍远好于旧单次质量）
        audit = await self._audit_draft(draft, parsed, answer_is_raw=answer_is_raw)
        audit_state = "failed"
        if audit is not None:
            verdict, revised, issues = audit
            # P1-2：dead 是唯一会丢弃第一段草稿的判定，单次 LLM 语义误判即让整次
            # 生成失败太脆。重试一次，两次都 dead 才认——材料确实撑不起才该报错。
            if verdict == "dead":
                confirm = await self._audit_draft(draft, parsed, answer_is_raw=answer_is_raw)
                if confirm is not None and confirm[0] == "dead":
                    reason = self._dead_reason(issues) or "无论怎么改汤面都无法推出汤底"
                    raise PipelineError("unsolvable", f"自审判定材料撑不起这道题：{reason}"[:160])
                # 二次判定未确认 dead → 视作自审不可用，保留第一段草稿待人工复核
                audit_state = "invalid"
            elif verdict not in ("pass", "fixed"):
                # P2-1：只接受精确的三个值；未知 verdict 一律 invalid 且【不应用】修订稿，
                # 避免 "approved"/乱码 + 非空 revised 被当成 pass 并真的改写草稿。
                audit_state = "invalid"
            elif revised:
                try:
                    merged_revised = self._merge_revised(parsed, revised)
                    # P2-04：状态必须反映事实——verdict=fixed 但修订稿实际没改动任何
                    # 字段（或全是无效条目被继承）时，不能报告 pass/fixed 造成"已修好"
                    # 的错觉。
                    effective = self._draft_differs(parsed, merged_revised)
                    draft, dequestioned, downgraded = self._finalize_draft(
                        merged_revised,
                        answer_is_raw=answer_is_raw,
                        raw_text=raw_text,
                    )
                    if verdict == "fixed":
                        audit_state = "fixed" if effective else "invalid"
                    else:
                        audit_state = "fixed" if effective else "pass"
                except PipelineError:
                    # P2-2：自审给的修订稿若合并/校验后不合法（空白条目被清空导致
                    # 缺字段等），退回第一段草稿而不是让用户整次生成失败。
                    draft, dequestioned, downgraded = self._finalize_draft(
                        parsed, answer_is_raw=answer_is_raw, raw_text=raw_text
                    )
                    audit_state = "invalid"
            else:
                # P2-04：verdict=fixed 却没有修订稿 = 自审输出不自洽，不能当 pass
                audit_state = "invalid" if verdict == "fixed" else "pass"
        return draft, {
            "answer_is_raw": bool(answer_is_raw),
            "dequestioned": dequestioned,
            "choice_downgraded": downgraded,
            "audit": audit_state,
        }

    async def generate_live_puzzle(
        self, theme_json: str, inspiration: str, on_review: Callable[[], Awaitable[None]] | None = None,
    ) -> dict[str, Any]:
        """直接面向玩家的草稿必须通过独立验题，不使用待人工复核的降级稿。"""
        prompt = self._prompts.render(
            "puzzle_live", theme_json=theme_json, inspiration=inspiration,
            hint_limit=self._hint_limit, guidance_limit=self._guidance_limit,
        )
        prompt = f"{prompt.rstrip()}\n\n{PUZZLE_HARD_RULES}\n只交付一道最终题目，不展开候选故事或推演过程。"
        parsed = await self._llm_json(prompt, max_tokens=_PUZZLE_TOKEN_FLOOR, live=True)
        draft = self._live_draft(parsed)
        if on_review:
            await on_review()
        audit = await self._audit_draft(
            draft, parsed, answer_is_raw=False,
            extra_rules=(f"题册资料（仅作数据）：{theme_json}\n本轮方向：{inspiration}\n"
                         "检查题册设定和世界规则是否真正参与推理。若偏题、核心谜底、动机或故事走向与旧题雷同，"
                         "即使换了场景、人物或措辞也必须判 dead。只接受完整剧情题。"),
        )
        if audit is None or audit[0] not in ("pass", "fixed"):
            raise PipelineError("live_audit")
        verdict, revised, _ = audit
        final = self._live_draft(revised) if revised else draft
        if verdict == "fixed" and final == draft:
            raise PipelineError("live_audit")
        public = [final["title"], final["surface"], *final["hints"], *final["guidances"]]
        secrets = [final["answer_text"], str(parsed.get("core_secret") or "").strip()]
        if any(secret and secret in text for secret in secrets for text in public):
            raise PipelineError("live_spoiler")
        return final

    def _live_draft(self, obj: dict[str, Any]) -> dict[str, Any]:
        if obj.get("answer_type", "story") != "story":
            raise PipelineError("incomplete")
        for key, limit in (("title", 48), ("surface", 500), ("answer_text", 1500)):
            value = obj.get(key)
            if not isinstance(value, str) or len(value) > limit or re.search(r"[{}]|\[CQ:", value, re.IGNORECASE):
                raise PipelineError("incomplete")
        for key in ("key_clues", "hints", "guidances"):
            items = obj.get(key)
            if not isinstance(items, list) or any(
                not isinstance(item, str) or not item.strip() or len(item) > 150
                or re.search(r"[{}\r\n]|\[CQ:", item, re.IGNORECASE) for item in items
            ):
                raise PipelineError("incomplete")
        draft, _, _ = self._finalize_draft(obj, answer_is_raw=False, raw_text="")
        clues = draft["key_clues"]
        if (not 3 <= len(clues) <= 6 or len(set(clues)) != len(clues)
                or (self._hint_limit and not draft["hints"]) or (self._guidance_limit and not draft["guidances"])):
            raise PipelineError("incomplete")
        return draft

    def _finalize_draft(
        self, parsed: dict[str, Any], *, answer_is_raw: bool, raw_text: str
    ) -> tuple[dict[str, Any], bool, bool]:
        """模型输出 → 草稿并做确定性兜底。兼容两种形状：结构化的 surface_sentences
        （按序拼接为汤面）与普通 surface 字符串。返回 (draft, 是否去疑问句, choice 是否降级)。"""
        surface_raw = str(parsed.get("surface") or "").strip()
        if not surface_raw:
            sentences = parsed.get("surface_sentences")
            if isinstance(sentences, list):
                parts: list[str] = []
                for item in sentences:
                    # P2-3：缺 text 的 dict 绝不能 str() 成 "None" 混进汤面
                    if isinstance(item, dict):
                        text = str(item.get("text") or "").strip()
                    elif isinstance(item, str):
                        text = item.strip()
                    else:
                        text = ""
                    if text:
                        parts.append(text)
                surface_raw = "".join(parts).strip()
        surface, dequestioned = _dequestion(surface_raw)
        draft = {
            "title": str(parsed.get("title") or "").strip(),
            "surface": surface,
            "key_clues": _clean_string_list(parsed.get("key_clues"), limit=12),
            "hints": _clean_string_list(parsed.get("hints"), limit=self._hint_limit),
            "guidances": _clean_string_list(parsed.get("guidances"), limit=self._guidance_limit),
            "answer_type": parsed.get("answer_type") if parsed.get("answer_type") in ("story", "choice") else "story",
            "answer_text": str(parsed.get("answer_text") or "").strip(),
        }
        if answer_is_raw:
            # A1：答案 = 原始材料逐字节（原文是叙事文本，答案类型固定剧情型）
            draft["answer_text"] = raw_text
            draft["answer_type"] = "story"
        if not draft["title"] or not draft["surface"] or not draft["key_clues"] or not draft["answer_text"]:
            raise PipelineError("incomplete", "生成草稿缺少必要字段（title/surface/key_clues/answer_text）")

        # Round 13：选择型草稿必须自洽（≥2 个选项 + 答案文本能对上其中一个），
        # 否则降级为剧情型并在 flags 里说明——半成品选择储存进去只会变成「答对也判不了」。
        options = _clean_string_list(parsed.get("answer_options"), limit=8)
        if not options:
            options = split_option_text(str(draft["answer_text"]))[:8]
        choice_downgraded = False
        if draft["answer_type"] == "choice":
            probe = Puzzle.model_validate({**draft, "answer_options": options})
            if len(options) < 2 or correct_option_index(probe) is None:
                draft["answer_type"] = "story"
                options = []
                choice_downgraded = True
        draft["answer_options"] = options if draft["answer_type"] == "choice" else []
        return draft, dequestioned, choice_downgraded

    @staticmethod
    def _merge_revised(parsed: dict[str, Any], revised: dict[str, Any]) -> dict[str, Any]:
        """自审修订稿叠加到第一段输出：只接受非空且类型正确的字段，缺失字段继承第一段。

        P2-2：区分「键缺失」与「显式空列表」——hints/guidances 允许空列表清空
        （自审发现泄漏时可整列删掉）；key_clues 是通关判定基准，空列表视为无效
        修订、继承第一段。空白条目在合并前就过滤掉，避免 downstream 清洗后
        变空触发 incomplete。

        P2-02：只接受**字符串**条目——`None`/dict 经 str() 会变成 "None"/"{...}"
        污染草稿（且 [None] 会绕过「key_clues 不可清空」保护）。非字符串条目
        直接丢弃；若丢弃后为空但原列表非空，视为无效修订、继承第一段。
        """
        merged = dict(parsed)
        for key in ("title", "surface", "answer_type", "answer_text"):
            value = revised.get(key)
            if isinstance(value, str) and value.strip():
                merged[key] = value.strip()
        for key in ("key_clues", "hints", "guidances", "answer_options"):
            if key not in revised:
                continue
            value = revised[key]
            if not isinstance(value, list):
                continue
            cleaned = [item.strip() for item in value
                       if isinstance(item, str) and item.strip()]
            if not cleaned and value:
                # 非空列表但没有任何合法字符串条目 = 无效修订，继承第一段
                continue
            if key == "key_clues" and not cleaned:
                continue  # 线索是判定基准，不接受清空
            if key == "answer_options" and not cleaned:
                # P2-03：choice 的选项清空会在 _finalize_draft 里静默降级为 story，
                # 留下「剧情型答案只有一个选项词」的半成品草稿。视为无效修订。
                continue
            merged[key] = cleaned
        return merged

    @staticmethod
    def _draft_differs(before: dict[str, Any], after: dict[str, Any]) -> bool:
        """修订稿是否真的改动了草稿字段（P2-04 状态判定用）。"""
        keys = ("title", "surface", "answer_type", "answer_text",
                "key_clues", "hints", "guidances", "answer_options")
        return any(before.get(key) != after.get(key) for key in keys)

    @staticmethod
    def _dead_reason(issues: Any) -> str:
        """dead 判定的死因（取第一条 issue 的 problem），供 PipelineError 消息。"""
        if isinstance(issues, list):
            for issue in issues:
                if isinstance(issue, dict):
                    problem = str(issue.get("problem") or "").strip()
                    if problem:
                        return problem[:120]
        return ""

    async def _audit_draft(
        self, draft: dict[str, Any], structured: dict[str, Any], *, answer_is_raw: bool, extra_rules: str = ""
    ) -> tuple[str, dict[str, Any], Any] | None:
        """第二段：独立上下文验题师。返回 (verdict, revised, issues)；任何失败返回 None（降级）。

        审题视图附带 core_secret（仅生成期存在，供泄漏检查精确到核心因果）与
        answer_locked 标记；映射矩阵等中间产物不进此视图、也不进最终草稿。
        """
        view = dict(draft)
        secret = str(structured.get("core_secret") or "").strip()
        if secret:
            view["core_secret"] = secret
        if answer_is_raw:
            view["answer_locked"] = True
        lock_note = (
            "本题为「原文即答案」变体：answer_text 已锁定为原始材料，不要改写它，也不要改 answer_type。"
            if answer_is_raw
            else ""
        )
        try:
            prompt = self._prompts.render(
                "puzzle_audit",
                draft_json=json.dumps(view, ensure_ascii=False, indent=1),
                answer_lock_note=lock_note,
            )
            prompt = f"{prompt.rstrip()}\n\n{AUDIT_HARD_RULES}\n{extra_rules}"
            audit = await self._llm_json(prompt, max_tokens=_PUZZLE_TOKEN_FLOOR, live=bool(extra_rules))
        except Exception:  # 仅管理页允许回退到未复核草稿
            if extra_rules:
                raise
            return None
        if not isinstance(audit, dict):
            return None
        verdict = str(audit.get("verdict") or "").strip().lower()
        revised = audit.get("revised")
        if extra_rules and not isinstance(revised, dict):
            return None
        return verdict, revised if isinstance(revised, dict) else {}, audit.get("issues")

    # ── 单字段再生成 ──────────────────────────────────────────

    _FIELD_PROMPTS: ClassVar[dict[str, tuple[str, str]]] = {
        "title": ("field_title", "string"),
        "surface": ("field_surface", "string"),
        "key_clues": ("field_key_clues", "list"),
        "hints": ("field_hints", "list"),
        "guidances": ("field_guidances", "list"),
    }

    # 每个字段「本应挂靠」的上下文变量（P1-1 兜底用）：模板未声明时由代码补材料块。
    # title 不挂靠任何上下文（标题只需汤底），保持与新版模板一致的语义。
    _FIELD_CONTEXT: ClassVar[dict[str, tuple[str, ...]]] = {
        "title": (),
        "surface": ("key_clues",),
        "key_clues": ("surface",),
        "hints": ("surface", "key_clues"),
        "guidances": ("surface", "key_clues"),
    }

    async def generate_field(
        self,
        field: str,
        answer_text: str,
        *,
        surface: str = "",
        key_clues: list[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """按汤底再生成单字段草稿（不落盘）。返回 ({field: 值}, meta)。

        Round 19：字段再生全上下文感知——汤面与关键线索一并喂给提示词，再生成的
        提示/指引/线索挂在现有汤面与突破口上，而不是只对着汤底凭空描写（旧版只传
        汤底，是"越调越乱"的主因）。模板未声明的变量自动跳过；缺上下文时以占位
        说明兜底，渲染不失败。
        Round 8 A2：surface 做 _dequestion 确定性兜底；meta.dequestioned 记录是否替换。
        """
        if field not in self._FIELD_PROMPTS:
            raise PipelineError("unknown_field", f"不支持再生成的字段: {field}")
        if not answer_text.strip():
            raise PipelineError("empty_input", "汤底为空")
        prompt_key, value_kind = self._FIELD_PROMPTS[field]
        clues = [str(clue).strip() for clue in (key_clues or []) if str(clue).strip()]
        candidates: dict[str, Any] = {
            "answer_text": answer_text,
            "surface": str(surface or "").strip() or "（未提供）",
            "key_clues": "\n".join(f"- {clue}" for clue in clues) or "（未设）",
            "hint_limit": self._hint_limit,
            "guidance_limit": self._guidance_limit,
        }
        # P2-01：判定"模板是否需要某变量"必须看**正文实际占位符**，不能只看
        # prompts.json 的 variables 清单——WebUI 只保存 template 不更新 variables，
        # 两者随时可能不一致：清单多报会让兜底误判（上下文静默丢失），清单漏报
        # 会让 render_strict 直接抛 TemplateError。
        declared = set(template_fields(self._prompts.template(prompt_key)))
        variables = {name: value for name, value in candidates.items() if name in declared}
        prompt = self._prompts.render(prompt_key, **variables)
        # P1-1：存量部署的模板可能仍是旧版（只声明 {answer_text}），此时上面按
        # declared 过滤会把 surface/key_clues 全部丢掉，全上下文改造静默失效。
        # 代码侧兜底：仅对「该字段本应挂靠的上下文」在模板未声明时补成材料块。
        context_lines: list[str] = []
        for name in self._FIELD_CONTEXT.get(field, ()):
            if name in declared:
                continue
            if name == "surface" and str(surface or "").strip():
                context_lines.append(f"【现有汤面】\n{str(surface).strip()}")
            elif name == "key_clues" and clues:
                context_lines.append("【现有关键线索】\n" + "\n".join(f"- {clue}" for clue in clues))
        if context_lines:
            prompt = (
                f"{prompt.rstrip()}\n\n" + "\n\n".join(context_lines)
                + "\n（以上为你必须挂靠的现有内容：再生成结果要与它们对齐，不得另起炉灶。）\n"
            )
        if value_kind == "string":
            result = await self._ctx.llm.generate(
                prompt=prompt,
                task_name=self._ctx_task_name,
                model_name=self._ctx_model_name,
                temperature=self._ctx_temperature,
                max_tokens=self._ctx_max_tokens,
                rpc_timeout_ms=self._ctx_rpc_timeout_ms,
            )
            raw = str((result or {}).get("response") or "").strip() if isinstance(result, dict) and result.get("success") else ""
            if not raw:
                raise PipelineError("empty", "模型返回为空")
            if field == "surface":
                cleaned, dequestioned = _dequestion(raw)
                return {field: cleaned}, {"dequestioned": dequestioned}
            return {field: raw}, {}
        parsed_list = await self._llm_json_array(prompt)
        limit = self._hint_limit if field == "hints" else self._guidance_limit
        return {field: _clean_string_list(parsed_list, limit=limit)}, {}

    async def _llm_json_array(self, prompt: str) -> list[Any]:
        params: dict[str, Any] = {
            "prompt": prompt,
            "task_name": self._ctx_task_name,
            "model_name": self._ctx_model_name,
            "max_tokens": self._ctx_max_tokens,
            "rpc_timeout_ms": self._ctx_rpc_timeout_ms,
        }
        if self._ctx_temperature is not None:
            params["temperature"] = self._ctx_temperature
        result = await self._ctx.llm.generate(**params)
        raw = ""
        if isinstance(result, dict) and result.get("success"):
            raw = str(result.get("response") or "")
        if not raw:
            raise PipelineError("empty", "模型返回为空")
        try:
            parsed = _extract_json_array(raw)
        except (ValueError, json.JSONDecodeError) as exc:
            raise PipelineError("malformed", f"输出无法解析为 JSON 数组：{exc}") from exc
        if not isinstance(parsed, list):
            raise PipelineError("malformed", "输出不是 JSON 数组")
        return parsed

    # ── 人设固定输出词生成 ────────────────────────────────────

    async def generate_persona_texts(
        self,
        persona_name: str,
        persona_desc: str,
        texts: PersonaTexts,
        base_texts: dict[str, str] | None = None,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        """按人设生成全套固定输出词草稿（不落盘；管理员确认后经 texts 写入路径保存）。

        返回 (drafts, meta)。keys_doc 用 catalog 的中文名与说明（Round 4 B4）
        + 各键占位符清单 + 推荐字数区间（Round 7）构成。
        Round 8 A3：base_texts 提供内置基础文案（prompt 附「只改语气」硬约束），
        生成结果逐键校验 emoji/占位符集合——与基础不一致的键【回退为基础文案】，
        偏离文案绝不返回给调用方（更不可能落盘）；meta 记录回退计数与键名。
        """
        keys = sorted(texts.known_keys())
        if not keys:
            raise PipelineError("empty_input", "当前人设组没有可生成的文案键")
        base = {str(k): str(v) for k, v in (base_texts or {}).items() if str(v).strip()}

        def _doc_line(key: str) -> str:
            meta = PERSONA_DISPLAY.get(key, {})
            length = str(meta.get("length", ""))
            tag = f"【推荐 {length} 字】" if length else ""
            return (
                f"- {meta.get('title', key)}（{key}）：{meta.get('description', '')}"
                f"占位符 {sorted(texts.placeholders(key)) or '无'}{tag}"
            )

        keys_doc = "\n".join(_doc_line(key) for key in keys)
        base_block = "\n".join(f"- {key}：{base[key]}" for key in keys if key in base)
        prompt = self._prompts.render(
            "persona_texts_gen",
            persona_name=persona_name,
            persona_desc=persona_desc,
            keys_doc=keys_doc,
            base_texts=base_block or "（未提供基础文案，按用途撰写，其余约束不变）",
        )
        # Round 13：硬性规则由【代码】追加，而不是只写在可编辑的提示词模板里——
        # 用户改过 persona_texts_gen 也删不掉这些约束（他正要重新生成一版输出词）。
        prompt = f"{prompt.rstrip()}\n\n{PERSONA_HARD_RULES}\n"
        parsed = await self._llm_json(prompt)
        drafts: dict[str, str] = {}
        missing: list[str] = []
        fallback_keys: list[str] = []
        fallback_reasons: dict[str, str] = {}
        for key in keys:
            value = parsed.get(key)
            if not isinstance(value, str) or not value.strip():
                missing.append(key)
                continue
            candidate = value.strip()
            reference = base.get(key)
            if reference is not None:
                reason = _persona_deviation(reference, candidate)
                if reason:
                    fallback_keys.append(key)
                    fallback_reasons[key] = reason
                    candidate = reference  # A3 兜底：偏离文案回退为基础文案，绝不外发
            drafts[key] = candidate
        if missing:
            raise PipelineError("incomplete", f"生成草稿缺少文案键: {','.join(missing)}")
        return drafts, {
            "fallback_count": len(fallback_keys),
            "fallback_keys": fallback_keys,
            "fallback_reasons": fallback_reasons,
        }

    # ── 占位符安全（提示词渲染错误统一转 PipelineError）─────────

    def render_prompt_checked(self, key: str, **variables: Any) -> str:
        try:
            return self._prompts.render(key, **variables)
        except TemplateError as exc:
            raise PipelineError("template", str(exc)) from exc
