"""判定协议：state/questions 组装、answers 后处理、DecisionOutcome。

职责边界：JudgeService 只做【组装 + 解析 + 校验】，不触碰状态机——
线索锁存（confirm_clues）、通关跃迁（mark_cleared）、表情回应（portal.react）
由 plugin 层的 judge 回调编排。枚举硬校验失败 → 加严格试一次 → 仍失败发
"question" 兜底反应（PLAN §3.4），绝不透传任何模型自由文本（P0）。
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from ..core.constants import REACTION_KEYS
from ..core.state import GroupState
from ..core.store import Folder, Puzzle
from .provider import DecisionProviderBase, SystemOneError

logger = logging.getLogger(__name__)

REACTION_INSTRUCTIONS = (
    "玩家正在玩海龟汤：通过向主持人提问来还原汤面背后的真相。你要判断的是："
    "主持人面对这条发言，应当给出哪种回应。"
    "玩家的发言多为【疑问句】，请先把疑问句改写成对应的命题再判断，"
    "例如『丽奈是被烧死的吗』→『丽奈是被烧死的』。"
)
# Round 11：五值描述按真机 A/B 实验重写（v2）。两条约束写死在注释里，勿改回去：
# ① 只写【正向判据】——实测 jev 对"不要用 X"这类否定式说明会【增加】X 的选中率
#    （v3 强调『问错了人答不是』→ 全盘倒向 down 68%；v6 写『见过不等于也不是』→ wiggle 变多 82%）；
# ② 判据要覆盖【自然语言提问】，不能只描述陈述句真假——旧版把『凶手是谁』判成"没听懂"。
REACTION_CRITERIA = {
    "up": "改写成命题后，汤底明确支持它 ⇒ 回应『是』",
    "down": "改写成命题后，汤底明确否定它（汤底里有对应事实，但结论相反）⇒ 回应『不是』",
    "wiggle": (
        "汤底只部分成立：字面成立但实指不同（如问『是谁』而答案涉及两个人、或身份与肉体/灵魂不一致），"
        "或大方向对但具体细节不对 ⇒ 回应『是也不是』"
    ),
    "fist": (
        "汤底完全没有涉及这件事：既无法肯定也无法否定（例如汤底里没有任何人收受过贿赂）⇒ 回应『无关』。"
        "宁可判『无关』，也不要因为『没发生』就判『不是』——『不是』会误导玩家以为自己问对了方向"
    ),
    "question": (
        "无法判断玩家在问什么：口误、纯语气词（嗯、啊、？）、表情、或与本题无关的闲聊。"
        "注意：『为什么…』『怎么…』『谁…』这类开放问句只要汤底对动机/过程/身份有明确记载，"
        "就属于可回答的问题，不要判为 question"
    ),
}
# Round 30 起 **不再使用**：⭐ 已改绑线索锁存，praise 通道删除。
# 保留常量仅为兼容仍在 import 它的旧代码/测试；新代码请勿引用。
PRAISE_INSTRUCTIONS = (
    "该发言是否为显著推进真相的高质量提问或推论"
    "（缩小了关键范围、点破关键矛盾、或直接命中关键线索）。"
)

# ── Round 20：四问分解判定（用户 2026-11-10 判定规则）──────────────
# 用户规则：发言【全部】符合 → 是；【全部】不符合 → 否；有符合也有不符合 →
# ☝️ 是也不是；与汤底内容不相干/相关性很弱 → 👊 不相关；看不出在说什么 → ❔。
#
# 为什么拆成四问而不是一条五值 choice：真机 A/B（56 题基准，按上述规则标注）
# 显示单条五值在 ☝️ 上只有 2/14，四问分解为 10/14，总分 69% → 80%。
#
# ⚠️ 三条实测约束（勿改回去）：
# ① 只写【正向判据】——jev 对「不要选 X」这类否定式说明会【增加】X 的选中率；
# ② 每题都要显式给出「汤面不算汤底」的提示——汤面（谜面）常与汤底相反，
#    模型会把谜面叙述当事实依据（7 条顽固错例里 4 条源于此）；
# ③ **不要**在支持/冲突两问里枚举「时间、地点、人物、动作、因果、结果各算一点」。
#    真机 A/B：加上这段枚举后 down 从 10/13 掉到 8/13、总分 76%→73%——枚举诱导
#    模型把命题拆得过细，几乎每句话都能找到一个"符合点"，于是 down 全被抬成 wiggle。
_R_INTELLIGIBLE = {
    "type": "choice",
    "instructions": (
        "玩家这条发言是否提出了一个可以核对的说法？"
        "（而不是语气词、表情、乱码、或完全无法理解的内容）"
    ),
    "criteria": {
        "clear": "能看出玩家提出了一个可以核对的说法",
        "unclear": "只是语气词、表情、乱码，或完全无法理解",
    },
}

_R_RELEVANT = {
    "type": "choice",
    "instructions": (
        "玩家这条发言是否涉及汤底记载的具体人物、事件或机制？"
        "只是话题沾边、或汤底完全没提到该事物，都选 no。"
    ),
    "criteria": {
        "yes": "发言涉及汤底记载的具体人物、事件或机制",
        "no": "发言与汤底记载的具体内容无关，或只是话题沾边",
    },
}

_R_CONSISTENT = {
    "type": "choice",
    "instructions": (
        "把玩家这条发言看作一条待核对的说法。其中是否有内容能在汤底原文中找到直接支持？"
        "注意：汤面（给玩家看的谜面）不算汤底，不能作为支持依据。"
    ),
    "criteria": {
        "present": "说法中有内容被汤底直接支持",
        "absent": "说法中没有任何内容被汤底直接支持",
    },
}

# Round 27：**只改相关性一问**，本问保持 Round 20 的措辞。
# 实测教训（138 条真机基准）：把本问改成「有一处算一处，多处不符也算冲突」后，
# wiggle 从 8 涨到 44、准确率 62%→60%，正是 Round 20 记过的同一个坑——
# 强调"找出冲突"会诱导模型把几乎每句话都判成部分成立。
_R_CONFLICTING = {
    "type": "choice",
    "instructions": (
        "把玩家这条发言看作一条待核对的说法。其中是否有内容与汤底原文的记载相冲突？"
        "（时间、地点、施动者、因果、顺序、程度不一致都算冲突）"
        "汤面（给玩家看的谜面）不算汤底，不能作为冲突依据；"
        "汤面与汤底冲突时，一律以汤底为准。"
    ),
    "criteria": {
        "present": "说法中有内容与汤底冲突",
        "absent": "说法中没有任何内容与汤底冲突",
    },
}

DEFAULT_REACTION = "question"  # 判定失败/枚举校验失败的兜底反应

# ── Round 32：第五问「核心对象是否在汤底出现」──────────────────────
# **仅 jev 通道**（plugin 层按 provider_name == "jev" 门控）。
# 138 题金标实测（Jev，3 轮多数投票）：
#   四问 c4     59.4%（fist 判对 7/14 = 50%）
#   +此问 a5    60.9%（fist 判对 9/14 = 64%）
#   +否定豁免 a5n 62.3%（fist 判对 10/14 = 71%），与 c4 逐题配对净 +4
#     （修好 5 条、只弄坏 1 条；修好的 4 条里 3 条是「油灯」类存在性误判）
#
# 用户诉求是「不要犯低级认知错误」——「汤底根本没写的物件被答成不是/是」
# 正是这类错误。加一问让模型先判断对象是否存在，absent 时由代码直接回 👊，
# 不再依赖四问归并出来。
#
# 为什么不直接用四问的 reaction_relevant：它问的是「发言是否涉及汤底内容」，
# 模型容易把「涉及但说错了」和「压根没这个物件」混为一谈，实测 fist 判对
# 只有 50%。第五问把「对象在不在」单独拎出来问，是更窄、更可判的认知任务。
_R_OBJECT_IN_TRUTH = {
    "type": "choice",
    "instructions": (
        "玩家这条发言提到的核心对象（关键的人、物、机制），在汤底原文里出现过吗？"
        "只判断这个对象本身是否出现，不要判断玩家对它说的对不对。"
        "若发言是泛指、指认不出具体对象（如「本案重要吗」），选 no_object。"
    ),
    "criteria": {
        "present": "核心对象在汤底原文中出现过",
        "absent": "核心对象在汤底原文中完全没有出现",
        "no_object": "发言是泛指或元问题，指认不出具体对象",
    },
}

# 否定式豁免：命题本身含否定词时，「对象不存在」恰恰可能让命题为「是」。
# 例：「房间内没有电灯」——电灯确实不存在 ⇒ 该命题为「是」，不该因 absent 判 👊。
# 实测 a5→a5n 靠这条多修好 2 条（#94/#130）、弄坏 1 条（#107），净 +1。
#
# SEC-007：**匹配前必须先剔除疑问式**。「是不是」「会不会」「能不能」都包含
# 否定词子串，而「…是不是…」恰恰是本游戏最高频的提问句式；旧实现会把它们
# 全部当成否定陈述，导致第五问在最常见的提问上被静默关闭。
_INTERROGATIVE_PATTERN = re.compile(r"是不是|会不会|能不能|对不对|有没有|可不可以|要不要")
_NEGATION_PATTERN = re.compile(r"不是|没有|不能|不会|并非|没被|不曾|不来自|从未|并无|未|无(?!法)")


def _is_negated(message: str) -> bool:
    """判断发言是否为「否定式陈述」（用于第五问 absent 的豁免）。

    先剥离疑问式（是不是/会不会…），再匹配否定词——否则最常见的
    「灯的开关是不是在房间外面」会被误判成否定陈述。
    """
    text = _INTERROGATIVE_PATTERN.sub("", str(message or ""))
    return bool(_NEGATION_PATTERN.search(text))


def _confidence_for(
    picks: dict[str, str],
    confs: dict[str, float],
    used: tuple[str, ...],
) -> float | None:
    """取「本分支实际使用的问」里的最低置信；任一缺失即返回 None。

    Round 22 评审 P2-04：**本分支实际使用的每一问都必须给出合法 confidence**。
    旧实现只要有一问带置信就 min() 出一个值——例如冲突问缺 confidence、
    其余三问 0.99 ⇒ 得到 0.99「高置信」，既不重试也不升级，与「缺置信应触发
    重试/兜底」的既定语义矛盾。
    """
    used_confs = [confs[name] for name in used if name in confs]
    return min(used_confs) if len(used_confs) == len(used) else None

# choice 字段的漂移别名（按优先级）。真机实测：
#   answer —— Round 22 起就观测到（部分通用 LLM）；
#   value  —— Round 32 部分模型 约一半响应使用。
# 只做**字段名**收敛，枚举值仍由 _aggregate_reaction 硬校验兜底。
_CHOICE_ALIASES: tuple[str, ...] = ("answer", "value")

# 合并键候选的**精确键名**白名单（SEC-002）。
# 只接受模型把四问压成一题时实际会用的键名。刻意不含 "final"/"result"/
# "analysis" 这类通用词——它们同样会出现在模型的分析草稿里，一旦被当作
# 合并裁决就会凭空造出结论。宁可 invalid 走重试，也不猜。
_MERGED_KEY_NAMES: frozenset[str] = frozenset({
    "choice", "reaction", "verdict", "choice_updown", "reaction_choice",
    "final_choice", "final_reaction", "merged_choice", "answer_choice",
})

# 第五问的答案键（多处引用，避免字符串漂移）
_OBJECT_KEY = "object_in_truth"


def _with_choice_field(item: dict[str, Any]) -> dict[str, Any]:
    """把 `answer` / `value` 别名补成 `choice`，返回（可能是新的）dict。

    SEC-006：判定「要不要补」看**值是否为合法字符串**，不看键是否存在——
    `{"choice": null, "value": "yes"}` 里 null 不该挡住 value。
    同时接受 `choice` 本身不是字符串时的补位。
    """
    current = item.get("choice")
    if isinstance(current, str) and current.strip():
        return item
    for alias in _CHOICE_ALIASES:
        candidate = item.get(alias)
        if isinstance(candidate, str) and candidate.strip():
            return {**item, "choice": candidate}
    return item

# 五值 → 四问的逆映射（合并键容错用；与 _aggregate_reaction 的归并规则互逆）
_MERGED_CHOICE_TO_ANSWERS: dict[str, tuple[str, str, str, str]] = {
    "up": ("clear", "yes", "present", "absent"),
    "down": ("clear", "yes", "absent", "present"),
    "wiggle": ("clear", "yes", "present", "present"),
    "fist": ("clear", "no", "absent", "absent"),
    "question": ("unclear", "no", "absent", "absent"),
    "yes": ("clear", "yes", "present", "absent"),
    "no": ("clear", "yes", "absent", "present"),
    "irrelevant": ("clear", "no", "absent", "absent"),
}


def _clamp01(value: Any) -> float | None:
    """把不可信数值收敛到 [0,1]；非法/非有限/布尔一律 None。

    Round 22 评审 P2-06：模型输出是不可信外部输入。
    - `1e999` 经 json.loads 解析为 inf，旧实现 `min(1.0, max(0.0, inf))` = 1.0
      → 凭空给满星 / 直接锁存线索（不可逆）；
    - 超大整数 `float()` 抛 OverflowError，旧实现只捕 TypeError/ValueError，
      异常会逃出 judge_turn 把整次判定炸掉。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return min(1.0, max(0.0, number))


def _elapsed_ms(started_at: float) -> int:
    """从 monotonic 起点算出耗时毫秒（非负整数，供日志白名单使用）。

    Round 31：用户报「无论怎么设置模型参数都会长时间思考」——但日志里从来没有
    耗时数字，只能靠体感。这里给出可对照的硬指标：同一 prompt 下
    reasoning_tokens 高而 elapsed_ms 也高 ⇒ 推理档位没被压住；
    elapsed_ms 高但 reasoning_tokens 为 0 ⇒ 瓶颈在网络/网关，不要乱调模型参数。
    """
    try:
        return max(0, int((time.monotonic() - started_at) * 1000))
    except (OverflowError, ValueError):
        return 0


def _classify_provider_error(exc: BaseException) -> str:
    """把非 SystemOneError 的 Provider 异常归类成日志白名单里的 error_kind。


    只取异常类型名（不含 message）——message 可能夹带汤底/玩家原文，
    绝不能进判定日志（P0）。
    """
    name = type(exc).__name__
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "timeout"
    if "timeout" in name.lower():
        return "timeout"
    if isinstance(exc, (ConnectionError, OSError)):
        return "network"
    return f"provider_{name}"[:40]


def _merged_choice_answers(answers: dict[str, Any]) -> dict[str, Any] | None:
    """从「合并成一题」的 LLM 答案里还原四问（仅键名容错，不猜内容）。

    识别形态：某个**合并题键**的 dict 值里带 choice ∈ {up,down,wiggle,fist,question,…}，
    且四问本身全部缺失。

    Round 22 评审 P2-03：旧实现遍历任意 dict 值，会把
    `{"clue_0": {"choice": "no"}}` / `{"praise": {"choice": "up"}}` 也当成合并题，
    凭空造出结论并绕过 invalid 重试。现在只认「键名像合并题」的候选，且
    候选必须唯一（多个候选一律放弃 → 走 invalid 重试）。
    """
    candidates: list[tuple[str, float | None]] = []
    for key, value in answers.items():
        if not isinstance(value, dict):
            continue
        lowered = str(key).lower()
        # 排除明确的侧路答案键（praise / clue_N / 四问短名等）
        if lowered.startswith("clue_") or lowered in {
            "praise", "intelligible", "relevant", "consistent", "conflicting",
        }:
            continue
        # Round 32 修复（SEC-002）：**白名单**而非黑名单。
        # 旧实现只排除上面几个键，于是 `object_in_truth` / `analysis` / `final_verdict`
        # 等任意侧路键只要值里带 {"choice": "yes"} 就会被当成合并裁决，凭空反推出
        # 四问并注入 0.4~0.9 置信，绕过 invalid 重试——与「宁可 invalid 也不猜」
        # 的既定策略相反。这里只认键名确实是「合并题」的候选。
        if lowered not in _MERGED_KEY_NAMES:
            continue
        choice = _with_choice_field(value).get("choice")
        if not isinstance(choice, str):
            continue
        if choice.strip().lower() not in _MERGED_CHOICE_TO_ANSWERS:
            continue
        candidates.append((choice.strip().lower(), _clamp01(value.get("confidence"))))
    if len(candidates) != 1:
        return None  # 无候选或多个候选都不猜（交给 invalid 重试）
    choice, confidence = candidates[0]
    aware, relevant, consistent, conflicting = _MERGED_CHOICE_TO_ANSWERS[choice]
    # 缺失 confidence 时给「刚好卡在默认阈值」的保守值，而不是 0.5——
    # 0.5 会被当成中等把握、越过 0.40 阈值而不再升级。
    conf = confidence if confidence is not None else 0.4
    return {
        "reaction_intelligible": {"choice": aware, "confidence": conf},
        "reaction_relevant": {"choice": relevant, "confidence": conf},
        "reaction_consistent": {"choice": consistent, "confidence": conf},
        "reaction_conflicting": {"choice": conflicting, "confidence": conf},
    }




@dataclass
class DecisionOutcome:
    """一次判定回合的结果；模型自由文本不在此结构中（P0）。"""

    reaction: str = DEFAULT_REACTION
    reaction_confidence: float | None = None
    # Round 30：⭐ 改为「本次发现关键线索」的提示，不再由模型打分。
    # praise 字段保留为 0.0 仅为兼容旧日志/旧测试的读取路径，不再参与判定。
    praise: float = 0.0
    star: bool = False
    newly_confirmed: list[int] = field(default_factory=list)
    output_len: int = 0
    # Round 29：用量与前缀缓存命中（纯整数；取不到即 0）。
    # 多次调用（重试/升级/自复核）在本轮内累加，便于看单次提问的总成本。
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    error_kind: str = ""
    fallback_used: bool = False
    low_confidence: bool = False
    provider: str = ""
    # Round 22：主通道（Jev）置信不足 → 自动升级到 LLM 深度评判的痕迹。
    escalated: bool = False
    # Round 27：是否经第三方视角自复核并改判（可观测性，不含自由文本）
    self_reviewed: bool = False
    # Round 31：本轮判定的墙钟耗时（毫秒，含主判/升级/自复核的累计）。
    # 用户报「长时间思考却看不出参数是否生效」——没有耗时数字就只能靠体感，
    # 因此与 prompt_tokens 并列记录：两者同时暴涨即推理档位没被压住。
    elapsed_ms: int = 0


class JudgeService:
    """组装 state/questions → Provider → 后处理。锁存与播报交由调用方。"""

    def __init__(
        self,
        provider: DecisionProviderBase,
        *,
        praise_threshold: float = 0.8,
        confirm_threshold: float = 0.75,
        provider_name: str = "",
        min_confidence: float = 0.40,
        escalation_provider: DecisionProviderBase | None = None,
        escalation_name: str = "llm",
        object_check: bool = False,
    ) -> None:
        self._provider = provider
        self._praise_threshold = praise_threshold
        self._confirm_threshold = confirm_threshold
        self._provider_name = provider_name
        # Round 20 低置信兜底：四问里最低一档 confidence ≤ 此值 → 改发 ❔。
        # 0 = 关闭（默认，保持既有测试与行为不变）。
        self._min_confidence = min_confidence
        # Round 22：低置信自动升级。仅当主通道不是 LLM 时才挂（避免 LLM 自评自升）。
        # 用户要求：「配置里没有单独的 LLM 判定模型，先与文本生成的模型保持一致」，
        # 因此该 Provider 由 plugin 层用 config.llm.* 构造后注入。
        self._escalation_provider = escalation_provider
        self._escalation_name = escalation_name
        # Round 27：第三方视角自复核（默认关闭，由 config.decision.self_review 控制）
        self._self_review = False
        # Round 32：第五问「核心对象是否在汤底出现」。开启时对象 absent → 直接 👊。
        # **仅 jev 通道**：plugin 层用 `object_check and provider_name == "jev"` 门控。
        # 仅在 Jev 通道开启额外的对象判定。
        # 138 题 Jev 3 轮多数投票：四问 59.4% → 五问+否定豁免 62.3%，
        # fist 判对 50%→71%，逐题配对净 +4（修好 5 条、弄坏 1 条）。
        self._object_check = bool(object_check)

    def bind_object_check(self, enabled: bool) -> None:
        """配置热更新入口：第五问（对象存在性）开关。仅 jev 通道有意义。"""
        self._object_check = bool(enabled)

    def bind_self_review(self, enabled: bool) -> None:
        """配置热更新入口：自复核开关。"""
        self._self_review = bool(enabled)

    @staticmethod
    def _normalize_answer_keys(answers: dict[str, Any]) -> dict[str, Any]:
        """把 LLM 常犯的键名漂移收敛回四问固定键（真机实测的两种漂移）。

        Round 22：升级/降级通道走通用 LLM，实测会返回
        ① 自造合并键 `choice_updown`（把四问压成一题）；
        ② 缺 `reaction_` 前缀（`intelligible` / `relevant` / ...）。
        这两种都会让 ``_aggregate_reaction`` 判为 invalid 并整轮失败——而 Jev
        原生不会漂移，所以这是纯 LLM 侧问题。这里只做**键名**收敛，
        不猜枚举值：收敛后仍由四问枚举硬校验兜底（值不对照样 invalid）。
        """
        if not isinstance(answers, dict):
            return {}
        canonical = ("reaction_intelligible", "reaction_relevant",
                     "reaction_consistent", "reaction_conflicting")
        # Round 32：第五问同样会漂移，一并纳入归一化范围（SEC-005）。
        targets = canonical + (_OBJECT_KEY,)
        normalized = dict(answers)
        # ② 补前缀
        for name in canonical:
            short = name[len("reaction_"):]
            if name not in normalized and isinstance(normalized.get(short), dict):
                normalized[name] = normalized[short]
        # ③ 字段名漂移：真机实测 LLM 会把 choice 写成 answer / value（值仍是合法枚举）。
        #    Round 32：部分模型 约一半响应把 choice 写成 value，
        #    只容错 answer 会让这些判定整轮 invalid（表现为大比例 ❔/重试）。
        #    SEC-006：按「值是否合法字符串」判断，而不是「键是否存在」——
        #    `{"choice": null, "value": "yes"}` 这种畸形输出里，null 不应挡住别名补位。
        for name in targets:
            item = normalized.get(name)
            if isinstance(item, dict):
                fixed = _with_choice_field(item)
                if fixed is not item:
                    normalized[name] = fixed
        # ① 合并键：{"choice": "up"} 这类单值答案按枚举回填四问，
        #    只在四问整体缺失时启用（避免覆盖已有的正确分量）
        if not any(isinstance(normalized.get(name), dict) for name in canonical):
            merged = _merged_choice_answers(normalized)
            if merged is not None:
                normalized.update(merged)
        return normalized

    @staticmethod
    def _retry_questions(questions: dict[str, Any]) -> dict[str, Any]:
        """四问的加严格试版本：把每问的候选键逐一点名（正向列举，不写「不要选」）。"""
        hints = {
            "reaction_intelligible": " 必须从 clear / unclear 中选一个。",
            "reaction_relevant": " 必须从 yes / no 中选一个。",
            "reaction_consistent": " 必须从 present / absent 中选一个。",
            "reaction_conflicting": " 必须从 present / absent 中选一个。",
        }
        retry: dict[str, Any] = {}
        for name, question in questions.items():
            addition = hints.get(name, "")
            retry[name] = (
                {**question, "instructions": question["instructions"] + addition}
                if addition and isinstance(question, dict)
                else question
            )
        return retry

    # ── 组装 ──────────────────────────────────────────────────

    def build_questions(self, puzzle: Puzzle, state: GroupState) -> dict[str, Any]:
        """四问分解判定 + 可选的第五问（对象存在性）+ 未确认线索的增量 noul。

        Round 20：reaction 由单条五值 choice 改为四问（可理解性/相关性/支持点/冲突点），
        由 ``_aggregate_reaction`` 按用户规则归并成五值。四问是**同一个请求**里的
        并列问题，不多一次网络往返。

        Round 32：``object_check`` 开启时追加第五问（见 ``_R_OBJECT_IN_TRUTH``）。
        它不参与四问归并，而是由 ``_aggregate_reaction`` 在 absent 时直接判 👊。
        **仅 jev 通道启用**（plugin 层门控）；maibot_llm 通道实测无收益。
        """
        questions: dict[str, Any] = {
            "reaction_intelligible": dict(_R_INTELLIGIBLE),
            "reaction_relevant": dict(_R_RELEVANT),
            "reaction_consistent": dict(_R_CONSISTENT),
            "reaction_conflicting": dict(_R_CONFLICTING),
        }
        if self._object_check:
            questions[_OBJECT_KEY] = dict(_R_OBJECT_IN_TRUTH)
        # Round 30：praise(noul) 已删除——⭐ 改绑线索锁存，不再需要模型打「精彩分」。
        # 少一个问题同时省下这部分 prompt 与推理；_aggregate_reaction 只认四问，
        # 少这一题不影响归并。
        for index, clue in enumerate(puzzle.key_clues):
            if index in state.confirmed_clues:
                continue  # 增量判定：已锁存线索不再送判（省一半 token）
            questions[f"clue_{index}"] = {
                "type": "noul",
                "instructions": (
                    # Round 11：真机 A/B 实测——旧问法（『是否已明确提出或正确推论』）
                    # 对"换种说法"的容忍度差、且非目标线索底噪 0.15~0.22；
                    # 改成直接问"说出了吗"后，目标线索 0.85~0.98、非目标 0.03~0.09。
                    f"玩家这条发言是否说出了下面这件事：『{clue}』？"
                    "只要说到了主要意思（用词不同、只说出前半句也算），就给高分；"
                    "完全没提、或说反了，给低分。"
                ),
            }
        return questions

    @staticmethod
    def _aggregate_reaction(
        answers: dict[str, Any],
        player_message: str = "",
        *,
        object_check: bool = False,
    ) -> tuple[str, float | None, bool]:
        """四问（+可选第五问）答案 → (五值反应, 反应置信度, 是否命中低置信兜底)。

        归并严格按用户 2026-11-10 规则（Round 20）：
          可理解性 unclear                → ❔ question
          不相关                          → 👊 fist
          有支持点 + 有冲突点              → ☝️ wiggle
          只有支持点                      → 👍 up
          只有冲突点                      → 👎 down
          两点都没有（既非不相关也不清楚） → 👊 fist（保守：不轻易确认）

        置信度取**本分支实际使用**的问里最低值；任一必需问缺失 →
        视为枚举失败（返回默认 question + fallback 标记），由调用方走重试。
        """
        picks: dict[str, str] = {}
        confs: dict[str, float] = {}
        for name in ("reaction_intelligible", "reaction_relevant",
                     "reaction_consistent", "reaction_conflicting"):
            item = answers.get(name)
            if not isinstance(item, dict):
                return DEFAULT_REACTION, None, True
            choice = item.get("choice")
            if not isinstance(choice, str):
                return DEFAULT_REACTION, None, True
            picks[name] = choice
            # P1-01：confidence 只接受有限 0–1 数值（inf/nan/字符串/布尔一律不入表）。
            clamped = _clamp01(item.get("confidence"))
            if clamped is not None:
                confs[name] = clamped

        aware = picks["reaction_intelligible"]
        relevant = picks["reaction_relevant"]
        has_ok = picks["reaction_consistent"] == "present"
        has_bad = picks["reaction_conflicting"] == "present"

        # 枚举值硬校验：任何越界值都视为本轮失败（触发严格重试）
        if aware not in ("clear", "unclear"):
            return DEFAULT_REACTION, None, True
        if relevant not in ("yes", "no"):
            return DEFAULT_REACTION, None, True
        if picks["reaction_consistent"] not in ("present", "absent"):
            return DEFAULT_REACTION, None, True
        if picks["reaction_conflicting"] not in ("present", "absent"):
            return DEFAULT_REACTION, None, True

        # Round 32 第五问：汤底根本没写的核心对象 → 直接判无关。
        # 放在四问归并之前，因为四问里「说的是不是真的」无意义——对象都不存在。
        #
        # SEC-009：但 `unclear`（口误/乱码）必须**先**判——玩家发「？？？」时
        # 模型也可能把对象答成 absent，此时判 👊「无关」在语义上是错的，
        # 正确反应是 ❔。这里把 unclear 提前短路。
        if aware == "unclear":
            return "question", _confidence_for(
                picks, confs, ("reaction_intelligible",),
            ), False
        if object_check:
            obj = answers.get(_OBJECT_KEY)
            obj_choice = obj.get("choice") if isinstance(obj, dict) else None
            if obj_choice not in ("present", "absent", "no_object"):
                # 第五问缺失/越界 ⇒ 与四问同样处理：视为本轮失败，触发严格重试
                return DEFAULT_REACTION, None, True
            if obj_choice == "absent" and not _is_negated(player_message):
                # 置信度取第五问自己的；缺省时不拖累（None = 无置信信息）
                obj_conf = _clamp01(obj.get("confidence")) if isinstance(obj, dict) else None
                return "fist", obj_conf, False

        if aware == "unclear":
            reaction = "question"
        elif relevant == "no":
            reaction = "fist"
        elif has_ok and has_bad:
            reaction = "wiggle"
        elif has_ok:
            reaction = "up"
        elif has_bad:
            reaction = "down"
        else:
            reaction = "fist"

        # P2-05：置信度只取【本分支实际使用】的问——未使用分支的低置信不该拖累结论。
        #   unclear      → 只看可理解性
        #   relevant=no  → 可理解性 + 相关性（support/conflict 未被用于结论）
        #   其余         → 四问全用
        if aware == "unclear":
            used: tuple[str, ...] = ("reaction_intelligible",)
        elif relevant == "no":
            used = ("reaction_intelligible", "reaction_relevant")
        else:
            used = ("reaction_intelligible", "reaction_relevant",
                    "reaction_consistent", "reaction_conflicting")
        return reaction, _confidence_for(picks, confs, used), False

    def build_state(
        self,
        puzzle: Puzzle,
        folder: Folder,
        state: GroupState,
        player_message: str,
        *,
        include_truth: bool,
    ) -> dict[str, Any]:
        """判定上下文。truth（汤底）仅按参数注入：Jev 恒 True（架构性安全）；
        降级 Provider 由 fallback_state_truth 控制（默认 include，P0 不变量兜底）。"""
        view: dict[str, Any] = {
            "background": folder.background,
            "world_rules": folder.world_rules,
            "surface": puzzle.surface,
            "key_clues": list(puzzle.key_clues),
            "revealed_hints": puzzle.hints[: state.revealed_hints],
            "revealed_guidances": puzzle.guidances[: state.revealed_guidances],
            "confirmed_clue_indices": list(state.confirmed_clues),
            "recent_qa": list(state.recent_qa),
            "player_message": player_message,
        }
        if include_truth:
            view["truth"] = puzzle.answer_text
        return view

    # ── 后处理 ────────────────────────────────────────────────

    @staticmethod
    def _safe_noul(answer: Any) -> float:
        """noul 值提取 + clamp [0,1]；缺失/非法一律 0（不信任自由文本）。

        Round 22：兼容两种形状——Jev 原生回 {"noul": 0.7}，而 LLM（升级/降级通道）
        实测常直接回裸数字 "praise": 0.7。只认 {"noul":…} 会让升级判定的线索锁存
        与星级全部静默失效（真机 57 题探针实测：LLM 侧路答案全是裸数字）。
        """
        if isinstance(answer, (int, float)) and not isinstance(answer, bool):
            value: Any = answer
        elif isinstance(answer, dict):
            value = answer.get("noul")
        else:
            return 0.0
        clamped = _clamp01(value)
        return clamped if clamped is not None else 0.0

    async def judge_turn(
        self,
        puzzle: Puzzle,
        folder: Folder,
        state: GroupState,
        player_message: str,
        *,
        include_truth: bool,
    ) -> DecisionOutcome:
        """判定回合：组装 → Provider → 后处理（必要时升级到 LLM 深度评判）。

        Round 20 四问分解：reaction 由四问归并（``_aggregate_reaction``）。
        任一问缺失/越界 → 加严重试一次；仍失败 → ❔ 兜底。
        重试语义（评审 G3-2，方案 a）：重试通过后 **praise 与 clue 一并取自重试
        响应**——首轮响应已被整体判定不合格，其侧路答案不得参与锁存/星级。

        Round 22 低置信升级（用户 2026-11-10 要求）：主通道（Jev）给出的置信
        **≤ min_confidence** 时，自动用 LLM 再判一次（同一 state / 同一 questions），
        以 LLM 结论为准；LLM 也判不出来才回 ❔。升级失败（网络/解析）按保守路线
        回 ❔，绝不把"没判成"当成"判成了"。
        """
        questions = self.build_questions(puzzle, state)
        state_view = self.build_state(puzzle, folder, state, player_message, include_truth=include_truth)
        outcome = DecisionOutcome(provider=self._provider_name)
        # Round 31：整轮墙钟计时（主判 + 可能的升级 + 可能的自复核）。
        # 放在这里而不是 provider 内部：用户关心的是「玩家等了多久」。
        started_at = time.monotonic()

        judged = await self._judge_with(self._provider, state_view, questions, outcome)
        if judged is None:
            outcome.elapsed_ms = _elapsed_ms(started_at)
            return outcome
        reaction, confidence, answers = judged

        # 低置信（≤ 阈值）→ 先尝试升级到 LLM 深度评判，再决定是否回 ❔
        if self._min_confidence > 0.0 and confidence is not None and confidence <= self._min_confidence:
            escalated = await self._escalate(
                state_view, questions, outcome, first_pass=reaction,
                first_confidence=confidence,
            )
            if escalated is not None:
                reaction, confidence, answers = escalated
                outcome.escalated = True
                outcome.provider = self._escalation_name
            else:
                # 无升级通道 / 升级也失败：宁可不答（❔）也不给可能错误的确认
                outcome.reaction = DEFAULT_REACTION
                outcome.reaction_confidence = confidence
                outcome.low_confidence = True
                outcome.elapsed_ms = _elapsed_ms(started_at)
                return outcome

        # 升级后仍低于阈值（LLM 自报不确定）→ 同样保守回 ❔
        if (self._min_confidence > 0.0 and confidence is not None
                and confidence <= self._min_confidence):
            outcome.reaction = DEFAULT_REACTION
            outcome.reaction_confidence = confidence
            outcome.low_confidence = True
            outcome.elapsed_ms = _elapsed_ms(started_at)
            return outcome

        # Round 27：第三方视角自复核（用户 2026-11-11 提议）
        # 138 条真机基准实测：Jev 首判 58%，自复核后 62.3%（净 +6，改对 11 / 改坏 5）；
        # 而「禁止把 👊 改成 👍」这条约束消掉了全部 3 条改坏且不损失收益——
        # 原理：👊 的含义是"汤底没有涉及"，复核者没有新事实就无权把它升级为"是"。
        if self._self_review:
            reviewed = await self._review_verdict(
                state_view, player_message, reaction, outcome,
            )
            if reviewed is not None:
                reaction = reviewed
                outcome.self_reviewed = True

        outcome.reaction = reaction
        outcome.reaction_confidence = confidence

        # 2) Round 30：⭐ 直接绑线索锁存——本次新确认线索即贴星。
        # 删除独立 praise(noul) 通道：实测 gemini-3.5-flash-lite 在该问法下
        # 25 条发言给星 11 次（44%），且「丝丝干的」（仅指认凶手）稳定拿 1.0，
        # 而线索锁存仅 10 次——两者几乎不相关，⭐ 已失去提示价值。
        # 线索锁存由 clue_N 的 noul 阈值决定，是确定性事实，不存在误给。
        outcome.praise = 0.0  # 保留字段兼容旧日志读取，不再参与判定

        # 3) 线索增量：只为未确认线索出题，noul ≥ 阈值即新确认；非法下标丢弃
        for name, answer in answers.items():
            if not name.startswith("clue_"):
                continue
            try:
                index = int(name[len("clue_"):])
            except ValueError:
                continue
            if not 0 <= index < len(puzzle.key_clues):
                continue
            if index in state.confirmed_clues:
                continue
            if self._safe_noul(answer) >= self._confirm_threshold:
                outcome.newly_confirmed.append(index)
        outcome.newly_confirmed.sort()
        outcome.star = bool(outcome.newly_confirmed)
        outcome.elapsed_ms = _elapsed_ms(started_at)
        return outcome

    async def _review_verdict(
        self,
        state_view: dict[str, Any],
        player_message: str,
        reaction: str,
        outcome: DecisionOutcome,
    ) -> str | None:
        """第三方视角自复核：请模型核对首判是否正确，返回修正后的 reaction 或 None。

        设计要点（全部来自 138 条真机基准的实测结论）：
        1. **独立提示词**：不复用四问结构。若让复核者回答同样的四问，它只会重复首判者的
           结构化错误（实测那样做准确率不动）。
        2. **state 里显式给出「上一位判定者的结论」**，让复核者有明确的核对对象，
           而不是重新独立判一遍——后者与首判无差异，等于白花一次调用。
        3. **约束：不允许把 👊 升级为 👍**。👊 的语义是"汤底没有涉及"，复核者
           没有新事实就没有依据把它抬成"是"。实测该方向 3 次全错，禁用后零损失。
        4. 复核失败（超时/解析/异常）一律返回 None = 保留首判，绝不因复核挂掉而丢判定。
        """
        review_questions = {
            "review_approve": {
                "type": "choice",
                "instructions": (
                    "上一位判定者给出了他对这条提问的结论。请你以独立复核者的身份核对："
                    "这个结论是否真的符合汤底？只依据汤底原文判断，不要附和。"
                ),
                "criteria": {
                    "yes": "上一位判定者的结论正确",
                    "no": "上一位判定者的结论不正确",
                },
            },
            "review_correct": {
                "type": "choice",
                "instructions": "若你认为上一位判定者的结论不正确，正确的结论是哪一个？",
                "criteria": {
                    "up": "玩家说法与汤底相符（是）",
                    "down": "玩家说法与汤底矛盾（不是）",
                    "wiggle": "玩家说法部分对、部分错（是也不是）",
                    "fist": "汤底没有涉及玩家说的这件事（无关）",
                    "question": "无法理解玩家在问什么（口误）",
                },
            },
        }
        review_state = {
            "background": state_view.get("background", ""),
            "world_rules": state_view.get("world_rules", ""),
            "surface": state_view.get("surface", ""),
            "key_clues": state_view.get("key_clues", []),
            "truth": state_view.get("truth", ""),
            "player_message": player_message,
            "previous_verdict": REACTION_CRITERIA.get(reaction, reaction),
        }
        try:
            response = await self._provider.judge(review_state, review_questions)
        except SystemOneError as exc:
            outcome.error_kind = outcome.error_kind or exc.kind
            return None
        except Exception as exc:  # noqa: BLE001 —— 复核是旁路，绝不炸掉首判
            outcome.error_kind = outcome.error_kind or _classify_provider_error(exc)
            return None

        answers = response.get("answers", {})
        if not isinstance(answers, dict):
            return None
        approve = answers.get("review_approve")
        if not isinstance(approve, dict):
            return None
        approved = str(approve.get("choice") or "").strip().lower()
        if approved == "yes":
            return None  # 复核通过：保留首判（不产生任何改动）
        if approved != "no":
            # 非法枚举（maybe/true/空…）一律视为复核不可用，保留首判。
            # 不能把"非 yes"当成否决——那等于用模型的口胡去改判。
            return None
        correct = answers.get("review_correct")
        if not isinstance(correct, dict):
            return None
        candidate = str(correct.get("choice") or "").strip().lower()
        if candidate not in REACTION_KEYS:
            return None
        if reaction == "fist" and candidate == "up":
            # 实测该方向 3/3 全错：👊→👍 缺少新事实支撑，禁用
            return None
        return candidate

    async def _judge_with(
        self,
        provider: DecisionProviderBase,
        state_view: dict[str, Any],
        questions: dict[str, Any],
        outcome: DecisionOutcome,
        *,
        use_object_check: bool | None = None,
        single_attempt: bool = False,
    ) -> tuple[str, float | None, dict[str, Any]] | None:
        """对指定 Provider 跑一轮「请求 → 归并 → 校验失败加严一次」。

        成功返回 (reaction, confidence, 本轮权威 answers)；判定不成立返回 None
        （调用方据 outcome.fallback_used / error_kind 走 ❔ 兜底）。

        `use_object_check`：本轮是否按第五问归并。默认取 `self._object_check`；
        升级通道必须显式传 False（SEC-003：第五问是 jev 专属能力）。
        `single_attempt`：跳过 Provider 内部重试（SEC-004：升级通道只用一次），
        但 judge 层仍可在 invalid 时按 allows_retry 加严一次。
        """
        object_check = self._object_check if use_object_check is None else use_object_check
        try:
            response = await provider.judge(state_view, questions)
        except SystemOneError as exc:
            outcome.error_kind = outcome.error_kind or exc.kind
            outcome.fallback_used = True
            return None
        except Exception as exc:  # noqa: BLE001 —— 评审 P1-04：Provider 边界兜底
            # 宿主 LLM 走 RPC，失败形态是 RuntimeError/RPCError 等，不是 SystemOneError。
            # 旧实现只捕 SystemOneError ⇒ 升级通道一挂就整条判定任务静默崩溃：
            # 没有 ❔、没有日志、没有状态提交、没有表情，玩家只看到沉默而冷却已被消耗。
            outcome.error_kind = outcome.error_kind or _classify_provider_error(exc)
            outcome.fallback_used = True
            return None

        outcome.output_len += int(response.get("output_len") or 0)
        # Round 29：累积用量与缓存命中（键不存在时为 0，Jev 侧也安全）
        outcome.prompt_tokens += int(response.get("prompt_tokens") or 0)
        outcome.cache_hit_tokens += int(response.get("cache_hit_tokens") or 0)
        outcome.cache_miss_tokens += int(response.get("cache_miss_tokens") or 0)
        # Round 22：键名漂移收敛（LLM 侧通病；Jev 原生不受影响）
        answers = self._normalize_answer_keys(response.get("answers", {}))
        # Round 32：玩家原句用于第五问的否定式豁免——从 state_view 取，
        # 不额外改 _judge_with 的签名（该字段本来就在判定上下文里）。
        player_message = str(state_view.get("player_message") or "")
        reaction, confidence, invalid = self._aggregate_reaction(
            answers, player_message, object_check=object_check,
        )
        # P1-01：启用低置信兜底时，置信必须齐全且合法——但**只对保证产出 confidence
        # 的 Provider（Jev）**。降级 Provider 靠提示词约束，模型可能不遵守；若也按
        # 「缺置信 = 异常」处理，会把该 Provider 的每一次判定都打成 ❔（整局失效）。
        if (not invalid and self._min_confidence > 0.0 and confidence is None
                and getattr(provider, "guarantees_confidence", False)):
            invalid = True
        if invalid:
            # Round 28：主通道允许"只调用一次"时不重试，直接按 ❔ 兜底。
            # 用户要求 maibot_llm 一次调用出结果；多打一次会让延迟翻倍且
            # 常常只是把同一个格式错误重演一遍。
            # Round 32（SEC-004）：升级通道由 `single_attempt` 进入"judge 层不重试"
            # 分支——它内部的 max_attempts=2 已提供一次重试，两层叠加会变成 4 次。
            if single_attempt or not getattr(provider, "allows_retry", True):
                outcome.error_kind = outcome.error_kind or "invalid_reaction"
                outcome.fallback_used = True
                return None
            try:
                retry_response = await provider.judge(state_view, self._retry_questions(questions))
            except SystemOneError as exc:
                outcome.error_kind = outcome.error_kind or exc.kind
                outcome.fallback_used = True
                return None
            except Exception as exc:  # noqa: BLE001 —— 同 P1-04：重试也要兜底
                outcome.error_kind = outcome.error_kind or _classify_provider_error(exc)
                outcome.fallback_used = True
                return None
            retry_answers = self._normalize_answer_keys(retry_response.get("answers", {}))
            # Round 32 修复（SEC-001）：重试必须沿用与首判完全相同的归并规则。
            # 旧实现这里调 `_aggregate_reaction(retry_answers)`，`object_check` 退回
            # 默认 False、`player_message` 退回 ""——于是「首轮第五问答 absent 本应判
            # 👊」在重试后变成 👍，且带高置信、不再触发升级。同一轮判定前后两套规则
            # 是纯粹的正确性缺陷，不是取舍。
            reaction, confidence, invalid = self._aggregate_reaction(
                retry_answers, player_message, object_check=object_check,
            )
            outcome.output_len += int(retry_response.get("output_len") or 0)
            # Round 29：重试的用量一并累加（否则日志只记首次，成本被低估）
            outcome.prompt_tokens += int(retry_response.get("prompt_tokens") or 0)
            outcome.cache_hit_tokens += int(retry_response.get("cache_hit_tokens") or 0)
            outcome.cache_miss_tokens += int(retry_response.get("cache_miss_tokens") or 0)
            if (not invalid and self._min_confidence > 0.0 and confidence is None
                    and getattr(provider, "guarantees_confidence", False)):
                invalid = True
            if invalid:
                outcome.error_kind = outcome.error_kind or "invalid_reaction"
                outcome.fallback_used = True
                return None
            # G3-2 方案 a：重试通过后，praise/clue 一并切换到重试响应
            answers = retry_answers
        return reaction, confidence, answers

    async def _escalate(
        self,
        state_view: dict[str, Any],
        questions: dict[str, Any],
        outcome: DecisionOutcome,
        *,
        first_pass: str,
        first_confidence: float | None,
    ) -> tuple[str, float | None, dict[str, Any]] | None:
        """低置信升级：把主通道的初判交给 LLM 做**针对性复核**。

        与「同一 questions 重跑一遍」的区别：把 Jev 的结论与其把握一并写进
        state（`first_pass_reaction` / `first_pass_confidence_hint`），LLM 才能
        知道「哪一点被判成了什么」并逐项核对，而不是独立猜一次。
        实测（真机 57 题三轮）：单纯重跑修 6–9 条，带初判复核修 6–9 条且更稳
        （改坏从 1–2 条降到 0–1 条）。

        返回 None 表示升级不可用或升级失败——调用方回退到 ❔ 保守路线。
        P0：升级 Provider 只回 {answers, output_len}，模型自由文本不进任何外发面。
        """
        if self._escalation_provider is None:
            return None
        review_view = dict(state_view)
        review_view["first_pass_reaction"] = first_pass
        if first_confidence is not None:
            # 只给粗档，不给精确小数：避免 LLM 把主通道的把握当成自己的把握抄回来
            if first_confidence <= 0.2:
                review_view["first_pass_confidence_hint"] = "很低"
            elif first_confidence <= self._min_confidence:
                review_view["first_pass_confidence_hint"] = "偏低"
            else:
                review_view["first_pass_confidence_hint"] = "中等"
        # Round 32 修复（SEC-003）：第五问是 **jev 专属**能力，绝不能下发给升级通道。
        # 旧实现把 build_questions() 的产物原样传给 LLM：一是违反配置文档承诺的
        # 「仅 provider=jev 生效」，二是 LLM 答 absent 会被代码直接判 👊、绕过四问，
        # 升级只用四问和线索。
        escalation_questions = {
            key: value for key, value in questions.items() if key != _OBJECT_KEY
        }
        # Round 32 修复（SEC-004）：禁止两级重试叠加。
        # 升级 Provider 内部默认 max_attempts=2，judge 层 invalid 后还会再调一次
        # ⇒ 一条消息最坏 2×2=4 次模型调用；单次 rpc_timeout 120s 时玩家要等数分钟。
        # 收敛方式：升级通道跳过 judge 层重试（single_attempt=True），保留 provider
        # 内部那一次。这样最坏调用次数 = 2，且不需要改共享对象的私有状态
        # （并发判定下改 provider._max_attempts 会互相覆盖）。
        judged = await self._judge_with(
            self._escalation_provider, review_view, escalation_questions, outcome,
            use_object_check=False, single_attempt=True,
        )
        return judged
