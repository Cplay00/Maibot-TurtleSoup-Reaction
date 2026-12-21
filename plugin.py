"""海龟汤 Reaction 的配置、生命周期、群聊事件与 WebUI 接口。"""

from __future__ import annotations

import asyncio
import json
import re
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar, Literal

from maibot_sdk import (
    API,
    CONFIG_RELOAD_SCOPE_SELF,
    Field,
    HookHandler,
    HookResult,
    MaiBotPlugin,
    PluginConfigBase,
)
from maibot_sdk.components import Command
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder

from .core.audit import InteractionLog, now_pair, read_log_tail
from .core.catalog import (
    persona_display,
    persona_variable_labels,
    persona_variables,
    prompts_display,
)
from .core.commands import CommandRouter
from .core.constants import (
    BANK_FILE,
    COMMAND_HANDLERS,
    GROUPS_FILE,
    IDLE_PATROL_INTERVAL_SEC,
    LOG_DIR,
    PERSONA_TEXTS_FILE,
    PROMPTS_FILE,
    REACTION_EMOJI_IDS_DEFAULT,
    REACTION_LABELS,
    REASONING_MIN_TOKENS_WARN,
    RENDER_FAILED_FALLBACK,
    reaction_legend,
)
from .core.errors import TemplateError
from .core.live import LiveGames
from .core.llm_pipeline import LlmPipeline
from .core.prompts import PromptsLib
from .core.reports import ProblemReports, ReportSection
from .core.sigil import (
    COMMAND_ALIASES,
    COMMAND_SIGIL,
    COMMAND_SIGILS,
    FULLWIDTH_COMMAND_SIGIL,
    PATTERN_SIGILS,
)
from .core.state import GroupState, SessionStore
from .core.storage import atomic_write_text
from .core.store import Puzzle, PuzzleBank, correct_option_index, match_option_index
from .core.takeover import TakeoverGate, command_word, is_qq_event
from .core.texts import PersonaTexts
from .decision.client import SystemOneClient, validate_public_url
from .decision.judge import JudgeService
from .decision.provider import DecisionProviderBase, JevProvider, MaibotLLMProvider
from .qq.portal import QQPortal, classify_error


def _command_pattern(word: str) -> str:
    """宿主 @Command 的正则：`%词` 与旧写法 `/词` 同权命中，参数须有空白前导。

    `[%/]` 是正则字符类（`%` 在类中无特殊含义），整词锚定后不吃粘着后缀。
    """
    return rf"^{PATTERN_SIGILS}{re.escape(word)}(?:\s+.+)?\s*$"


def _alias_variants(*words: str) -> list[str]:
    """别名清单：规范符号 `%` 在前、旧符号 `/` 在后（宿主别名是 startswith 前缀匹配）。

    两个符号都要给——宿主 @Command 的 pattern 已双符号，但玩家的旧习惯 `%`/`/`
    都可能先被别名表命中；漏一个就会出现「某种符号写法突然不响应」。
    """
    return [f"{sigil}{word}" for word in words for sigil in COMMAND_SIGILS]


class PluginSection(PluginConfigBase):
    """插件总开关与版本信息。"""

    __ui_label__ = "插件"

    enabled: bool = Field(
        default=True,
        description="是否启用插件",
        json_schema_extra={"label": "启用插件", "hint": "关闭后闸门与判定全部停用（enabled）。一般保持开启。"},
    )
    """是否启用插件。关闭后闸门与判定全部停用；一般保持 true。"""
    config_version: str = Field(
        default="0.2.0",
        description="配置版本（结构调整时递增）",
        json_schema_extra={"label": "配置版本", "hint": "仅在配置结构变化时更新，请勿手改。"},
    )
    """配置结构版本。"""


class DecisionSection(PluginConfigBase):
    """决策模型（系统一）：游戏判定与生成的大脑。"""

    __ui_label__ = "决策模型"

    provider: Literal["jev", "maibot_llm"] = Field(
        default="maibot_llm",
        description="选择 MaiBot 模型或 Jev 系统一 API 判定",
        json_schema_extra={
            "label": "决策提供方",
            "hint": "maibot_llm 使用宿主模型；jev 需另填接口地址、密钥和模型（provider）。",
        },
    )
    """默认使用 MaiBot 已配置的模型。选择 jev 时请填写可信的 HTTPS 地址、密钥和模型。"""
    base_url: str = Field(
        default="",
        description="系统一 API Base URL（必须带 /v1，客户端在其后追加 /systemone）",
        json_schema_extra={
            "label": "接口地址",
            "hint": "系统一 API 地址，必须以 /v1 结尾，写错会 404（base_url）。",
        },
    )
    """系统一 API 地址。必须以 /v1 结尾（客户端在其后追加 /systemone）；写错会 404。"""
    api_key: str = Field(
        default="",
        description="API Key（部署时注入运行时 config.toml，禁止提交进仓库）",
        json_schema_extra={
            "label": "接口密钥",
            "hint": "仅 Jev 需要。可在管理页「API 设置」写入本地配置（api_key）。",
            "x-widget": "password",
        },
    )
    """Jev 接口密钥。管理页长期保存时会写入本地 config.toml。请限制文件的读取权限。"""
    model: str = Field(
        default="typesafe/typesafe/jev-1.14.0",
        description="决策模型 id",
        json_schema_extra={"label": "决策模型", "hint": "TypeSafe 模型全名（model）。"},
    )
    """决策模型 id（TypeSafe 全名）。更换模型版本时改这里。"""
    timeout_ms: int = Field(
        default=30000,
        description="单次判定请求超时（ms）",
        json_schema_extra={
            "label": "判定超时（毫秒）",
            "hint": "单次判定超时毫秒数，超时走 ❔ 兜底（timeout_ms）。建议 15000–60000。",
        },
    )
    """单次判定请求超时（毫秒）。超时走 ❔ 口误反应兜底；建议 15000–60000。"""
    proxy_url: str = Field(
        default="",
        description="HTTP/SOCKS5 代理地址（留空直连）",
        json_schema_extra={"label": "出站代理", "hint": "http:// 或 socks5://，可直连则留空（proxy_url）。", "x-widget": "password"},
    )
    """Jev 的出站代理，可直连时留空。使用 SOCKS5 需要 httpx 的 socks 扩展。"""
    confirm_threshold: float = Field(
        default=0.75,
        description="关键线索确认阈值：noul >= 该值即单向锁存为已确认",
        json_schema_extra={
            "label": "线索确认阈值",
            "hint": "模型把握 ≥ 此值即锁定关键线索（confirm_threshold）。0–1，建议 0.7–0.85。",
        },
    )
    """线索确认阈值：模型对该线索的把握（noul）≥ 此值即单向锁存为已确认。取值 0–1，建议 0.7–0.85。"""
    min_confidence: float = Field(
        default=0.50,
        ge=0.0,
        le=1.0,
        description="判定答案的最低置信：四问中最低一档 confidence ≤ 此值时升级 LLM（或改发❔），0=关闭",
        json_schema_extra={
            "label": "判定最低置信",
            "hint": "低于此值先由 LLM 深度再判，仍不确定才回❔；0 = 关闭兜底（min_confidence）。0–1，默认 0.50。",
        },
    )
    """判定最低置信度。四问归并结论取「本分支实际使用」的问的最低 confidence；≤ 此值时升级 LLM 深度再判，仍不足改发 ❔ 并抑制 ⭐/线索锁存。0 = 关闭（连带关闭升级）。"""
    self_review: bool = Field(
        default=True,
        description="判定后再请模型以第三方视角复核首判（可显著减少「应为不是却判成是/无关」）",
        json_schema_extra={
            "label": "判定自复核",
            "hint": "首判定稿后再复核一次，不确定时改判；138 条实测准确率 58%→62%（self_review）。",
        },
    )
    """第三方视角自复核。首判后把「汤底+提问+首判结论」交给模型核对，不一致时改判。

    真机 138 条基准：首判 58.0% → 复核后 62.3%（改对 11 / 改坏 5，净 +6）。
    约束「👊 不得升级为 👍」消除全部改坏且零损失。代价：每条判定多一次请求。
    """
    escalate_to_llm: bool = Field(
        default=True,
        description="Jev 判定置信不足时自动调用 LLM 深度再判一次（模型见「判定用独立模型」）",
        json_schema_extra={
            "label": "低置信自动升级",
            "hint": "仅 provider=jev 时生效：置信 ≤ 判定最低置信时用 LLM 再判一次（escalate_to_llm）。",
        },
    )
    """低置信自动升级开关。仅 provider=jev 生效：置信 ≤ min_confidence 时用 LLM 深度再判一次。"""
    object_check: bool = Field(
        default=True,
        description="判定时先确认玩家提到的核心对象是否在汤底出现（不在则直接判无关）",
        json_schema_extra={
            "label": "对象存在性前置",
            "hint": "仅 provider=jev 时生效：多问一题「核心对象在汤底出现过吗」，不在就直接👊。"
                    "138 题实测 Jev 通道 fist 判对 50%→71%（object_check）。",
        },
    )
    """仅 Jev 生效。额外判断提问中的核心对象是否出现在汤底，帮助区分「无关」和「不是」。"""
    judge_llm_override: bool = Field(
        default=False,
        description="LLM 判定使用独立任务/模型（与文本生成分开配置）",
        json_schema_extra={
            "label": "判定用独立模型",
            "hint": "开启后「LLM 判定」不再跟随文本生成模型，改用下方两项（judge_llm_override）。",
        },
    )
    """LLM 判定（jev 低置信升级 / maibot_llm 降级主通道）是否使用独立的任务名或模型。

    关闭（默认）＝与文本生成共用 [llm] 参数，行为与 Round 22 一致。
    开启后由 judge_llm_task_name / judge_llm_model_name 决定，两者都留空则仍回落 [llm]。
    """
    judge_llm_task_name: str = Field(
        default="",
        description="LLM 判定专用任务名（仅开启独立模型时生效；留空回落文本生成）",
        json_schema_extra={
            "label": "判定任务名",
            "hint": "仅「判定用独立模型」开启时生效；留空则沿用文本生成的任务名（judge_llm_task_name）。",
        },
    )
    """LLM 判定专用任务名。仅 judge_llm_override 开启时生效；留空回落 [llm].task_name。"""
    judge_llm_model_name: str = Field(
        default="",
        description="LLM 判定专用模型名（仅开启独立模型时生效；留空回落文本生成）",
        json_schema_extra={
            "label": "判定指定模型",
            "hint": "非空时直接指定判定模型，优先于判定任务名（judge_llm_model_name）。",
        },
    )
    """LLM 判定专用模型名。仅 judge_llm_override 开启时生效；非空时覆盖任务名，留空回落 [llm].model_name。"""
    fallback_state_truth: Literal["include", "exclude"] = Field(
        default="include",
        description="MaiBot 模型判定时是否附带汤底正文",
        json_schema_extra={
            "label": "MaiBot 判定附带答案",
            "hint": "include 附带正文，exclude 省略正文。两者均会发送关键线索（fallback_state_truth）。",
        },
    )
    """适用于 MaiBot 主判和低置信升级。Jev 接口始终收到汤底。"""


class LLMSection(PluginConfigBase):
    """文本生成模型：题库加工与人设生成使用的宿主模型。"""

    __ui_label__ = "文本生成"

    task_name: str = Field(
        default="utils",
        description="Maibot 模型任务名（utils/planner/replyer 等）；model_name 为空时生效",
        json_schema_extra={
            "label": "任务名",
            "hint": "宿主模型任务名（task_name）；指定模型为空时生效。",
        },
    )
    """宿主 LLM 任务名（utils/planner/replyer 等）。仅 provider=maibot_llm 及题库生成使用；model_name 为空时生效。"""
    model_name: str = Field(
        default="",
        description="具体模型名（非空时直选该模型，覆盖 task_name）",
        json_schema_extra={"label": "指定模型", "hint": "具体模型名，非空时覆盖任务名（model_name）。"},
    )
    """具体模型名。非空时直选该模型并覆盖 task_name；留空走任务默认。"""
    temperature: str = Field(
        default="",
        description="采样温度（可留空字符串；留空＝调用时不传该参数，用模型默认值）",
        json_schema_extra={
            "label": "采样温度",
            "hint": "留空＝不发送该参数，用模型默认值（temperature）。建议 0.5–0.9，范围 0–2。",
        },
    )
    """采样温度（可留空字符串）。空串＝调用时不传该参数；非法数值按未设置处理并告警，不抛错。"""
    max_tokens: int = Field(
        default=2048,
        description="最大 token 数全局默认（随每次 LLM 调用透传）",
        json_schema_extra={
            "label": "最大 token 数",
            "hint": "单次生成上限（max_tokens）。部分模型的思考也占额度。出题和验题各至少请求 3072 个 token。",
        },
    )
    """单次生成最大 token 数。部分模型的思考也占额度，过小可能截断正文。出题和验题各至少请求 3072 个 token。"""
    rpc_timeout_ms: int = Field(
        default=120000,
        description="插件调用宿主 LLM 的 RPC 最长等待（毫秒）",
        json_schema_extra={
            "label": "生成 RPC 超时（毫秒）",
            "hint": "插件调用宿主 LLM 的最长等待时间（rpc_timeout_ms）。宿主默认只等 30000ms，长文生成会被误判超时。建议 120000–180000。",
        },
    )
    """插件调用宿主 LLM 的 RPC 最长等待（毫秒，rpc_timeout_ms）。宿主默认只等 30000ms，长文生成会被误判超时；建议 120000–180000。"""


class GameSection(PluginConfigBase):
    """游戏规则与节奏。"""

    __ui_label__ = "游戏"

    true_random_enabled: bool = Field(
        default=False,
        description="允许选册后用 %开汤 真随机 现场出题",
        json_schema_extra={
            "label": "真随机开汤",
            "hint": "使用宿主 LLM 现场出题和验题，仅通关后收入所选题册（true_random_enabled）。",
        },
    )
    """选册后可发 %开汤 真随机。每局调用宿主 LLM 出题、验题，通关后自动入库。"""

    hint_limit: int = Field(
        default=3,
        description="每题提示（关键线索）放出上限",
        json_schema_extra={"label": "提示条数上限", "hint": "单题最多可用的提示条数（hint_limit）。建议 2–5。"},
    )
    """每题 %提示 可放出的条数上限。超出后回复「线索已用尽」。建议 2–5。"""
    guidance_limit: int = Field(
        default=5,
        description="每题指引（推理目标）放出上限",
        json_schema_extra={"label": "指引发数上限", "hint": "单题最多的推理目标数（guidance_limit）。建议 3–5。"},
    )
    """每题 %指引 可放出的条数上限。超出后回复「路标用尽」。建议 3–5。"""
    max_questions_per_game: int = Field(
        default=0,
        ge=0,
        description="每局提问上限：达到后不再受理新提问（0 = 无限制，默认）",
        json_schema_extra={
            "label": "每局提问上限",
            "hint": "一局最多受理多少次提问；0 = 不限制（max_questions_per_game）。填空题留空即 0。",
        },
    )
    """每局提问上限。达到后新提问回复「本局提问已用尽」且不进判定、不消耗冷却；
    已解答的选择题作答与 %提示/%指引 不受此限。0 = 无限制（默认）。"""
    idle_timeout_min: int = Field(
        default=15,
        description="无 @bot 活动超过该分钟数即结束本局",
        json_schema_extra={
            "label": "无活动超时（分钟）",
            "hint": "超时自动结束本局，0 = 永不（idle_timeout_min）。建议 10–30。",
        },
    )
    """无 @bot 活动的超时分钟数，超时自动结束本局。0 = 永不超时；建议 10–30。"""
    idle_action: Literal["announce", "silent"] = Field(
        default="announce",
        description="超时行为：announce=播报汤底并结束；silent=静默结束（不剧透）",
        json_schema_extra={
            "label": "超时行为",
            "hint": "announce = 公布答案收场；silent = 静默退出（idle_action）。",
        },
    )
    """超时行为。announce = 公布汤底收场；silent = 静默退出不剧透。"""
    takeover_mode: Literal["full", "only_at"] = Field(
        default="full",
        description="游戏中接管范围：full=该群全部消息拦截（MaiBot 静音）；only_at=仅拦 @bot 消息",
        json_schema_extra={
            "label": "接管范围",
            "hint": "full = 游戏中全群由插件接管（推荐）；only_at = 只拦 @bot 消息（takeover_mode）。",
        },
    )
    """游戏中接管范围。full = 该群所有消息由插件接管（MaiBot 全程静音，推荐）；only_at = 只拦 @bot 消息。"""
    clear_default_ratio: float = Field(
        default=0.6,
        description="默认通关阈值比例：已确认关键线索 >= ceil(比例×线索数) 判定通关（可按题覆盖）",
        json_schema_extra={
            "label": "通关阈值比例",
            "hint": "确认线索数 ≥ ceil(线索数 × 该值) 即通关（clear_default_ratio）。0.1–1.0。",
        },
    )
    """通关阈值比例。已确认线索数 ≥ ceil(本题线索数 × 该值) 即通关。取值 0.1–1.0；题面可按题覆盖。"""
    praise_threshold: float = Field(
        default=0.8,
        description="【已废弃】Round 30 起 ⭐ 直接绑「本次发现关键线索」，不再由 praise 打分决定",
        json_schema_extra={
            "label": "精彩提问阈值（已废弃）",
            "hint": "已废弃：⭐ 现在只在「本次确认了新关键线索」时贴出，本项不再参与判定"
                    "（praise_threshold）。保留仅为兼容旧配置。",
        },
    )
    """【已废弃，Round 31 批 C 明确标注】原本是"praise 分 ≥ 此值就贴 ⭐"的阈值。

    Round 30 已把 ⭐ 改绑为 `bool(newly_confirmed)`（见 decision/judge.py），
    本项**不再被任何判定路径读取**；`JudgeService._praise_threshold` 只保存不使用。
    保留字段是为了不让线上已有的 config.toml 因为缺键而报错（Host 会按默认值补齐），
    也避免一次性破坏 21 处旧测试构造。管理员看到「已废弃」即可不再调它。
    """
    reaction_emoji_ids: dict[str, int] = Field(
        default_factory=lambda: dict(REACTION_EMOJI_IDS_DEFAULT),
        description="反应 emoji 十进制码点映射（up/down/wiggle/fist/question/star）",
        json_schema_extra={
            "label": "反应表情码点",
            "hint": "六个反应 emoji 的十进制 Unicode 码点映射（reaction_emoji_ids）。非必要不改。",
        },
    )
    """六个反应 emoji 的十进制码点映射（up/down/wiggle/fist/question/star）。非必要不改。"""
    max_recent_qa: int = Field(
        default=10,
        description="送入判定 state 的最近问答条数",
        json_schema_extra={
            "label": "判定上下文条数",
            "hint": "送入判定的最近问答条数（max_recent_qa）。建议 5–15。",
        },
    )
    """送入判定 state 的最近问答条数（模型可见的上下文长度）。建议 5–15；越大越费 token。"""
    user_cooldown_sec: float = Field(
        default=5.0,
        description="单用户判定冷却秒数（防刷屏）",
        json_schema_extra={
            "label": "提问冷却（秒）",
            "hint": "同一玩家两次提问的最小间隔（user_cooldown_sec）。建议 3–10。",
        },
    )
    """同一用户两次提问的最小间隔秒数（冷却期内回提示，不消耗判定）。建议 3–10。"""
    collect_chat_log: bool = Field(
        default=False,
        description="将玩家的游戏指令和提问原文保存到群日志",
        json_schema_extra={
            "label": "记录玩家消息",
            "hint": "默认关闭。开启后记录昵称、游戏指令与提问原文（collect_chat_log）。",
        },
    )
    """开启后会保存游戏指令（含局外指令）及普通局提问。关闭后停止采集，已有日志保留。"""
    max_concurrent_tasks: int = Field(
        default=32,
        description="普通指令和 AI 生成分别使用此并发上限",
        json_schema_extra={
            "label": "指令与生成并发上限",
            "hint": "两类任务独立计数。设为 4 时，最多同时处理 4 条指令和 4 个生成任务。",
        },
    )
    """普通指令与 AI 生成各自的并发上限。"""
    max_concurrent_judgments: int = Field(
        default=16,
        ge=1,
        le=128,
        description="判定任务的独立并发额度（可在总上限之外再开，保证提问不被生成挤占）",
        json_schema_extra={
            "label": "判定并发额度",
            "hint": "可同时在途的判定数；判定与生成分池，长跑生成不会把提问挤成「忙碌」（max_concurrent_judgments）。",
        },
    )
    """判定并发额度。判定与生成分池计数：生成任务再多，也不会把玩家提问挤成「忙碌」。"""


class ReplySection(PluginConfigBase):
    """回复发送方式。"""

    __ui_label__ = "回复发送"

    reply_mode: Literal["auto", "force_c"] = Field(
        default="auto",
        description="引用回复路径：auto=A→B→C 自动降级；force_c=固定走 OneBot 透传",
        json_schema_extra={
            "label": "回复路线",
            "hint": "auto = 引用回复失败自动降级纯文本（推荐）；force_c = 固定 OneBot 透传（reply_mode）。",
        },
    )
    """文字回复路线。auto = 引用回复失败自动降级到纯文本（推荐）；force_c = 固定 OneBot 透传（排障用）。"""
    star_overlay: Literal["overlay", "single"] = Field(
        default="overlay",
        description="praise 贴星行为：overlay=在反应之外追加贴 ⭐（多贴保留与否需实机验证）；single = 只留一个反应（不贴⭐），多贴覆盖的后端上用它保住『是/不是』答案",
        json_schema_extra={
            "label": "⭐ 贴星行为",
            "hint": "overlay = 反应外再贴 ⭐；single = 只贴判定反应（star_overlay）。覆盖式后端用 single。",
        },
    )
    """⭐ 贴星行为。overlay = 反应之外再贴一颗 ⭐；single = 只贴判定反应不贴 ⭐（后端多次贴表情会互相覆盖时用它保住『是/不是』答案）。"""


class PersonaSection(PluginConfigBase):
    """主持人的说话风格。"""

    __ui_label__ = "人设"

    active_persona: str = Field(
        default="default",
        description="persona_texts.json 中使用的人设组",
        json_schema_extra={
            "label": "启用人设组",
            "hint": "文案组名（active_persona）。default = 名侦探风；base = 基础文案。",
        },
    )
    """启用的主持 persona 组名（对应 persona_texts.json 的 personas 键）。default = 名侦探风；base = 基础文案。"""
    bot_name: str = Field(
        default="",
        description="bot 展示名（仅供自定义模板 {bot_name} 使用；内置模板已由 bot 直接代入，不再引用此字段）",
        json_schema_extra={
            "label": "bot 展示名",
            "hint": "仅供自定义模板 {bot_name} 使用（bot_name）。内置模板已直接代入，留空即可。",
        },
    )
    """bot 展示名。仅供自定义模板里的 {bot_name} 占位符使用；内置模板已全部直接代入说话，留空即可。"""


class TurtleSoupConfig(PluginConfigBase):
    """海龟汤 Reaction 完整配置。"""

    plugin: PluginSection = Field(default_factory=PluginSection)
    decision: DecisionSection = Field(default_factory=DecisionSection)
    llm: LLMSection = Field(default_factory=LLMSection)
    game: GameSection = Field(default_factory=GameSection)
    reply: ReplySection = Field(default_factory=ReplySection)
    persona: PersonaSection = Field(default_factory=PersonaSection)
    report: ReportSection = Field(default_factory=ReportSection)
    """连续失败时向 QQ 插件管理员私信报告。"""


class _TaskOutcome:
    """后台任务的 (结果, 管理页标注) 包装（Round 8）。

    flags 是给 WebUI 预览的确定性标注（原文即答案/去疑问句/偏离回退计数），
    只进任务槽位 ts_task_get，【绝不】混进 result 本体——persona 草稿会被整包
    应用合并，夹带键会写进玩家面模板文件。
    """

    __slots__ = ("flags", "result")

    def __init__(self, result: Any, flags: dict[str, Any] | None = None) -> None:
        self.result = result
        self.flags = dict(flags or {})


class TurtleSoupPlugin(MaiBotPlugin):
    """海龟汤 Reaction 插件。

    G0 范围：仅装配与生命周期。takeover/commands/decision/portal/webui
    按 G2~G5 逐门上线（进度见 BUILD-STATUS.md）。
    """

    config_model = TurtleSoupConfig

    def _parse_temperature(self, raw: str) -> float | None:
        """Round 6 裁决：temperature 是可留空字符串。

        空串 ⇒ None（调用时不传该参数，用模型默认值）；非法数值 ⇒ 当未设置并告警，不抛错——
        抛错会让用户改的配置存不进去（tomlkit 对 None/坏值的失败链路更隐蔽）。
        """
        text = str(raw or "").strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            with suppress(Exception):  # 告警失败不影响主流程
                self.ctx.logger.warning("采样温度配置非法（%r），按未设置处理：调用时不传该参数", raw)
            return None

    def __init__(self) -> None:
        super().__init__()
        self._bank: PuzzleBank | None = None
        self._sessions: SessionStore | None = None
        self._texts: PersonaTexts | None = None
        self._portal: QQPortal | None = None
        self._router: CommandRouter | None = None
        self._live: LiveGames | None = None
        self._gate: TakeoverGate | None = None
        self._judge_service: JudgeService | None = None
        self._jev_client: SystemOneClient | None = None
        self._prompts: PromptsLib | None = None
        self._pipeline: LlmPipeline | None = None
        # 批 D #12：统一交互日志（ask / cmd / judge 一个文件），按群缓存
        self._logs: dict[str, InteractionLog] = {}
        self._tasks_registry: dict[str, dict[str, Any]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._command_tasks: set[asyncio.Task] = set()
        self._judge_tasks: set[asyncio.Task] = set()
        self._gen_tasks: set[asyncio.Task] = set()
        # 批 A #1：空闲巡检任务（on_load 起、on_unload 取消）
        self._patrol_task: asyncio.Task | None = None
        self._reports: ProblemReports | None = None

    def _record_result(self, source: str, kind: str = "") -> None:
        if self._reports is not None and self.config.plugin.enabled:
            self._reports.record(source, kind)

    async def _configure_reports(self) -> None:
        if self._reports is not None:
            if self.config.plugin.enabled and self._reports.settings == self.config.report:
                return
            await self._reports.close()
            self._reports = None
        if self.config.plugin.enabled:
            self._reports = ProblemReports(self.ctx, self.config.report)

    async def on_load(self) -> None:
        """装配：存储（热重载恢复）→ 文案 → 门户探测 → 指令路由 → 闸门。"""
        self._bank = PuzzleBank(
            self.ctx.paths.data_dir / BANK_FILE,
            hint_limit=self.config.game.hint_limit,
            guidance_limit=self.config.game.guidance_limit,
            clear_default_ratio=self.config.game.clear_default_ratio,
        )
        bank_note = await self._bank.load()
        self._sessions = SessionStore(self.ctx.paths.data_dir / GROUPS_FILE)
        groups_note = await self._sessions.load()
        # 批 A #5：数据文件损坏已改名留档并以空数据启动——必须在日志里说清，
        # 否则管理员只会看到"题库突然空了"而无从追溯。
        for note in (bank_note, groups_note):
            if note:
                self.ctx.logger.warning("数据装载降级：%s", note)
        self._texts = PersonaTexts(
            self.ctx.paths.data_dir / PERSONA_TEXTS_FILE,
            persona=self.config.persona.active_persona,
            bot_name=self.config.persona.bot_name,
        )
        await self._texts.load()
        self._prompts = PromptsLib(self.ctx.paths.data_dir / PROMPTS_FILE)
        await self._prompts.load()
        self._pipeline = LlmPipeline(
            self.ctx,
            self._prompts,
            hint_limit=self.config.game.hint_limit,
            guidance_limit=self.config.game.guidance_limit,
        )
        self._pipeline.bind_llm_config(
            task_name=self.config.llm.task_name,
            model_name=self.config.llm.model_name,
            temperature=self._parse_temperature(self.config.llm.temperature),
            max_tokens=self.config.llm.max_tokens,
            rpc_timeout_ms=self.config.llm.rpc_timeout_ms,
        )
        await self._configure_reports()
        self._portal = QQPortal(self.ctx, logger=self.ctx.logger, record=self._record_result)
        await self._portal.probe_prefix()
        self._judge_service = self._build_judge_service()
        self._live = LiveGames(
            self._bank, self._sessions, self._pipeline, self._send_template_text, self.ctx.logger,
            enabled=self.config.game.true_random_enabled and self.config.plugin.enabled,
            record=self._record_result,
        )
        self._router = CommandRouter(
            self._bank,
            self._sessions,
            self._texts,
            live=self._live,
            hint_limit=self.config.game.hint_limit,
            guidance_limit=self.config.game.guidance_limit,
        )
        self._gate = TakeoverGate(
            self._sessions,
            self._router,
            self._texts,
            self._portal,
            cooldown_sec=self.config.game.user_cooldown_sec,
            spawn=self._spawn_command,
            spawn_live=self._spawn,
            spawn_judge=self._spawn_judge,
            resolve_stream=self._resolve_stream,
            expire_idle=self._expire_idle,
            judge=self._judge_turn,  # G3：真实判定回调
            sample=self._sample_player_message,  # Round 25：玩家消息样本
            takeover_mode=self.config.game.takeover_mode,
            reply_mode=self.config.reply.reply_mode,
            max_questions_per_game=self.config.game.max_questions_per_game,
            logger=self.ctx.logger,
        )
        self._patrol_task = asyncio.create_task(self._idle_patrol_loop())
        self.ctx.logger.info(
            "海龟汤Reaction 已加载: config_version=%s provider=%s model=%s folders=%d groups=%d adapter_prefix=%s",
            self.config.plugin.config_version,
            self.config.decision.provider,
            self._judge_model_label(),
            self._bank.folder_count(),
            len(self._sessions.group_ids()),
            self._portal.prefix,
        )

    async def on_unload(self) -> None:
        if self._reports is not None:
            await self._reports.close()
            self._reports = None
        if self._live:
            self._live.configure(False)
        if self._patrol_task is not None:
            self._patrol_task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._patrol_task
            self._patrol_task = None
        if self._sessions is not None:
            self._sessions.close()
        tasks = tuple(self._tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks_registry.clear()
        if self._jev_client is not None:
            await self._jev_client.aclose()
            self._jev_client = None
        self.ctx.logger.info("海龟汤Reaction 已卸载")

    # ── Round 8 A4：10 条指令注册为宿主 Command 组件 ─────────────
    # 作用：宿主「注册组件」页可见 + hook 闸门失效时的兜底执行链路。
    # 顺序事实（MaiBot-core bot.py:900-906 vs :992）：chat.receive.before_process
    # 的 abort 直接 return，_process_commands 在其后——本插件 hook 已把全部纯
    # 指令先行截获，因此真机上 @Command 不会与 hook 双发；此链路只在
    # hook 未生效时兜底。游戏内提问（自由文本）仍走 hook，与本块无关。
    # pattern 一律 ^{符号}词 严格锚定 + 参数须有空白前导，绝不误吃「%帮助我」这类聊天；
    # Round 24：起手符号规范为 `%`，pattern/别名同时接受旧符号 `/`（玩家旧习惯不断档）。
    # 别名匹配在宿主侧是 startswith 前缀匹配（比正则更宽），由 _canonical_slash
    # 统一做严格校验，不属于我们指令的文本放行（intercept=False）。

    @Command("ts_cmd_help", description="海龟汤 · 玩法帮助", pattern=_command_pattern("帮助"),
             aliases=_alias_variants("help", "h"))
    async def ts_cmd_help(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_folders", description="海龟汤 · 列出/选择题册", pattern=_command_pattern("题册"),
             aliases=_alias_variants("类别", "选题"))
    async def ts_cmd_folders(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_puzzles", description="海龟汤 · 列出/选择题目", pattern=_command_pattern("题目"),
             aliases=_alias_variants("列表"))
    async def ts_cmd_puzzles(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_start", description="海龟汤 · 开局", pattern=_command_pattern("开汤"))
    async def ts_cmd_start(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_hint", description="海龟汤 · 放出一条提示", pattern=_command_pattern("提示"))
    async def ts_cmd_hint(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_guidance", description="海龟汤 · 给出一条指引", pattern=_command_pattern("指引"))
    async def ts_cmd_guidance(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_current", description="海龟汤 · 重看汤面", pattern=_command_pattern("当前"))
    async def ts_cmd_current(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_progress", description="海龟汤 · 查看还原进度", pattern=_command_pattern("进度"))
    async def ts_cmd_progress(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_quit", description="海龟汤 · 不看答案离场", pattern=_command_pattern("结束"))
    async def ts_cmd_quit(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    @Command("ts_cmd_answer", description="海龟汤 · 公布答案散场", pattern=_command_pattern("答案"))
    async def ts_cmd_answer(self, **kwargs: Any) -> tuple[bool, str | None, bool]:
        return await self._handle_slash(kwargs)

    def _canonical_slash(self, text: str) -> str | None:
        """把宿主匹配到的文本归一为我们的一条指令（统一成 `%词`）；不属于则 None。

        别名（help/h）在宿主是前缀匹配，可能误中 `%hello` 之类聊天——别名替换回
        指令词后，仍须满足「命令词开头 + 参数前有空白」才放行执行。
        旧符号 `/`、全角 `％`（中文输入法下极常见）与规范符号 `%` 同权；
        返回值一律归一为半角 `%`，下游只认一种写法。
        """
        raw = text.strip()
        if len(raw) < 2 or raw[0] not in (*COMMAND_SIGILS, FULLWIDTH_COMMAND_SIGIL):
            return None
        body = raw[1:]
        for alias in sorted(COMMAND_ALIASES, key=len, reverse=True):
            if body == alias or body.startswith((alias + " ", alias + "\t", alias + "\n")):
                body = COMMAND_ALIASES[alias] + body[len(alias):]
                break
        for name in COMMAND_HANDLERS:
            if body == name or body.startswith((name + " ", name + "\t", name + "\n")):
                return COMMAND_SIGIL + body
        return None

    async def _handle_slash(self, kwargs: dict[str, Any]) -> tuple[bool, str | None, bool]:
        """@Command 共用执行体：复用 CommandRouter + texts.render + portal 发送。

        response_text 恒为 None、发送走 portal（引用回复降级链 + storage_message=False，
        与 hook 链路一致）：宿主是否代发 response_text 因版本而异，自发是双保险，
        两种宿主行为下都恰好只发一条。P0 不变量同样适用——文案只来自模板渲染。
        """
        if self._router is None or self._texts is None or self._portal is None \
                or self._gate is None or self._sessions is None:
            return False, None, True  # 未装配（组件随装配声明，理论上不可达）：吞掉，绝不放给 LLM
        if not self.config.plugin.enabled:
            # 批 A #7：插件被管理员关闭 ⇒ hook 与 @Command 两条链路都不得接管群聊。
            # 这里返回「不拦截、无文本」，把消息完整交还 MaiBot 正常流程。
            return True, None, False
        message = kwargs.get("message")
        if not is_qq_event(kwargs) or (isinstance(message, dict) and not is_qq_event(message)):
            return True, None, False
        message_id = message.get("message_id") if isinstance(message, dict) else None
        text = str(kwargs.get("text") or "").strip()
        canonical = self._canonical_slash(text)
        if canonical is None:
            return True, None, False  # 别名误中（如 /hello）：不拦截，交还聊天链路
        group_id = str(kwargs.get("group_id") or "")
        if not group_id:
            return True, None, False  # 私聊不在本插件职责内（与 hook triage 同口径）
        stream_id = str(kwargs.get("session_id") or kwargs.get("stream_id") or "").strip()
        received_at = time.time()
        if self._router.parse(canonical) == ("start", "真随机"):
            # 与 Hook 共用后台入口，避免现场出题超过宿主命令的 RPC 时限。
            if not self._spawn(self._gate._run_command(
                group_id, str(kwargs.get("user_id") or ""), message_id, canonical, stream_id=stream_id, received_at=received_at,
            )):
                await self._send_template_text(group_id, message_id, "busy", {})
            return True, None, True
        state = None
        key, variables = "", dict[str, Any]()
        try:
            state = await self._gate._ensure_state(group_id, stream_id)
            if await self._expire_idle(group_id, received_at) and command_word(canonical) != "开汤":
                return True, None, True
            started_at = state.started_at
            await self._sample_slash_message(group_id, str(kwargs.get("user_id") or ""), canonical, state)
            if state is not self._sessions.peek(group_id) or state.started_at != started_at:
                return True, None, True
            key, variables = await self._router.handle(
                group_id, str(kwargs.get("user_id") or ""), canonical, state=state, received_at=received_at,
            )
        except TemplateError as exc:
            key, variables = exc.key, dict(exc.variables)
        except Exception as exc:  # noqa: BLE001 —— 命令边界：状态机/存储异常不下发任何文本
            with suppress(Exception):
                self.ctx.logger.warning("命令组件执行失败: %s", exc)
            return True, None, True
        if not key:
            return True, None, False  # 未知指令兜底放行（与 hook 口径一致）
        if state is None:
            return True, None, True  # 无状态可发送：静默拦截
        puzzle_no, started_at = state.puzzle_no, state.started_at
        try:
            text_out = self._texts.render(key, **variables)
            result = await self._portal.send_reply(
                state.stream_id, text_out, message_id, group_id=group_id, mode=self.config.reply.reply_mode,
            )
            if result and result.get("ok"):
                return True, None, True
            self.ctx.logger.warning("命令组件发送失败 group=%s key=%s", group_id, key)
        except Exception as exc:  # noqa: BLE001 —— 发送失败后仍拦截，避免宿主重复应答
            self.ctx.logger.warning("命令组件发送失败: %s", type(exc).__name__)
        if key == "start_game":
            await self._sessions.finish_if_epoch(
                group_id, epoch_puzzle_no=puzzle_no, epoch_started_at=started_at,
            )
        return True, None, True

    async def on_config_update(self, scope: str, config_data: dict[str, Any], version: str) -> None:
        if scope == CONFIG_RELOAD_SCOPE_SELF:
            await self._configure_reports()
            self._texts.set_persona(
                self.config.persona.active_persona,
                self.config.persona.bot_name,
            )
            if self._gate is not None:
                self._gate.configure(
                    takeover_mode=self.config.game.takeover_mode,
                    reply_mode=self.config.reply.reply_mode,
                    # 批 A #8：冷却秒数必须随热更新下推，否则改配置要重启才生效。
                    cooldown_sec=self.config.game.user_cooldown_sec,
                    # 批 B：每局提问上限同理（改上限对进行中的局立即生效）
                    max_questions_per_game=self.config.game.max_questions_per_game,
                )
            # Round 23：上限类配置必须逐层下推。原先只重建判定服务，而
            # PuzzleBank / LlmPipeline / CommandRouter 在 __init__ 各存了一份
            # hint_limit / guidance_limit ⇒ 用户改 [game] 后「看着改了、实际没生效」
            # （AI 仍按旧条数生成、保存校验仍按旧上限拒绝、%提示 仍按旧上限截断）。
            if self._bank is not None:
                self._bank.bind_limits(
                    hint_limit=self.config.game.hint_limit,
                    guidance_limit=self.config.game.guidance_limit,
                    clear_default_ratio=self.config.game.clear_default_ratio,
                )
            if self._pipeline is not None:
                self._pipeline.bind_limits(
                    hint_limit=self.config.game.hint_limit,
                    guidance_limit=self.config.game.guidance_limit,
                )
            if self._live is not None:
                self._live.configure(self.config.game.true_random_enabled and self.config.plugin.enabled)
            if self._router is not None:
                self._router.bind_limits(
                    hint_limit=self.config.game.hint_limit,
                    guidance_limit=self.config.game.guidance_limit,
                )
            # Round 25 / 批 D：采样开关热更新（关闭后立即停写玩家消息；
            # 判定记录不受影响，已存在的历史记录保持可读）
            for group_log in self._logs.values():
                group_log.bind_enabled(bool(self.config.game.collect_chat_log))
            if self._pipeline is not None:
                self._pipeline.bind_llm_config(
                    task_name=self.config.llm.task_name,
                    model_name=self.config.llm.model_name,
                    temperature=self._parse_temperature(self.config.llm.temperature),
                    max_tokens=self.config.llm.max_tokens,
                    rpc_timeout_ms=self.config.llm.rpc_timeout_ms,
                )
            if not self.config.plugin.enabled:
                for task in tuple(self._tasks):
                    task.cancel()
            await self._refresh_judge_service()
            self.ctx.logger.info(
                "插件配置已更新: version=%s provider=%s",
                version,
                self.config.decision.provider,
            )
        else:
            self.ctx.logger.info("全局配置广播: scope=%s version=%s", scope, version)

    # ── WebUI 端点（G5）：全部为 @API(version="1")，不经 public 暴露 ──
    # 红线：无文件上传/领取通道（导入=粘贴文本、导出=前端文本复制——沙箱 iframe
    # 无 allow-downloads，Blob 下载不可用）；api_key 一律打码；
    # 生成类 action 立即返回 task_id（不阻塞）。

    @staticmethod
    def _mask_key(key: str) -> str:
        if not key:
            return ""
        if len(key) <= 8:
            return "•••"
        return f"{key[:4]}…{key[-4:]}"

    @staticmethod
    def _loads_obj(raw: str, field: str) -> dict[str, Any]:
        """G7-3：结构化入参统一以 JSON 字符串传输（Host 只对 scalar 参数做安全校验）。

        `validate_args` 会把未声明 properties 的 object 参数判为非法，故所有
        object 级入参都改走字符串，在服务端解析后再交给 store 做原有的逐字段校验。
        """
        try:
            value = json.loads(raw or "{}")
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{field} 不是合法 JSON: {exc}") from exc
        if not isinstance(value, dict):
            raise TypeError(f"{field} 必须是一个 JSON 对象")
        return value

    def _register_task(self, kind: str, coro) -> dict[str, Any]:
        """生成类任务投递：立即返回 {task_id, status}；绝不阻塞调用方。"""
        import uuid as _uuid

        task_id = _uuid.uuid4().hex[:12]
        slot: dict[str, Any] = {"task_id": task_id, "kind": kind, "status": "running",
                                "result": None, "error_kind": ""}
        self._tasks_registry[task_id] = slot

        async def _runner() -> None:
            try:
                outcome = await coro
                if isinstance(outcome, _TaskOutcome):
                    slot["result"] = outcome.result
                    slot["flags"] = outcome.flags  # Round 8：管理页预览标注，随 ts_task_get 下发
                else:
                    slot["result"] = outcome
                slot["status"] = "done"
                self._record_result("generate")
            except asyncio.CancelledError:
                slot["status"] = "cancelled"
            except Exception as exc:  # noqa: BLE001 —— 任务边界：异常统一归档（P0 不外发玩家面）
                slot["status"] = "error"
                slot["error_kind"] = getattr(exc, "kind", "error")
                if slot["error_kind"] not in ("empty_input", "unknown_field", "unsolvable"):
                    self._record_result("generate", str(slot["error_kind"]))
                # Round 6：错误详情只进管理页失败任务槽（error_message=我们的文案；
                # error_log=底层原始片段 ≤2KB，SystemOneError.raw / 其它异常为空）。
                # 绝不进 send_reply / ts_logs_get / 任何玩家可见面（回归锁死）。
                slot["error_message"] = str(exc)[:2048]
                error_log = str(getattr(exc, "raw", "") or "")
                if error_log:
                    slot["error_log"] = error_log[:2048]

        runner_coro = _runner()
        if not self._spawn(runner_coro):
            self._tasks_registry.pop(task_id, None)
            coro.close()
            runner_coro.close()
            return {"task_id": "", "status": "busy", "kind": kind}
        return {"task_id": task_id, "status": "running", "kind": kind}

    def _require_runtime(self) -> None:
        if self._bank is None or self._sessions is None or self._texts is None \
                or self._prompts is None or self._pipeline is None or self._portal is None:
            raise RuntimeError("插件尚未完成装配")

    def _judge_model_label(self) -> str:
        if self.config.decision.provider == "jev":
            return self.config.decision.model
        task, model = self._judge_llm_params()
        return model or f"{task}（任务默认）"

    @API("ts_overview", version="1")
    async def ts_overview(self) -> dict[str, Any]:
        self._require_runtime()
        groups = self._sessions.group_ids()
        in_game = [gid for gid in groups if (state := self._sessions.peek(gid)) and state.in_game]
        puzzle_total = 0
        for no in range(1, self._bank.folder_count() + 1):
            folder = self._bank.get_folder(no)
            if folder is not None:
                puzzle_total += len(folder.puzzles)
        return {
            "folders": self._bank.folder_count(),
            "puzzles": puzzle_total,
            "groups": len(groups),
            "in_game": len(in_game),
            "provider": self.config.decision.provider,
            "model": self._judge_model_label(),
            "adapter_prefix": self._portal.prefix,
            "defaults_version": self._prompts.defaults_version,
        }

    @API("ts_bank_get", version="1")
    async def ts_bank_get(self) -> dict[str, Any]:
        self._require_runtime()
        return {**self._bank.export(), "revision": self._bank.revision}

    @API("ts_folder_save", version="1")
    async def ts_folder_save(
        self, no: int | None = None, title: str = "", background: str = "", world_rules: str = "",
        expected_revision: str | None = None,
    ) -> dict[str, Any]:
        self._require_runtime()
        if no:
            try:
                await self._bank.update_folder(
                    no, title=title, background=background, world_rules=world_rules,
                    expected_revision=expected_revision,
                )
            except ValueError as exc:
                return {"saved": False, "reason": str(exc)}
            return {"saved": True, "no": no}
        count = await self._bank.add_folder(title, background=background, world_rules=world_rules)
        return {"saved": True, "no": count}

    @API("ts_folder_delete", version="1")
    async def ts_folder_delete(self, no: int) -> dict[str, Any]:
        self._require_runtime()
        await self._bank.delete_folder(no)
        return {"deleted": True, "no": no}

    @API("ts_puzzle_save", version="1")
    async def ts_puzzle_save(
        self, folder_no: int, data_json: str, puzzle_no: int | None = None,
        expected_puzzle_id: str | None = None, expected_revision: str | None = None,
    ) -> dict[str, Any]:
        # G7-3：Host 的 validate_args 对 type=object 的参数要求"所有键都在 properties 里声明"，
        # 未声明 properties 的空对象 schema 会把任何非空 dict 判为 422。因此这里收 JSON 字符串，
        # 服务端自行解析后仍走 store 的原有校验。
        self._require_runtime()
        data = self._loads_obj(data_json, "data_json")
        # Round 13：校验失败要说人话。抛 ValueError 会被宿主统一翻译成
        # 「插件 API 执行失败」，用户根本看不到「答案必须等于某个选项」这种关键提示，
        # ⇒ 改成结构化拒绝（HTTP 200 + saved:false + reason），页面直接显示原因。
        try:
            if puzzle_no:
                await self._bank.update_puzzle(
                    folder_no, puzzle_no, dict(data), expected_puzzle_id=expected_puzzle_id,
                    expected_revision=expected_revision,
                )
                return {"saved": True, "no": f"{folder_no}-{puzzle_no}", "revision": self._bank.revision}
            if expected_puzzle_id is not None:
                return {"saved": False, "reason": "编辑题目时必须提供原题号"}
            count = await self._bank.add_puzzle(folder_no, dict(data), expected_revision=expected_revision)
        except (ValueError, KeyError) as exc:
            return {"saved": False, "reason": str(exc)}
        return {"saved": True, "no": f"{folder_no}-{count}", "revision": self._bank.revision}

    @API("ts_puzzle_delete", version="1")
    async def ts_puzzle_delete(self, folder_no: int, puzzle_no: int) -> dict[str, Any]:
        self._require_runtime()
        await self._bank.delete_puzzle(folder_no, puzzle_no)
        return {"deleted": True, "no": f"{folder_no}-{puzzle_no}"}

    @staticmethod
    def _loads_list(raw: str, field: str) -> list[Any]:
        """Round 4 B1：批量删除的 items 入参以 JSON 数组字符串传输（同 _loads_obj 理由）。"""
        try:
            value = json.loads(raw or "[]")
        except (json.JSONDecodeError, TypeError) as exc:
            raise ValueError(f"{field} 不是合法 JSON: {exc}") from exc
        if not isinstance(value, list):
            raise TypeError(f"{field} 必须是 JSON 数组")
        return value

    @API("ts_batch_delete", version="1")
    async def ts_batch_delete(
        self, kind: str, items_json: str, expected_revision: str | None = None,
    ) -> dict[str, Any]:
        """批量删除题册/题目（Round 4 B1）：一次宿主确认框删 N 个。

        kind="folders" → items_json='[1,2]'；kind="puzzles" → items_json='[[1,1],[1,2]]'。
        后端先全部校验存在、再按序号降序删、最后一次落盘（编号=列表顺序，删除后自动重排）。
        """
        self._require_runtime()
        items = self._loads_list(items_json, "items_json")
        deleted = await self._bank.batch_delete(kind, items, expected_revision=expected_revision)
        return {"deleted": deleted}

    @API("ts_puzzle_generate", version="1")
    async def ts_puzzle_generate(self, raw_text: str, folder_no: int = 0, answer_is_raw: bool = False) -> dict[str, Any]:
        """生成类端点：立即返回 task_id（G5 门禁 4），前端轮询 ts_task_get。

        Round 6：folder_no 非空时把该题册预设（背景+世界规则，读取时一次性兼容拼接）
        以「（本册预设：…）」前缀喂给 AI，生成的题目更贴合设定。
        Round 8 A1：answer_is_raw=True 时「原文即答案」——走 literal 模板只写题面，
        answer_text 由 Python 直接赋值为 raw_text（不经模型）。
        """
        self._require_runtime()
        preset = ""
        if folder_no:
            folder = self._bank.get_folder(folder_no)
            if folder is None:
                raise ValueError(f"文件夹不存在: {folder_no}")
            preset = folder.background
            if folder.world_rules.strip():
                preset = f"{preset}\n\n{folder.world_rules}" if preset.strip() else folder.world_rules
        registered = self._register_task(
            "puzzle",
            self._puzzle_gen_task(raw_text, preset, bool(answer_is_raw)),
        )
        return registered

    async def _puzzle_gen_task(self, raw_text: str, preset: str, answer_is_raw: bool) -> _TaskOutcome:
        draft, meta = await self._pipeline.generate_puzzle(raw_text, preset=preset, answer_is_raw=answer_is_raw)
        return _TaskOutcome(draft, meta)

    @API("ts_field_generate", version="1")
    async def ts_field_generate(self, folder_no: int, puzzle_no: int, field: str) -> dict[str, Any]:
        """Round 19：字段再生携带全上下文（surface + key_clues），再生成的提示/指引/
        线索挂靠现有题面，而不是只对着汤底凭空生成。"""
        self._require_runtime()
        puzzle = self._bank.get_puzzle(folder_no, puzzle_no)
        if puzzle is None:
            raise ValueError(f"题目不存在: {folder_no}-{puzzle_no}")
        registered = self._register_task("field", self._field_gen_task(field, puzzle))
        return registered

    async def _field_gen_task(self, field: str, puzzle: Puzzle) -> _TaskOutcome:
        payload, meta = await self._pipeline.generate_field(
            field,
            puzzle.answer_text,
            surface=puzzle.surface,
            key_clues=list(puzzle.key_clues),
        )
        return _TaskOutcome(payload, meta)

    @API("ts_persona_gen", version="1")
    async def ts_persona_gen(self, persona_name: str, persona_desc: str, base_group: str = "") -> dict[str, Any]:
        """Round 8 A3：base_group 指定结构基础（包内 defaults 的该组原文）；
        空 = 当前启用组。生成结果逐键校验 emoji/占位符，偏离键回退基础文案。"""
        self._require_runtime()
        registered = self._register_task("persona", self._persona_gen_task(persona_name, persona_desc, base_group))
        return registered

    async def _persona_gen_task(self, persona_name: str, persona_desc: str, base_group: str) -> _TaskOutcome:
        assert self._texts is not None and self._pipeline is not None
        group = base_group.strip() or self.config.persona.active_persona
        base = self._texts.builtin_group(group)
        drafts, meta = await self._pipeline.generate_persona_texts(
            persona_name, persona_desc, self._texts, base_texts=base
        )
        return _TaskOutcome(drafts, meta)

    @API("ts_task_get", version="1")
    async def ts_task_get(self, task_id: str) -> dict[str, Any]:
        slot = self._tasks_registry.get(task_id)
        if slot is None:
            return {"task_id": task_id, "status": "unknown", "error_kind": ""}
        return {k: v for k, v in slot.items() if not k.startswith("_")}

    @API("ts_prompts_get", version="1")
    async def ts_prompts_get(self, preset: str = "") -> dict[str, Any]:
        """Round 9：返回【当前查看的预设】的键集（preset 为空 ⇒ 激活预设）。

        查看与启用解耦：下拉切到别的预设时能看到并编辑它的内容，
        保存时 payload.active 指向该预设（服务端只覆盖它）。
        """
        self._require_runtime()
        presets = self._prompts.presets()
        active = self._prompts.active_preset()
        viewing = preset if preset in presets else active
        entries = self._prompts.entries_of(viewing)
        # Round 23：变量清单以模板实际占位符为准（声明缺失时从正文抽取），
        # 避免用户改了正文加了 `{key}` 却看不到对应标签。
        from .core.catalog import _variables_of

        prompts_out: dict[str, Any] = {}
        for key in sorted(entries):
            entry = entries.get(key) if isinstance(entries.get(key), dict) else {}
            template = str(entry.get("template") or "")
            declared = entry.get("variables")
            variables = (list(declared) if isinstance(declared, list) and declared
                         else _variables_of(template))
            prompts_out[key] = {
                "template": template,
                "variables": variables,
                "description": str(entry.get("description") or ""),
            }
        return {
            "defaults_version": self._prompts.defaults_version,
            "prompts": prompts_out,  # 当前查看预设的键集（Round 8 B1 预设结构）
            "true_random_enabled": bool(self._live and self._live.enabled),
            "active": active,
            "viewing": viewing,  # Round 9：当前查看的是哪个预设
            "presets": presets,  # 名字 → 键数（不塞全文，防撞 512KiB）
            "display": prompts_display(),  # 展示元数据（中文名/说明/变量中文名）；保存时会被丢弃
        }

    async def _host_personality(self) -> dict[str, Any]:
        """读取 MaiBot 宿主人设（Round 4 B4）。能力不可用时优雅降级，绝不抛错。"""
        try:
            listing = await self.ctx.personality.list()
            profiles_raw = listing.get("profiles") or []
            profiles = [
                {"name": str(p.get("name") or ""), "summary": str(p.get("personality") or "")[:120]}
                for p in profiles_raw
                if isinstance(p, dict) and p.get("name")
            ]
            current_raw = await self.ctx.personality.get_current()
            current = {
                "name": str(current_raw.get("name") or ""),
                "personality": str(current_raw.get("personality") or ""),
                "behavior_style": str(current_raw.get("behavior_style") or ""),
                "reply_style": str(current_raw.get("reply_style") or ""),
            } if isinstance(current_raw, dict) else {}
            return {"available": True, "profiles": profiles, "current": current}
        except Exception as exc:  # noqa: BLE001 —— 能力缺失/被拒必须降级而非致命（页面初始化不能断）
            return {"available": False, "profiles": [], "current": {}, "reason": classify_error(exc)}

    @API("ts_persona_get", version="1")
    async def ts_persona_get(self) -> dict[str, Any]:
        self._require_runtime()
        active = self._texts.active_group
        group_texts = self._texts.group_texts(active) if hasattr(self._texts, "group_texts") else {}
        return {
            "defaults_version": self._texts.defaults_version,
            "data": self._texts.export_data(),
            "live_defaults": self._texts.live_defaults(),
            "display": persona_display(),  # 展示元数据（中文名/说明）；保存时会被丢弃
            # Round 23：每个键的占位符按**当前组实际文案**下发，
            # 并附中文名映射，页面据此高亮「已使用」标签并支持点击复制。
            "variables": persona_variables(group_texts) if isinstance(group_texts, dict) else {},
            "variable_labels": persona_variable_labels(),
            "active": active,
            "presets": self._texts.groups(),  # 名字 → 键数（Round 8 B1）
            "host": await self._host_personality(),  # MaiBot 人设（B4），不可用时 available=false
        }

    @API("ts_prompts_save", version="1")
    async def ts_prompts_save(self, kind: str, content: str) -> dict[str, Any]:
        """管理员确认保存：kind ∈ {prompts, persona}；content 必须是合法 JSON。

        Round 4 B2：display（展示元数据）只作下发，保存前强制丢弃，
        绝不写进 prompts.json / persona_texts.json 的生效路径（有回归测试锁死）。
        """
        self._require_runtime()
        if kind not in ("prompts", "persona"):
            raise ValueError(f"未知的保存对象: {kind}")
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise TypeError("content 必须是 JSON 对象")
        parsed.pop("display", None)  # 展示元数据不落盘（单一来源在 core/catalog.py）
        parsed.pop("_legacy", None)  # 迁移锚块只存在于包内 defaults（Round 8 B3）
        if kind == "prompts":
            # Round 8 B1：页面只持有激活预设的键集，整包覆盖会丢其它预设 → 只覆盖激活预设
            entries = parsed.get("prompts") if isinstance(parsed.get("prompts"), dict) else None
            if entries is None:
                raise ValueError("prompts 内容缺少 prompts record")
            self._prompts.save_active_entries(entries, active_name=str(parsed.get("active") or ""))
        else:
            if not isinstance(parsed.get("personas"), dict):
                raise ValueError("persona 内容缺少 personas record")
            self._texts.save_data(parsed)
        return {"saved": True, "kind": kind}

    @API("ts_prompts_reset", version="1")
    async def ts_prompts_reset(self, kind: str, group: str = "", key: str = "", preset: str = "") -> dict[str, Any]:
        """恢复默认（Round 4 B2 作用域修复；Round 10 扩展到预设/组级）。

        prompts：带 key ⇒ 还原该 preset（空 = 激活预设）中的那个键；
                 无 key 有 preset ⇒ 整组还原该预设为出厂键集（其余预设不动）；
                 两者都空 ⇒ 整文件逐字节还原（前端已不再使用）。
        persona：带 key ⇒ 还原该组的那个键；无 key 有 group ⇒ 整组还原为出厂
                 值（仅内置组 default/base 支持整组还原，自定义组明确拒绝）；
                 两者都空 ⇒ 整文件还原。

        Round 10：预期内的拒绝（自定义组整组还原/无出厂键/预设不存在等）
        不再抛异常（宿主会包成用户看不懂的 502 通用错误），改返回
        ``{"reset": False, "reason": "<中文原因>"}``——前端弹 reason 并中止。
        非预期异常（存储损坏等）仍照常抛出。
        """
        self._require_runtime()
        if kind not in ("prompts", "persona"):
            raise ValueError(f"未知的重置对象: {kind}")
        if kind == "prompts":
            if key:
                restored = self._prompts.restore_key(key, preset)
                if not restored:
                    return {"reset": False,
                            "reason": f"内置默认里没有「{key}」的出厂文案，无法还原（自定义键不支持还原）。"}
                scope = f"prompts.{preset or '激活预设'}.{key}"
                return {"reset": True, "kind": kind, "scope": scope,
                        "defaults_version": self._prompts.defaults_version}
            if preset:
                try:
                    self._prompts.reset_preset(preset)
                except ValueError as exc:
                    return {"reset": False, "reason": str(exc)}
                return {"reset": True, "kind": kind, "scope": f"prompts.preset:{preset}",
                        "defaults_version": self._prompts.defaults_version}
            self._prompts.reset()
            return {"reset": True, "kind": kind, "scope": "all",
                    "defaults_version": self._prompts.defaults_version}
        # persona
        if key:
            target_group = group or "default"
            restored = self._texts.restore_key(target_group, key)
            if not restored:
                return {"reset": False,
                        "reason": f"「{target_group}」里没有「{key}」的出厂文案可还原（自定义组/自定义键不支持）。"}
            scope = f"persona.{target_group}.{key}"
            return {"reset": True, "kind": kind, "scope": scope,
                    "defaults_version": self._prompts.defaults_version}
        if group:
            try:
                self._texts.reset_group(group)
            except ValueError as exc:
                return {"reset": False, "reason": str(exc)}
            return {"reset": True, "kind": kind, "scope": f"persona.group:{group}",
                    "defaults_version": self._prompts.defaults_version}
        self._texts.reset()
        return {"reset": True, "kind": kind, "scope": "all",
                "defaults_version": self._prompts.defaults_version}

    @API("ts_preset_op", version="1")
    async def ts_preset_op(self, kind: str, op: str, name: str = "", new_name: str = "") -> dict[str, Any]:
        """预设/人设组统一操作（Round 8 B1，合并 action 避免 actions 超 20 上限）。

        kind ∈ {prompts, persona}；op ∈ {list, create, rename, delete, activate}。
        - create：以当前激活组内容为模板（另存为），随后逐键改；
        - persona.activate：写 config.toml [persona].active_persona（长期生效，
          宿主 file_watcher 热更新 → on_config_update 重建 runtime）；
        - prompts.activate：写 prompts.json 的 active 字段（数据文件内切换）。
        Round 10 保护规则：唯一硬保护 = 启用中的那套不可删；重命名一律允许——
        重命名启用项必须同步指针（prompts 改 active 字段；persona 经
        _write_config_toml 改 [persona].active_persona，否则热更新后渲染回退）。
        Round 10：预期内的拒绝（启用中删除/重名/名字非法/至少留一套/目标不存在）
        不再抛异常（宿主会包成用户看不懂的 502 通用错误），改返回
        ``{"done": False, "reason": "<中文原因>"}``——前端弹 reason 并中止。
        非预期异常（存储损坏等）仍照常抛出。
        """
        self._require_runtime()
        if kind not in ("prompts", "persona"):
            raise ValueError(f"未知的库: {kind}")
        if op not in ("list", "create", "rename", "delete", "activate"):
            raise ValueError(f"未知操作: {op}")
        if op == "list":
            return {"kind": kind, **self._preset_view(kind)}
        if not name:
            return {"done": False, "reason": "请先填写预设名称。"}
        try:
            if op == "create":
                if kind == "prompts":
                    self._prompts.create_preset(name)
                else:
                    self._texts.create_group(name)
            elif op == "rename":
                if not new_name:
                    return {"done": False, "reason": "请先填写新名称。"}
                if kind == "prompts":
                    self._prompts.rename_preset(name, new_name)
                else:
                    self._texts.rename_group(name, new_name)
                    # 重命名启用组：config.toml 指针必须跟随，否则热更新后
                    # active_persona 指向不存在的组 → 渲染回退 base/default。
                    # 以 config.toml 文件当前值为准——内存 config 要等热更新才刷新，
                    # 在此期间 activate/rename 连续操作时它可能是旧的。
                    path = self._config_toml_path()
                    if path.exists():
                        import tomlkit

                        doc = tomlkit.parse(path.read_text(encoding="utf-8"))
                        if str(doc.get("persona", {}).get("active_persona") or "") == name:
                            self._write_config_toml({"persona": {"active_persona": new_name}})
                            self._texts.set_persona(new_name, self.config.persona.bot_name)
            elif op == "delete":
                if kind == "prompts":
                    self._prompts.delete_preset(name)
                else:
                    self._texts.delete_group(name)
            elif op == "activate":
                if kind == "prompts":
                    self._prompts.set_active(name)
                else:
                    self._write_config_toml({"persona": {"active_persona": name}})
                    self._texts.set_persona(name, self.config.persona.bot_name)
        except ValueError as exc:
            # 库层守卫的拒绝消息已是面向用户的中文（含「名字」），原样作为 reason
            return {"done": False, "reason": str(exc)}
        return {"done": True, "kind": kind, "op": op, "name": name, **self._preset_view(kind)}

    def _preset_view(self, kind: str) -> dict[str, Any]:
        if kind == "prompts":
            return {"presets": self._prompts.presets(), "active": self._prompts.active_preset()}
        return {"presets": self._texts.groups(), "active": self._texts.active_group}

    # ── Round 8 B4：config.toml 持久化写入 ────────────────────

    _CONFIG_ALLOWED_KEYS: ClassVar[dict[str, tuple[str, ...]]] = {
        "decision": (
            "provider", "base_url", "api_key", "model", "timeout_ms",
            "proxy_url", "confirm_threshold", "min_confidence", "escalate_to_llm",
            "fallback_state_truth", "self_review",
            # Round 26：LLM 判定独立模型
            "judge_llm_override", "judge_llm_task_name", "judge_llm_model_name",
            # Round 32：第五问（对象存在性），仅 jev 通道生效
            "object_check",
        ),
        "llm": ("task_name", "model_name", "temperature", "max_tokens", "rpc_timeout_ms"),
        "persona": ("active_persona", "bot_name"),
    }

    @staticmethod
    def _api_issues(decision: DecisionSection, llm: LLMSection) -> list[str]:
        issues = []
        if not llm.task_name.strip() and not llm.model_name.strip():
            issues.append("请填写 MaiBot 任务名或指定模型")
        if llm.max_tokens <= 0:
            issues.append("最大 token 必须大于 0")
        if decision.provider == "jev":
            try:
                validate_public_url(decision.base_url)
            except ValueError as exc:
                issues.append(str(exc))
            if not decision.api_key.strip():
                issues.append("请填写 Jev 接口密钥")
            if not decision.model.strip():
                issues.append("请填写 Jev 模型名")
            if decision.timeout_ms <= 0:
                issues.append("判定超时必须大于 0")
        return issues

    @classmethod
    async def _validate_api_update(cls, current: dict[str, Any], updates: dict[str, dict[str, Any]]) -> None:
        old = current.get("decision", {})
        change = updates["decision"]
        if not str(change.get("api_key") or "").strip():
            change.pop("api_key", None)
            if old.get("api_key") and "base_url" in change and (
                str(change["base_url"]).rstrip("/") != str(old.get("base_url", "")).rstrip("/")
            ):
                raise ValueError("更换 Jev 接口地址时，请重新填写密钥。")
        try:
            decision = DecisionSection.model_validate({**old, **change})
            llm = LLMSection.model_validate({**current.get("llm", {}), **updates["llm"]})
        except ValueError:
            raise ValueError("模型设置的类型或取值无效，请检查后再保存。") from None
        issues = cls._api_issues(decision, llm)
        if issues:
            raise ValueError("；".join(issues))
        if decision.provider == "jev":
            try:
                client = cls._create_jev_client(decision)
            except (ValueError, ImportError, TypeError, RuntimeError):
                raise ValueError("无法创建 Jev 客户端，请检查接口、代理地址和代理依赖。") from None
            await client.aclose()

    @staticmethod
    def _create_jev_client(decision: DecisionSection) -> SystemOneClient:
        return SystemOneClient(
            base_url=decision.base_url, api_key=decision.api_key, model=decision.model,
            timeout_ms=decision.timeout_ms, proxy_url=decision.proxy_url,
        )

    def _config_toml_path(self) -> Path:
        return Path(__file__).resolve().parent / "config.toml"

    def _write_config_toml(self, updates: dict[str, dict[str, Any]]) -> None:
        """tomlkit 只改白名单键，保留全部中文注释；原子写 + 回读校验。

        api_key 传空串 = 保留现值（与 ts_api_save 同语义）。落盘后宿主 file_watcher
        触发配置热更新（integration.py:2107 → apply_plugin_config），
        on_config_update 重建判定服务与生成参数（B0：必须在回调里重建 runtime）。
        """
        import tomlkit

        path = self._config_toml_path()
        if not path.exists():
            raise FileNotFoundError("config.toml 不存在（宿主首启应已生成）")
        doc = tomlkit.parse(path.read_text(encoding="utf-8"))
        applied: dict[tuple[str, str], Any] = {}
        for section, keys in self._CONFIG_ALLOWED_KEYS.items():
            table = doc.get(section)
            if table is None:
                raise ValueError(f"config.toml 缺少 [{section}] 节")
            for key, value in (updates.get(section) or {}).items():
                if key not in keys:
                    continue  # 白名单外一律不动
                if key == "api_key" and not str(value or "").strip():
                    continue  # 空串 = 保留现值
                table[key] = value
                applied[(section, key)] = value
        atomic_write_text(path, tomlkit.dumps(doc))
        reloaded = tomlkit.parse(path.read_text(encoding="utf-8"))
        for (section, key), value in applied.items():
            if reloaded.get(section, {}).get(key) != value:
                raise OSError(f"config.toml 回读校验失败: [{section}].{key}")

    @API("ts_api_get", version="1")
    async def ts_api_get(self) -> dict[str, Any]:
        """API 设置读取：api_key 只回打码值（G5 门禁 2）。"""
        decision = self.config.decision
        llm = self.config.llm
        judge_task, judge_model = self._judge_llm_params()
        return {
            "decision": {
                "provider": decision.provider,
                "base_url": decision.base_url,
                "api_key_masked": self._mask_key(decision.api_key),
                "has_key": bool(decision.api_key),
                "model": decision.model,
                "timeout_ms": decision.timeout_ms,
                "has_proxy": bool(decision.proxy_url),
                "confirm_threshold": decision.confirm_threshold,
                "min_confidence": decision.min_confidence,
                "escalate_to_llm": decision.escalate_to_llm,
                "fallback_state_truth": decision.fallback_state_truth,
                "self_review": decision.self_review,
                # Round 26：LLM 判定独立模型
                "judge_llm_override": decision.judge_llm_override,
                "judge_llm_task_name": decision.judge_llm_task_name,
                "judge_llm_model_name": decision.judge_llm_model_name,
                "judge_llm_effective": {
                    "task_name": judge_task,
                    "model_name": judge_model,
                },
            },
            "llm": {
                "task_name": llm.task_name,
                "model_name": llm.model_name,
                "temperature": llm.temperature,
                "max_tokens": llm.max_tokens,
            },
        }

    @API("ts_api_save", version="1")
    async def ts_api_save(self, decision_json: str, llm_json: str) -> dict[str, Any]:
        """运行时生效保存：api_key 传空串 = 保留现值；重启后以 config.toml 为准。"""
        decision = self._loads_obj(decision_json, "decision_json")
        llm = self._loads_obj(llm_json, "llm_json")
        current = self.get_plugin_config_data()
        updates = {
            section: {k: v for k, v in values.items() if v is not None and k in self._CONFIG_ALLOWED_KEYS[section]}
            for section, values in (("decision", decision), ("llm", llm))
        }
        try:
            await self._validate_api_update(current, updates)
        except ValueError as exc:
            return {"saved": False, "reason": str(exc)}
        self.set_plugin_config({
            **current,
            "decision": {**current["decision"], **updates["decision"]},
            "llm": {**current["llm"], **updates["llm"]},
        })
        await self._refresh_judge_service()
        self._pipeline.bind_llm_config(
            task_name=self.config.llm.task_name,
            model_name=self.config.llm.model_name,
            temperature=self._parse_temperature(self.config.llm.temperature),
            max_tokens=self.config.llm.max_tokens,
            rpc_timeout_ms=self.config.llm.rpc_timeout_ms,
        )
        return {
            "saved": True,
            "api_key_masked": self._mask_key(self.config.decision.api_key),
        }

    @API("ts_api_save_persistent", version="1")
    async def ts_api_save_persistent(self, payload_json: str) -> dict[str, Any]:
        """Round 8 B4：API 设置写入 config.toml（长期生效）。

        payload = {"decision": {...}, "llm": {...}}（JSON 字符串传输，同 _loads_obj 口径）；
        只改白名单键、api_key 空串=保留现值、保留全部注释。落盘后宿主 file_watcher
        数秒内触发配置热更新（B0），on_config_update 重建判定与生成参数。
        """
        self._require_runtime()
        payload = self._loads_obj(payload_json, "payload_json")
        import tomllib

        updates = {
            section: {k: v for k, v in (payload.get(section) or {}).items()
                      if v is not None and k in self._CONFIG_ALLOWED_KEYS[section]}
            for section in ("decision", "llm")
        }
        path = self._config_toml_path()
        original = path.read_bytes()
        try:
            await self._validate_api_update(tomllib.loads(original.decode("utf-8")), updates)
        except ValueError as exc:
            return {"saved": False, "reason": str(exc)}
        if path.read_bytes() != original:
            return {"saved": False, "reason": "配置已变更，请刷新后重试。"}
        self._write_config_toml(updates)
        return {"saved": True, "note": "已写入 config.toml，插件将自动热更新（数秒内生效）"}

    @API("ts_api_check", version="1")
    async def ts_api_check(self) -> dict[str, Any]:
        """只核对已生效的本地配置和宿主任务名，不请求模型。"""
        decision = self.config.decision
        issues = self._api_issues(decision, self.config.llm)
        if not issues and decision.provider == "jev" and self._jev_client is None:
            issues.append("Jev 客户端未就绪，请检查接口、密钥和代理设置。")
        try:
            tasks = await self.ctx.llm.get_available_models()
        except Exception as exc:  # noqa: BLE001 — 宿主 RPC 异常不影响本地自检
            self.ctx.logger.warning("读取宿主模型任务失败：%s", type(exc).__name__)
            tasks = []
        notice = ""
        if tasks:
            required = {self.config.llm.task_name.strip() or "utils": "文本生成"}
            if decision.provider == "maibot_llm" or (decision.escalate_to_llm and decision.min_confidence > 0):
                judge_task = self._judge_llm_params()[0].strip() or "utils"
                required[judge_task] = "文本生成和判定" if judge_task in required else "判定"
            for name, usage in required.items():
                # Core 1.5 将旧的 emoji 任务转到 planner，即使指定模型也会先解析任务。
                if ("planner" if name == "emoji" else name) not in tasks:
                    issues.append(f"{usage}任务「{name}」不存在，请改用下方的可用任务名。")
        else:
            notice = "未能读取宿主任务列表，仅检查了本地配置。请确认宿主已配置文本模型。"
        report = await self._reports.check() if self._reports else ""
        return {"ok": not issues, "issues": issues, "tasks": tasks, "notice": notice, "report": report}

    @API("ts_groups", version="1")
    async def ts_groups(self) -> dict[str, Any]:
        self._require_runtime()
        groups = []
        for gid in self._sessions.group_ids():
            state = await self._sessions.get_or_create(gid)
            item = state.model_dump(mode="json")
            item["recent_qa"] = [entry.get("reaction", "") for entry in state.recent_qa]  # 剥玩家文本
            groups.append(item)
        return {"groups": groups}

    @API("ts_group_reset", version="1")
    async def ts_group_reset(self, group_id: str) -> dict[str, Any]:
        self._require_runtime()
        if self._live:
            self._live.cancel(group_id)
        state = await self._sessions.reset(group_id)
        return {"reset": True, "group_id": group_id, "in_game": state.in_game}

    @API("ts_logs_get", version="1")
    async def ts_logs_get(self, group_id: str, limit: int = 100, kind: str = "all") -> dict[str, Any]:
        """日志读取（批 D #12 起：一份合并日志，按 `kind` 过滤）。

        kind ∈ {all, judge, chat}：
          all   全部记录（默认）——判定与玩家消息按写入顺序交错呈现，便于
                对照「玩家问了什么 → 判定给了什么」
          judge 只显示判定记录（零玩家原文、零模型原文）
          chat  只显示玩家消息（ask / cmd，含原话）

        过滤在服务端做：合并后同一文件里既有原话也有判定，必须能只取一类。
        读取仍只做 group_id 数字串校验 + 尾部截取，不存在"查看模型原文"的入口。
        """
        if not group_id.isdigit():
            raise ValueError("group_id 必须为数字串")
        if kind not in ("all", "judge", "chat"):
            raise ValueError("kind 只能是 all / judge / chat")
        log_path = self.ctx.paths.data_dir / LOG_DIR / f"{group_id}.jsonl"
        return await asyncio.to_thread(read_log_tail, log_path, kind, limit)

    @API("ts_import", version="1")
    async def ts_import(self, content: str) -> dict[str, Any]:
        """题库导入（粘贴文本，G5 门禁 1：不走文件上传）。全部预检通过才提交。"""
        self._require_runtime()
        parsed = json.loads(content)
        if not isinstance(parsed, dict):
            raise TypeError("导入内容必须是 JSON 对象")
        folders = parsed.get("folders")
        if not isinstance(folders, list):
            raise TypeError("导入内容必须是 {\"folders\": […]} 结构")
        total = await self._bank.import_folders(folders)
        return {"imported_folders": len(folders), "imported_puzzles": total}

    @API("ts_export", version="1")
    async def ts_export(self) -> dict[str, Any]:
        """题库导出（前端 Blob 下载；G5 门禁 1：无文件上传/下载通道）。"""
        self._require_runtime()
        return {"bank": self._bank.export()}

    # ── 后台任务与聊天流解析 ──────────────────────────────────

    async def _refresh_judge_service(self) -> None:
        previous = self._jev_client
        self._judge_service = self._build_judge_service()
        if previous is not None:
            await previous.aclose()

    def _build_judge_service(self) -> JudgeService:
        """构造主判定服务和可选的低置信升级通道。"""
        decision = self.config.decision
        provider_name = decision.provider
        provider: DecisionProviderBase
        escalation: DecisionProviderBase | None = None
        self._jev_client = None
        if provider_name == "jev":
            try:
                if not self._api_issues(decision, self.config.llm):
                    self._jev_client = self._create_jev_client(decision)
            except (ValueError, ImportError, TypeError, RuntimeError):
                self._jev_client = None
            if self._jev_client is None:
                self.ctx.logger.warning("Jev 暂不可用，请在海龟汤管理 → API 设置中检查配置。")
            provider = JevProvider(self._jev_client)
            if decision.escalate_to_llm:
                # 汤底可见性遵循管理员的 `fallback_state_truth` 设置。
                #
                # 默认 include（判定更准）：Jev 主通道本就恒带汤底，升级紧随其后。
                # 但若管理员显式选 exclude（高安全部署：不把汤底交给宿主 LLM），
                # 升级通道**必须同样 exclude**——否则等于用「低置信升级」这条路
                # 绕过管理员的数据暴露开关（评审 P2-07）。
                # exclude 下 LLM 看不到真相，复核退化为语义合理性判断；
                # 此时把「升级后仍不确定」交给 ❔ 兜底，宁可少答也不错答。
                escalation = self._build_llm_provider(
                    prompt_key="judge_escalation",
                    state_truth_mode=decision.fallback_state_truth,
                )
        else:
            # Round 28：provider=maibot_llm 是主通道而非"降级模拟"——这一次调用
            # 就是最终结论。用 judge_direct（把判定规则/四问关系/易错情形一次讲全）
            # 且 max_attempts=1、allows_retry=False，保证每次提问只调一次模型。
            self._warn_if_max_tokens_low()
            provider = MaibotLLMProvider.for_direct_judgment(
                self.ctx,
                task_name=self._judge_llm_params()[0],
                model_name=self._judge_llm_params()[1],
                temperature=self._parse_temperature(self.config.llm.temperature),
                max_tokens=self.config.llm.max_tokens,
                rpc_timeout_ms=self.config.llm.rpc_timeout_ms,
                state_truth_mode=decision.fallback_state_truth,
                # 批 C #11：指令头只有 prompts.json 一个来源（硬编码副本已删除）。
                # 取不到时 provider 落到带辨识标记的极简兜底，这里负责告警——
                # 旧实现是静默换成另一份"看起来完整"的短稿，准确率下降无从察觉。
                instruction_header=self._render_prompt_or_warn("judge_direct"),
            )
        service = JudgeService(
            provider,
            praise_threshold=self.config.game.praise_threshold,
            confirm_threshold=decision.confirm_threshold,
            provider_name=provider_name,
            min_confidence=decision.min_confidence,
            escalation_provider=escalation,
        )
        # Round 27：第三方视角自复核。
        # Round 28 修正：**仅对 jev 主通道启用**——自复核的价值在于"换一个视角"，
        # 而 maibot_llm 主通道已是 LLM，再让同一个模型复核自己只会重复既有错误，
        # 却实打实多一次调用。用户要求 maibot_llm 只调用一次，故此处排除。
        # Round 32：第五问「核心对象是否在汤底出现」——**仅 jev 通道**。
        # jev 实测（138 题 3 轮）：四问 59.4% → 五问 62.3%，fist 判对 50%→71%。
        service.bind_object_check(decision.object_check and provider_name == "jev")
        # Round 27：第三方视角自复核——同样**仅 jev 通道**：
        # 纯 LLM 模式下 jev 的一整套能力（自复核/低置信升级/第五问）都不适用。
        service.bind_self_review(decision.self_review and provider_name == "jev")
        return service

    def _judge_llm_params(self) -> tuple[str, str]:
        """LLM 判定用的 (task_name, model_name)。

        Round 26：用户要求「增加 LLM 判定独立任务开关，开启将与默认的文本生成任务
        选定的模型独立，用户可单独选择任务名或指定模型」。

        - 开关关闭（默认）⇒ 完全沿用 [llm]（Round 22 行为不变）；
        - 开关开启且两项都留空 ⇒ 仍回落 [llm]（空配置等于没配，避免静默改用宿主默认）；
        - 只填一项 ⇒ 该项生效、另一项回落 [llm]，这样「只想换模型」的人不必重复填任务名。
        """
        decision = self.config.decision
        llm = self.config.llm
        if not decision.judge_llm_override:
            return llm.task_name, llm.model_name
        task_name = str(decision.judge_llm_task_name or "").strip() or llm.task_name
        model_name = str(decision.judge_llm_model_name or "").strip() or llm.model_name
        return task_name, model_name

    def _warn_if_max_tokens_low(self) -> None:
        """Round 29 / C 项：max_tokens 偏低时**只告警，不擅改配置**。

        部分推理型模型会先输出
        reasoning_content，再输出 content。观测到 reasoning 单次消耗 900–1700 token，
        而判定本身的正文字节数只有 ~80 token。max_tokens < 2000 时，
        额度会被思考吃光，content 返回 None，判定必然解析失败。

        策略选择：不自动放大。理由——max_tokens 是管理员的成本闸门，
        插件擅自调高会违背其意图；这里只在启动/热更新时告警，把决定权留给人。
        """
        limit = int(self.config.llm.max_tokens or 0)
        if 0 < limit < REASONING_MIN_TOKENS_WARN:
            self.ctx.logger.warning(
                "判定用 LLM 的 max_tokens=%s 偏低：推理型模型可能把额度全部用于思考、"
                "导致正文为空（实测需 ≥ %s）。当前不自动调整，如出现判定全为 ❔ 请调高 "
                "[llm].max_tokens 或换非推理模型。",
                limit, REASONING_MIN_TOKENS_WARN,
            )

    def _build_llm_provider(self, *, prompt_key: str = "judge_degraded",
                            state_truth_mode: str | None = None) -> MaibotLLMProvider:
        """宿主 LLM 判定 Provider（降级主通道 / Jev 低置信升级共用）。

        Round 26：任务名/模型名改由 `_judge_llm_params()` 决定——用户可把「判定」
        与「文本生成」拆成两个模型（例如判定用更强更贵的模型、生成继续用便宜的）。
        其余参数（temperature / max_tokens / rpc_timeout_ms）仍沿用 [llm]：
        它们描述的是"怎么调这个模型"，不是"用哪个模型"，拆开会让配置面迅速膨胀。
        """
        task_name, model_name = self._judge_llm_params()
        return MaibotLLMProvider(
            self.ctx,
            task_name=task_name,
            model_name=model_name,
            temperature=self._parse_temperature(self.config.llm.temperature),
            max_tokens=self.config.llm.max_tokens,
            rpc_timeout_ms=self.config.llm.rpc_timeout_ms,
            state_truth_mode=state_truth_mode or self.config.decision.fallback_state_truth,
            instruction_header=self._render_prompt_or_warn(prompt_key),
        )

    def _render_prompt_or_warn(self, key: str) -> str:
        """渲染判定指令头；取不到时告警并返回空串（由 provider 落到极简兜底）。

        批 C #11：硬编码指令头已删除，`prompts.json` 是唯一来源。但"取不到"
        必须**可观测**——静默回落到另一份完整提示词正是这条债的成因。

        Round 32 修复（H2）：**这里绝不能抛异常**。它在 `on_load` 期间被调用，
        而管理员完全可能在 WebUI 里给 `judge_direct` 加占位符（页面明确展示
        「可跨键借用占位符」），或写入未转义的 `{`。旧实现只处理"渲染为空"，
        渲染异常会直接冒到 `on_load`，导致整个插件加载失败——闸门/指令/判定
        全部不可用。现在统一降级为极简指令头 + 告警。
        """
        try:
            text = self._prompts.render(key) if self._prompts is not None else ""
        except Exception as exc:  # noqa: BLE001 —— 加载期绝不允许冒泡
            with suppress(Exception):
                self.ctx.logger.warning(
                    "判定指令头渲染失败：prompts.json 的 %s 模板非法（%s）。"
                    "本次使用极简兜底（判定质量会明显下降）。"
                    "请在 WebUI「提示词」页把该键恢复默认。",
                    key, exc,
                )
            return ""
        if not str(text).strip():
            self.ctx.logger.warning(
                "判定指令头缺失：prompts.json 的 %s 为空或不可读，"
                "本次将使用极简兜底（判定质量会明显下降）。"
                "请在 WebUI「提示词」页恢复该键默认，或检查 prompts.json 是否损坏。",
                key,
            )
        return str(text)

    def _judge_log(self, group_id: str) -> InteractionLog:
        """[已合并] 判定记录与玩家消息共用一份日志（批 D #12）。

        保留名字是为了让既有调用点不必改签名；判定记录必须经 `record_judge`
        走 judge 白名单（带 text 会被拒）。
        """
        return self._group_log(group_id)

    def _group_log(self, group_id: str) -> InteractionLog:
        """每群一个统一交互日志（批 D #12：ask / cmd / judge 三种 event 一个文件）。

        P0 防线从"文件隔离"改成"按 event 的字段白名单"：
        judge 记录不允许出现 text/nickname（见 core/audit.py 的 _FIELDS_BY_EVENT）。
        """
        if group_id not in self._logs:
            self._logs[group_id] = InteractionLog(
                self.ctx.paths.data_dir / LOG_DIR / f"{group_id}.jsonl",
                enabled_for_chat=bool(self.config.game.collect_chat_log),
            )
        return self._logs[group_id]

    def _chat_log(self, group_id: str) -> InteractionLog:
        """[已合并] 同 `_group_log`；保留旧名供既有调用点使用。"""
        return self._group_log(group_id)

    async def _sample_player_message(
        self, group_id: str, user_id: str, nickname: str, text: str,
        *, kind: str, in_game: bool, command: str = "",
    ) -> None:
        """Round 25 采样回调（由 TakeoverGate 在后台任务体内 await，不在 hook 热路径）。"""
        state = self._sessions.peek(group_id) if self._sessions else None
        if state and state.live:
            return
        await self._group_log(group_id).record_chat(
            group_id=group_id, user_id=user_id, nickname=nickname, text=text,
            kind=kind, command=command, in_game=in_game,
        )

    async def _sample_slash_message(self, group_id: str, user_id: str, text: str,
                                    state: GroupState | None) -> None:
        """@Command 兜底链路的采样（Round 25）：异常一律吞掉，绝不影响指令执行。"""
        try:
            in_game = bool(state.in_game) if state is not None else False
            await self._sample_player_message(
                group_id, user_id, "", text, kind="cmd", in_game=in_game,
                command=command_word(text),
            )
        except Exception as exc:  # noqa: BLE001 —— 采集是旁路
            with suppress(Exception):
                self.ctx.logger.warning("玩家消息采样失败（不影响指令）：%s", exc)

    # ── 批 A #1：空闲超时巡检 ──────────────────────────────────

    async def _idle_patrol_loop(self) -> None:
        """周期巡检：结束空闲超时的对局，并清理冷却表。

        PLAN §3.7 要求 15 分钟（可配）无 @bot 活动即结束本局，`idle_action`
        决定是播报汤底还是静默退出。该功能此前**从未实现**——配置项与 README
        都在，`last_activity` 也在维护，但没有任何代码读它。后果：full 接管
        模式下游戏群所有非 @ 消息被 abort，只要群里没人再发指令就永远不收场，
        整群 MaiBot 静默；而 `in_game` 是持久化的，重启后依然静音。

        设计要点：
        - 只读 `peek()` 快照判断，真正的迁移交给 `end_game`（内部加锁 + 落盘）；
        - 单群异常只记日志，绝不中断巡检本身（否则一个坏群会冻结全部超时逻辑）；
        - `idle_timeout_min <= 0` 表示永不超时（配置语义）；
        - 即使超时未到，也顺带检查"题目是否已被管理员删除"——这类群永远等不到
          `last_activity` 前进，必须由巡检兜底放行（批 A #3 的第二道防线）。
        """
        while True:
            try:
                await asyncio.sleep(self._patrol_delay())
                await self._patrol_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 —— 巡检边界：一轮失败不能停摆
                self._record_result("patrol", "error")
                with suppress(Exception):
                    self.ctx.logger.warning("空闲巡检失败（下一轮继续）: %s", exc)

    def _patrol_delay(self) -> float:
        delay = IDLE_PATROL_INTERVAL_SEC
        timeout = self.config.game.idle_timeout_min * 60
        if self.config.plugin.enabled and self._sessions and timeout > 0:
            now = time.time()
            for group_id in self._sessions.group_ids():
                state = self._sessions.peek(group_id)
                if state and state.in_game:
                    delay = min(delay, state.last_activity + timeout - now)
        return max(0.1, delay)

    async def _expire_idle(self, group_id: str, received_at: float) -> bool:
        state = self._sessions.peek(group_id) if self._sessions else None
        timeout = self.config.game.idle_timeout_min * 60
        if not state or not state.in_game or timeout <= 0 or received_at - state.last_activity < timeout:
            return False
        return await self._end_stale_game(group_id, state, timeout, received_at)

    async def _patrol_once(self) -> None:
        """执行一轮巡检（独立方法便于测试直接调用，无需等待 60s）。"""
        if not self.config.plugin.enabled or self._sessions is None or self._bank is None:
            return
        # 冷却表顺手 prune（批 A #8：该字典原先只增不减）
        if self._gate is not None:
            self._gate._prune_cooldown()
        timeout_min = int(self.config.game.idle_timeout_min or 0)
        timeout_sec = timeout_min * 60.0
        now = time.time()
        failure = ""
        for group_id in self._sessions.group_ids():
            state = self._sessions.peek(group_id)
            if state is None or not state.in_game:
                continue
            try:
                await self._end_stale_game(group_id, state, timeout_sec, now)
            except Exception as exc:  # noqa: BLE001 —— 单群异常隔离
                failure = "error"
                with suppress(Exception):
                    self.ctx.logger.warning("巡检结束 %s 的对局失败: %s", group_id, exc)
        self._record_result("patrol", failure)

    async def _end_stale_game(self, group_id: str, state: GroupState,
                              timeout_sec: float, now: float) -> bool:
        """判断并结束一个可能已失效的对局；返回是否做了迁移。

        两种情况：
        1. **题目已被删除**（管理员下架）：无论空闲多久都必须放行——该局已无题可玩，
           玩家侧一切指令都会报 puzzle_missing，`%开汤` 又被 in_game_block 拒绝。
        2. **空闲超时**：`last_activity` 距今超过 `idle_timeout_min`（0 = 关闭）。

        ⚠️ `state` 是 `peek()` 返回的**活对象**：`end_game` 会在同一对象上把
        `puzzle_no` 置空。所有后续要用的字段（题目本身）必须在 end_game **之前**
        取好——否则最后一步播报永远拿不到题目（实测第一版就这么空跑了）。
        """
        assert self._sessions is not None and self._bank is not None
        # 批 B：失效判定同样走 puzzle_id（编号重排 ≠ 题目没了）；
        # 同时这段仍遵守批 A 的顺序约束——puzzle 必须在 end_game 之前取好。
        puzzle, invalid = state.resolve_puzzle(self._bank)
        puzzle_missing = puzzle is None or bool(invalid)
        idle_expired = timeout_sec > 0 and (now - (state.last_activity or 0.0)) >= timeout_sec
        if not puzzle_missing and not idle_expired:
            return False
        finished = await self._sessions.finish_if_epoch(
            group_id, epoch_puzzle_no=state.puzzle_no, epoch_started_at=state.started_at,
            idle_cutoff=None if puzzle_missing else now - timeout_sec,
        )
        if not finished:
            return False
        current = self._sessions.peek(group_id)
        if current and current.in_game:
            self.ctx.logger.info("对局自动结束 group=%s，已开新局，跳过旧局揭晓", group_id)
            return True
        if self._gate is not None:
            self._gate.forget_group(group_id)
        reason = "题目已被删除" if puzzle_missing else f"空闲 {int(timeout_sec // 60)} 分钟"
        self.ctx.logger.info("对局自动结束 group=%s（%s）", group_id, reason)
        # 播报：只有 announce 且原因是空闲超时才公布汤底（用户 v1.1 口径：
        # 避免"15 分钟没人理就自动剧透"）。题目被删时无汤底可公布，静默放行。
        if not self.config.plugin.enabled or puzzle_missing or puzzle is None or self.config.game.idle_action != "announce":
            return True
        clues = "\n".join(f"- {clue}" for clue in puzzle.key_clues) or "（本题未设关键线索）"
        try:
            await self._send_template_text(
                group_id, None, "answer_reveal",
                {"answer": puzzle.answer_text, "clues": clues},
            )
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("超时揭晓失败 group=%s reason=%s", group_id, type(exc).__name__)
        return True

    async def _judge_turn(self, group_id: str, user_id: str, text: str, message_id: Any) -> None:
        """G3 判定回调（经 gate spawn 投递，不在 hook 热路径上）。

        流程：快照群状态 → JudgeService（网络 I/O，不持锁）→ 单次原子提交
        （线索锁存 + 通关跃迁 + 问答史 + 活跃时间）→ 贴表情（重试→戳一戳→文本，
        COOP §3.2 降级链）→ 星级叠加。
        模型自由文本全程不进入发送管道（P0）：唯一可能发出的文本来自
        persona_texts 模板（react_failed / cleared）。

        Round 22（并行判定）：同一群的多条发言现在可同时在途——判定用快照、
        网络调用不持锁、提交时按 epoch 校验。旧实现从 get_or_create 起就长期
        持有共享状态对象，多条并发判定会互相看到半更新的进度。
        """
        assert self._sessions is not None and self._bank is not None
        assert self._portal is not None and self._judge_service is not None
        state = await self._sessions.snapshot(group_id)
        if state is None or not state.in_game or state.folder_no is None or (state.puzzle_no is None and not state.live):
            return
        # 批 B：按 puzzle_id 解析（不是按编号）——编号会因管理员增删而前移，
        # 直接按编号取会让本局**静默换成另一道题**，判定用错汤底。
        # 解析不出（题目被删）或解析失败时这条判定直接丢弃，不贴任何表情：
        # 玩家侧的下一条指令会走 _require_puzzle 得到明确答复并把群放出来。
        puzzle, invalid = state.resolve_puzzle(self._bank)
        if puzzle is None or invalid:
            with suppress(Exception):
                self.ctx.logger.info(
                    "判定丢弃：题目已失效 group=%s reason=%s", group_id, invalid or "missing",
                )
            return
        position = self._bank.locate_puzzle(state.puzzle_id) if not state.live else None
        current_folder, current_puzzle = position or (state.folder_no, state.puzzle_no)
        folder = state.live.theme if state.live else self._bank.get_folder(current_folder)
        if folder is None:
            return

        # Round 13：选择型题目——「1 / A / 选项2 / 选项原文」视为作答，不走是非判定
        # （否则「1」会被判成「口误」）。答对公布汤底并散场，答错贴👎继续本局。
        if puzzle.answer_type == "choice" and puzzle.answer_options:
            picked = match_option_index(text, puzzle.answer_options)
            if picked is not None:
                await self._resolve_choice_pick(
                    group_id, message_id, puzzle, picked,
                    epoch_puzzle_no=state.puzzle_no,
                    epoch_started_at=state.started_at,
                )
                return

        include_truth = True
        if self.config.decision.provider != "jev":
            include_truth = self.config.decision.fallback_state_truth == "include"
        outcome = await self._judge_service.judge_turn(
            puzzle, folder, state, text, include_truth=include_truth,
        )
        self._record_result("judge", outcome.error_kind)

        # 判定日志：白名单字段（output_len / error_kind），永不落模型原文
        # Round 25：加时间戳（ts 供程序比对，at 供人肉回看测试时间）
        # 批 D #12：并入统一日志（与玩家消息同一文件，靠 event 区分）。
        # 附带记下题目位置编号，便于把记录与题库对上（纯编号，不含题面文本）。
        try:
            log_ts, log_at = now_pair()
            await self._group_log(group_id).record_judge({
                "ts": log_ts,
                "at": log_at,
                "group_id": group_id,
                "user_id": user_id,
                "provider": self.config.decision.provider,
                "output_len": outcome.output_len,
                "error_kind": outcome.error_kind,
                "reaction": outcome.reaction,
                "star": outcome.star,
                "newly_confirmed": len(outcome.newly_confirmed),
                # Round 20：低置信兜底可观测（数值/布尔，非模型自由文本）
                "low_confidence": outcome.low_confidence,
                "reaction_confidence": outcome.reaction_confidence,
                # Round 22：本次是否经 LLM 升级通道判定（可观测性，不含自由文本）
                "escalated": outcome.escalated,
                # Round 27：是否经第三方视角自复核改判
                "self_reviewed": outcome.self_reviewed,
                # Round 29：用量与前缀缓存命中（纯整数；验证缓存优化是否生效）
                "prompt_tokens": outcome.prompt_tokens,
                "cache_hit_tokens": outcome.cache_hit_tokens,
                "cache_miss_tokens": outcome.cache_miss_tokens,
                # Round 31：本次判定墙钟耗时（毫秒）。与上面几个用量字段一起看：
                # elapsed_ms 高 + cache/prompt 正常 ⇒ 时间花在推理或网关上；
                # 只靠体感永远分不清是哪一种，所以落成数字。
                "elapsed_ms": outcome.elapsed_ms,
                # 批 D：题目位置（便于把判定与题库对照）
                "folder_no": current_folder,
                "puzzle_no": current_puzzle,
            })
            self._record_result("log")
        except ValueError:
            self._record_result("log", "schema")
            self.ctx.logger.warning("判定日志字段越界（P0 闸门拦截），已丢弃")
        except Exception as exc:  # noqa: BLE001 —— 日志是旁路，绝不能拖垮判定
            self._record_result("log", "error")
            # Round 32 修复（SEC-013）：旧实现只捕 ValueError，于是磁盘满 /
            # 日志目录只读 / 文件被占用时 OSError 会冒出去，跳过下面的
            # commit_judgment——玩家没表情、进度与 ask_count 全丢，冷却却已消耗。
            # 日志只影响可观测性，失败必须降级为告警。
            with suppress(Exception):
                self.ctx.logger.warning("判定日志写入失败（已跳过，不影响判定）：%s", exc)

        # 线索锁存 + 通关跃迁 + 问答史 + 活跃时间：单次原子提交（Round 22）。
        # epoch（puzzle_no/started_at）在快照时记录，提交时校验——判定期间若该群
        # 已 %结束、换题或被复位，本条结论属于旧局，只丢弃副作用，不影响新局。
        threshold = self._bank.effective_clear_threshold(puzzle)
        committed = await self._sessions.commit_judgment(
            group_id,
            epoch_puzzle_no=state.puzzle_no,
            epoch_started_at=state.started_at,
            newly_confirmed=outcome.newly_confirmed,
            qa_entry={"q": text, "reaction": outcome.reaction},
            max_recent=self.config.game.max_recent_qa,
            clear_threshold=threshold,
        )
        if not committed["stale"] and committed["cleared"]:
            if state.live:
                try:
                    folder_no, puzzle_no = await self._bank.archive_live(state.live.source(), puzzle)
                except (OSError, ValueError, RuntimeError) as exc:
                    self.ctx.logger.warning("真随机收录失败 group=%s reason=%s", group_id, type(exc).__name__)
                    await self._send_template_text(group_id, message_id, "live_save_failed", {})
                else:
                    await self._send_template_text(group_id, message_id, "live_saved", {
                        "folder_title": folder.title, "folder_no": folder_no, "puzzle_no": puzzle_no,
                    })
            # 播报一次（mark_cleared 只在首次跃迁返回 True，等价语义已在提交内保证）
            await self._send_template_text(
                group_id, message_id, "cleared",
                {"confirmed": committed["confirmed_count"], "threshold": threshold},
            )

        # 表情回应：主反应 → 失败重试一次 → 戳一戳 → react_failed 模板
        reacted = await self._react_answer(message_id, outcome.reaction)
        # 星级叠加（G3-6 结论：tie 到 reacted——主表情通道全失败时贴星大概率同样
        # 失败，且孤立 ⭐ 没有判定语义；react_failed 文本已承载兜底语义，不再贴星）
        if reacted and outcome.star and self.config.reply.star_overlay == "overlay":
            star_id = self.config.game.reaction_emoji_ids.get("star")
            if star_id is not None:
                await self._portal.react(message_id, star_id)
        if not reacted:
            poke_result = await self._portal.poke(group_id=group_id, user_id=user_id)
            if not poke_result["ok"]:
                await self._send_template_text(
                    group_id, message_id, "react_failed",
                    {
                        "reaction_label": REACTION_LABELS.get(outcome.reaction, outcome.reaction),
                        # Round 13：图例不再硬写在这里——按实际生效的 emoji 码点拼装，
                        # 用户改过 reaction_emoji_ids 后兜底文案依然对得上（见 constants）。
                        "legend": reaction_legend(self.config.game.reaction_emoji_ids),
                    },
                )
        # 活动时间以玩家提问为准，判定完成不续期。

    async def _react_answer(self, message_id: Any, reaction: str) -> bool:
        emoji_id = self.config.game.reaction_emoji_ids.get(reaction)
        if emoji_id is not None:
            for _ in range(2):
                if (await self._portal.react(message_id, emoji_id))["ok"]:
                    self._record_result("reaction")
                    return True
        self._record_result("reaction", "failed")
        return False

    async def _resolve_choice_pick(
        self, group_id: str, message_id: Any, puzzle: Puzzle, picked: int,
        *, epoch_puzzle_no: int | None = None, epoch_started_at: float | None = None,
    ) -> None:
        """选择型作答落账：对 → 公布汤底并散场；错 → 只贴「不是」，本局继续。

        正确项由 `answer_text` 与选项逐字比对得出（保存时已校验必然对得上）。
        文案仍全部来自 persona_texts 模板（P0）：answer_reveal / react_failed。

        Round 22 评审 P1-03：答对时必须按 epoch 原子结束本局。原实现无条件
        `end_game`——旧局作答（判定期间玩家已 %结束 + %开汤）会把**新局**结束掉
        并公布上一题汤底；两名玩家同时答对还会重复公布两次。
        """
        assert self._sessions is not None and self._portal is not None
        correct = correct_option_index(puzzle)
        if correct is not None and picked == correct:
            finished = await self._sessions.finish_if_epoch(
                group_id,
                epoch_puzzle_no=epoch_puzzle_no,
                epoch_started_at=epoch_started_at,
            )
            if not finished:
                return  # 旧局作答：不结束新局、不公布汤底
            clues = "\n".join(f"- {clue}" for clue in puzzle.key_clues) or "（本题未设关键线索）"
            await self._send_template_text(
                group_id, message_id, "answer_reveal",
                {"answer": puzzle.answer_text, "clues": clues},
            )
            return
        if not await self._react_answer(message_id, "down"):
            await self._send_template_text(
                group_id, message_id, "react_failed",
                {
                    "reaction_label": REACTION_LABELS.get("down", "不是"),
                    "legend": reaction_legend(self.config.game.reaction_emoji_ids),
                },
            )

    async def _send_template_text(self, group_id: str, message_id: Any, key: str, variables: dict[str, Any]) -> None:
        """渲染模板并经 portal 引用发送（G3 通关播报 / react_failed 末端）。

        Round 32 修复（H1）：**渲染失败绝不允许静默**。
        旧实现在这里直接 `render()`，一旦模板里有未提供的占位符、或题目数据带
        花括号，`TemplateError`/`ValueError` 就会冒出去——而此时命令已经把状态
        改完并落盘了（`%开汤` 已 `begin_game`、`%提示` 已自增、`%答案` 已
        `end_game`）。玩家侧表现就是「操作成功但什么都没收到」。

        这里降级为一条固定文案（不依赖任何模板变量），保证玩家至少知道
        「出事了、该找管理员」，而不是沉默。
        """
        assert self._sessions is not None and self._portal is not None and self._texts is not None
        state = await self._sessions.get_or_create(group_id)
        try:
            text = self._texts.render(key, **variables)
        except Exception as exc:  # noqa: BLE001 —— 渲染失败：降级到固定文案
            with suppress(Exception):
                self.ctx.logger.warning(
                    "模板渲染失败 key=%s：%s；已降级到固定文案", key, exc,
                )
            text = RENDER_FAILED_FALLBACK
        if not str(text).strip():
            # 空串同样不可接受：玩家会收到一条空消息（比报错更难排查）。
            with suppress(Exception):
                self.ctx.logger.warning("模板渲染为空 key=%s；已降级到固定文案", key)
            text = RENDER_FAILED_FALLBACK
        result = await self._portal.send_reply(
            state.stream_id, text, message_id, group_id=group_id,
            mode=self.config.reply.reply_mode,
        )
        if not isinstance(result, dict):
            self.ctx.logger.warning("模板发送无回执 group=%s key=%s", group_id, key)
        elif not result.get("ok"):
            self.ctx.logger.warning("模板发送失败 group=%s key=%s route=%s reason=%s", group_id, key,
                                    result.get("route", "none"), result.get("error_kind") or "send_rejected")
        elif key == "answer_reveal" and message_id is None:
            self.ctx.logger.info("超时揭晓已发送 group=%s route=%s", group_id, result.get("route", "unknown"))

    def _spawn(self, coro) -> bool:
        return self._submit(coro, self._gen_tasks, self.config.game.max_concurrent_tasks)

    def _spawn_command(self, coro) -> bool:
        return self._submit(coro, self._command_tasks, self.config.game.max_concurrent_tasks)

    def _spawn_judge(self, coro) -> bool:
        return self._submit(coro, self._judge_tasks, self.config.game.max_concurrent_judgments)

    def _submit(self, coro, pool: set[asyncio.Task], limit: int) -> bool:
        if len(pool) >= max(1, limit):
            coro.close()
            return False
        self._track(coro, pool)
        return True

    def _track(self, coro, pool: set[asyncio.Task]) -> None:
        """建任务 + 双份引用：pool 管池额度，_tasks 管卸载时统一取消。

        Round 22 评审 P2-08：加 done callback 记录未捕获异常。旧实现只挂 discard，
        后台任务炸掉时不进插件日志、玩家也没有任何提示，只能靠 asyncio 的 GC 警告
        猜。这里只记异常类型与归类（不含 message——message 可能夹带玩家原文/汤底）。
        """
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        pool.add(task)
        task.add_done_callback(pool.discard)
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(self._log_task_failure)

    def _log_task_failure(self, task: asyncio.Task) -> None:
        """后台任务收尾：非取消异常写一条告警（P0：只记类型，不记自由文本）。"""
        if task.cancelled():
            return
        exc = task.exception()
        self._record_result("task", "error" if exc else "")
        if exc is None:
            return
        with suppress(Exception):  # 日志失败绝不影响主流程
            self.ctx.logger.warning(
                "后台任务异常终止: %s (%s)", type(exc).__name__, classify_error(exc),
            )

    async def _resolve_stream(self, group_id: str) -> str:
        """group_id → stream_id（热重载后首次接触的群补齐双写）。"""
        try:
            stream = await self.ctx.chat.get_stream_by_group_id(group_id)
        except Exception as exc:  # noqa: BLE001 —— 降级边界：任何失败都按"无流"处理并告警
            self.ctx.logger.warning("解析聊天流失败 group=%s: %s", group_id, exc)
            return ""
        if isinstance(stream, dict):
            return str(stream.get("stream_id") or stream.get("session_id") or "")
        return ""

    # ── 闸门 Hook（G2 交互层入口）──────────────────────────────

    @HookHandler(
        "chat.receive.before_process",
        name="ts_gate",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=2000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def ts_gate(self, message: Any = None, **kwargs: Any) -> HookResult:
        # 批 A #7：`[plugin].enabled` 此前是个**假开关**——配置项与 UI 描述都写着
        # 「关闭后闸门与判定全部停用」，但全仓没有任何代码读它，管理员关掉后
        # 插件照常接管群聊。这里放在 hook 最前面（O(1) 属性读，不违反热路径纪律）。
        if not self.config.plugin.enabled:
            return {"action": "continue"}
        if self._gate is None:
            return {"action": "continue"}
        return await self._gate.triage(message, **kwargs)


def create_plugin() -> TurtleSoupPlugin:
    """Runner 入口工厂（无参数）。"""
    return TurtleSoupPlugin()
