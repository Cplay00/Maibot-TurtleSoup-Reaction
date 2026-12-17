"""代码逻辑常量：指令表、反应枚举、emoji 码点、存储文件名。

不含任何玩家可见文案（玩家可见文本一律来自 defaults/persona_texts.json 模板渲染）。
可调阈值/开关一律走 plugin.py 的 config_model，禁止在此硬编码（COOP §3.3）。
"""

from __future__ import annotations

from .sigil import COMMAND_PATTERN, COMMAND_SIGIL, LEGACY_COMMAND_SIGIL  # noqa: F401  (再导出)

# ── 指令表（Phase 2 闸门解析用）───────────────────────────────────
# 中文指令名 -> 内部处理器 key。规范名之外的名字是【别名】（Round 8 追加：
# 类别→题册；旧文案教过玩家的 选题/列表 也收录），指向同一处理器，
# 绝不出现在帮助文案里——玩家只学规范名。表中键不含任何起手符号（符号由
# core/sigil.py 统一处理）。
COMMAND_HANDLERS: dict[str, str] = {
    "帮助": "help",
    "题册": "folders",
    "类别": "folders",  # 旧名别名
    "选题": "folders",  # 旧文案写法别名
    "题目": "puzzles",
    "列表": "puzzles",  # 旧文案写法别名
    "开汤": "start",
    "提示": "hint",
    "指引": "guidance",
    "当前": "current",
    "进度": "progress",
    "结束": "quit",
    "答案": "answer",
}

# 指令正则：{起手符号}{指令}( {参数})?，指令与参数间存在空格；参数可含内部空格。
# Round 24：起手符号改为 `%`（规范）并继续兼容 `/`；正则本体在 core/sigil.py，
# 由文件顶部再导出。

# ── 反应系统 ─────────────────────────────────────────────────────
# reaction 的五个 criterion key（choice 互斥枚举）；star 不在其中，由 praise 层叠加
REACTION_KEYS: tuple[str, ...] = ("up", "down", "wiggle", "fist", "question")

# praise（叠加层）在 emoji 映射中的 key
PRAISE_KEY = "star"

# 反应 emoji 默认十进制 Unicode 码点（config [game].reaction_emoji_ids 的默认值，可被覆盖）
REACTION_EMOJI_IDS_DEFAULT: dict[str, int] = {
    "up": 128077,  # 👍 U+1F44D
    "down": 128078,  # 👎 U+1F44E
    "wiggle": 9757,  # ☝ U+261D
    "fist": 128074,  # 👊 U+1F44A
    "question": 10068,  # ❔ U+2754
    "star": 11088,  # ⭐ U+2B50（praise 叠加层）
}

# 反应中文标签（代码内枚举映射，供 react_failed 模板占位；非模型自由文本）
REACTION_LABELS: dict[str, str] = {    "up": "是",
    "down": "不是",
    "wiggle": "是也不是",
    "fist": "不相关",
    "question": "可能口误了",
    # Round 30 把 ⭐ 从「praise 打分」改绑为「本次发现关键线索」；
    # Round 31 批 C：标签同步。旧文案「精彩的提问」会让玩家以为只是夸奖，
    # 而它实际是唯一表示"你说到点子上了"的即时正反馈，含义必须说清。
    "star": "摸到关键线索",
}


def reaction_legend(emoji_ids: dict[str, int]) -> str:
    """图例文本（react_failed 模板的 {legend} 变量）：按【实际生效】的码点拼装。

    Round 13 修因：这段文案原先是硬写在 plugin.py 发送路径里的字面量
    （"👍是 👎不是 ☝️是也不是 👊无关 ⭐精彩 ❔口误"），有两个毛病：
    ① 违反 COOP §3.2「玩家可见文本只出自模板 / 枚举映射」，且藏在发送层不易审；
    ② 用户改了配置 [game.reaction_emoji_ids] 之后，图例与实际贴出的表情对不上
       ——降级兜底那一刻恰恰最需要图例准确。

    做法：REACTION_LABELS（枚举键 → 中文标签，非模型自由文本）+ 配置码点拼装；
    缺码点或码点非法的键直接跳过（不猜表情，也不让兜底路径抛错）。
    """
    parts: list[str] = []
    for key in (*REACTION_KEYS, PRAISE_KEY):
        label = REACTION_LABELS.get(key)
        raw = emoji_ids.get(key)
        if not label or raw is None:
            continue
        try:
            char = chr(int(raw))
        except (TypeError, ValueError, OverflowError):
            continue
        parts.append(f"{char}{label}")
    return " ".join(parts)


# ── 统一交互日志（Round 31 批 D / #12）──────────────────────────
# 用户要求把「玩家消息 + 判定 + 用量」整合成一份简易 JSON 日志。
#
# 设计：**一个群一个 logs/<群>.jsonl**，用 `event` 区分三类记录：
#   event="ask"   玩家 @bot 提问（含原话）
#   event="cmd"   玩家指令（含原话）
#   event="judge" 一次判定（零玩家原话、零模型原文）
#
# P0 不变量怎么继续守住（关键）：
# 以前靠「文件隔离」——判定日志单独一个文件，玩家原话单独一个目录，于是
# 「判定日志文件字节里不含汤底」可以整文件断言。合并后同一个文件里既有玩家
# 原话（可能复述汤底）也有判定记录，整文件断言不再成立。
# 因此改成**按 event 分别白名单**：
#   · 判定记录（event="judge"）禁止出现 `text` / `nickname` 等玩家原话字段；
#   · 玩家记录不出现判定侧字段。
# 两者共用一份字段并集，但每条记录只允许自己那一类的子集——这是结构性闸门，
# 越界直接抛错且不落盘，比"文件隔离"更难被后续改动绕过。
#
# 为什么不用 SQLite：宿主沙箱里 db 文件的并发写/备份/迁移都更复杂，而 JSONL
# 已经具备轮转、原子追加与字段白名单；查询需求只是「按群看最近 N 条」，
# 不构成引入 RDBMS 的理由。

LOG_FIELDS_BASE: set[str] = {"event", "ts", "at", "group_id", "user_id"}

# 判定记录允许的字段（P0：**绝不含** text / nickname —— 模型原文与玩家原话都不落这里）
JUDGE_LOG_FIELDS: set[str] = LOG_FIELDS_BASE | {
    "provider",
    "output_len",
    "error_kind",
    "reaction",
    "star",
    "newly_confirmed",
    # Round 20：低置信兜底可观测（数值/布尔，非模型自由文本）
    "low_confidence",
    "reaction_confidence",
    # Round 22：本次是否经 LLM 升级通道判定
    "escalated",
    # Round 27：是否经第三方视角自复核并改判
    "self_reviewed",
    # Round 29：用量与前缀缓存命中（纯整数，P0 安全；用于验证缓存优化是否生效）
    "prompt_tokens",
    "cache_hit_tokens",
    "cache_miss_tokens",
    # Round 31：单次判定耗时（毫秒，纯整数）
    # 用户观测到「无论怎么设置模型参数都会长时间思考」，但日志此前没有任何
    # 耗时字段，只能靠体感。补上后可用「判定耗时 vs reasoning_tokens」直接
    # 验证推理档位是否真的生效（首判 + 升级 + 自复核的累计墙钟时间）。
    "elapsed_ms",
    # 批 D：判定当时的题目位置，便于把记录与题库对上（纯编号，不含题面文本）
    "folder_no",
    "puzzle_no",
}

# 玩家消息记录允许的字段（含原话，这是它存在的唯一理由）
CHAT_LOG_FIELDS: set[str] = LOG_FIELDS_BASE | {
    "nickname",  # 便于人工回看是谁说的；不参与任何判定
    "text",      # 玩家原话
    "kind",      # ask=提问 cmd=指令
    "command",   # kind=cmd 时的规范指令名（如 开汤），ask 为空串
    "in_game",   # 当时是否在游戏中
}

# 合并文件的总字段并集（JsonlLog 的静态闸门用它；逐条校验见 audit.py）
LOG_FIELDS_UNION: set[str] = JUDGE_LOG_FIELDS | CHAT_LOG_FIELDS

# ── 空闲巡检（批 A #1）───────────────────────────────────────────
# PLAN §3.7 要求：15 分钟（可配）无 @bot 活动 → 巡检任务（60s 周期）处理。
# 该巡检此前从未实现——`idle_timeout_min` / `idle_action` 只有配置项和文档，
# 于是 full 接管模式会把整个群永久静音（且 in_game 持久化，重启后依然静音）。
IDLE_PATROL_INTERVAL_SEC = 60.0

# ── 推理型模型的额度告警阈值（Round 29）─────────────────────────
# 部分推理型模型先输出 reasoning_content，
# 单次消耗 900–1700 token，之后才输出 ~80 token 的正文。
# max_tokens 低于此值时正文可能为空（content=None），判定必然失败。
# 这里只用于告警，代码不会擅自放大该配置。
REASONING_MIN_TOKENS_WARN = 2000

# ── 模板渲染失败的兜底文案（Round 32 / H1）──────────────────────
# 状态已经提交（%开汤 已 begin_game、%提示 已自增、%答案 已 end_game）之后，
# 若模板渲染抛异常或产出空串，玩家原本什么都收不到。这里用一条**不含任何
# 占位符**的固定文案兜底：宁可让玩家知道"出故障了"，也不要沉默。
# 放在 constants 而非 persona_texts，正是因为它必须在模板系统失效时仍可用。
RENDER_FAILED_FALLBACK = "（这条回复的模板渲染失败了，请联系管理员检查「人设」页的自定义文案。）"

# ── 存储文件名（相对 ctx.paths.data_dir）──────────────────────────
BANK_FILE = "bank.json"
GROUPS_FILE = "groups.json"
PROMPTS_FILE = "prompts.json"
PERSONA_TEXTS_FILE = "persona_texts.json"
LOG_DIR = "logs"
LOG_ROTATE_BYTES = 5 * 1024 * 1024
LOG_KEEP_ROTATIONS = 3

# ── 消息段类型（SDK Send 字典协议 / MessageSegment 规范形状：{type, data}）──
# 注意 data 的类型按段类型区分（COOP §2 item 10）：
#   text 段 data 必须是纯字符串（Host 归一化为 str；传 dict 会把 repr 当正文发出）；
#   reply / at 段 data 必须是 dict（{"target_message_id":…} / {"target_user_id":…}，
#   原样透传不经归一化）。
SEG_TEXT = "text"
SEG_REPLY = "reply"
SEG_AT = "at"
