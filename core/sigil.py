"""指令起手符号（Round 24）：规范符号 `%`，旧符号 `/` 继续兼容。

背景：QQ 群里 `/` 开头太容易与宿主本体指令（`/pm`、`/clear` 等）以及玩家随手
打的路径/分数混淆；用户要求把本插件的指令起手符号统一换成 `%`。

三条硬约束：
1. **解析层双符号**：`%帮助` 与 `/帮助` 都能执行——玩家旧习惯不断档，且帮助文案
   教的是 `%`；宿主 @Command 组件 pattern 同样按 `[%/]` 注册。
2. **玩家可见文案只教 `%`**：出厂模板、页面提示、README 一律 `%`。
3. **存量数据自愈迁移**：真机 data_dir 里的 `persona_texts.json` / `prompts.json`
   可能已被用户改写（如「名侦探雪莉」人设组），部署不会覆盖它们；`%` 教不会
   老文案就白改。因此加载期做定点替换，改前留备份、可回滚、幂等。
"""

from __future__ import annotations

import re

# 规范起手符号（玩家文案一律教这个）与兼容旧符号（解析层照收）
COMMAND_SIGIL = "%"
LEGACY_COMMAND_SIGIL = "/"
COMMAND_SIGILS: tuple[str, ...] = (COMMAND_SIGIL, LEGACY_COMMAND_SIGIL)

# 全角百分号（U+FF05）：中文输入法下极易打出，真机群里实测就有人发 `％开汤`。
# 解析层必须收（否则玩家以为指令坏了）；文案仍然只教半角 `%`，不教全角。
FULLWIDTH_COMMAND_SIGIL = "％"

# 指令解析正则：{起手符号}{指令}( {参数})?；参数可含内部空格。
# 字符类同时接受 `%` / `％`（全角）/ `/`（旧写法），整词锚定语义不变。
COMMAND_PATTERN = r"^[%/％](\S+)(?:\s+(.+))?$"

# 宿主 @Command pattern 的起手符号片段（拼在指令词前）
PATTERN_SIGILS = r"[%/％]"

# 拉丁别名（玩家手滑/老习惯）：别名本身不含符号，比较时先去掉起手符号再查表
COMMAND_ALIASES: dict[str, str] = {"help": "帮助", "h": "帮助"}


def normalize_sigil(text: str) -> str:
    """把开头的旧符号 `/` 或全角 `％` 归一为规范半角 `%`（仅限第一个字符）。"""
    stripped = text.lstrip()
    if stripped[:1] in (LEGACY_COMMAND_SIGIL, FULLWIDTH_COMMAND_SIGIL):
        return COMMAND_SIGIL + stripped[1:]
    return text


# 迁移用：只替换「处于词首位置」的指令词，绝不碰正文里作为分隔符的斜杠。
# 反例（必须不动）：`汤面/提示/指引`（斜杠前是汉字，是并列分隔而非指令起手）。
_LEGACY_TOKEN_RE = re.compile(
    r"(?<![\u4e00-\u9fffA-Za-z0-9])[/％](帮助|题册|类别|选题|题目|列表|开汤|提示|指引"
    r"|当前|进度|结束|答案|指令|help|h)(?![\u4e00-\u9fffA-Za-z0-9])"
)


def migrate_command_sigil(text: str) -> str:
    """把文案里作为【指令起手】的 `/词`、`％词` 换成规范 `%词`（幂等）。

    两种旧写法都归一：`/` 是历史写法，`％` 是中文输入法的全角产物（真机群里出现过，
    玩家以为能用）；文案统一教半角 `%`，避免同一份说明里三种符号混排。
    """
    if "/" not in text and FULLWIDTH_COMMAND_SIGIL not in text:
        return text
    return _LEGACY_TOKEN_RE.sub(lambda m: f"{COMMAND_SIGIL}{m.group(1)}", text)
