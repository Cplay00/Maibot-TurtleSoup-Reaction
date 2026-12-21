"""指令路由：解析 @bot 文本 → 副作用（状态机/题库）→ 返回模板键与变量。

本模块不直接产出玩家可见文本（一律返回 (key, vars) 由 PersonaTexts 渲染），
也不直接发送（由 plugin 层经 portal 发送）。错误以 TemplateError(key, **vars)
抛出，由调用方渲染对应错误模板。
"""

from __future__ import annotations

import re
import secrets
from contextlib import suppress
from typing import Any

from .constants import COMMAND_HANDLERS, COMMAND_PATTERN
from .errors import TemplateError
from .live import LiveGames
from .state import GroupState, SessionStore
from .store import PuzzleBank
from .texts import PersonaTexts

# 兼容别名：TemplateError 自 G4 起上移至 core.errors（texts 渲染层共用）
__all__ = ["CommandRouter", "TemplateError"]

# Round 32（M8）：玩家输入回显上限。超过此长度的参数一律截断，
# 否则一条 `%题册 <5000 位数字>` 会让错误模板渲染出 5000 字消息
# （刷屏 / 触发平台风控 / 把正常提示淹没）。
_MAX_ARG_ECHO = 20


def _shorten_arg(arg: str) -> str:
    """把回显用的原始参数截断到安全长度。"""
    text = str(arg)
    if len(text) <= _MAX_ARG_ECHO:
        return text
    return text[:_MAX_ARG_ECHO] + "…"


class CommandRouter:
    """10 条指令的解析与执行。所有玩家可见文本经 PersonaTexts 模板。"""

    def __init__(
        self,
        bank: PuzzleBank,
        sessions: SessionStore,
        texts: PersonaTexts,
        *,
        hint_limit: int,
        guidance_limit: int,
        live: LiveGames | None = None,
    ) -> None:
        self._live = live
        self._bank = bank
        self._sessions = sessions
        self._texts = texts
        self._hint_limit = hint_limit
        self._guidance_limit = guidance_limit

    def bind_limits(self, *, hint_limit: int, guidance_limit: int) -> None:
        """配置热更新入口（Round 23）：%提示 %指引 的上限运行期可改。

        原先只在 __init__ 读一次、on_config_update 又不重建 router ⇒ 改配置不生效。
        """
        self._hint_limit = hint_limit
        self._guidance_limit = guidance_limit

    # ── 解析 ──────────────────────────────────────────────────

    @staticmethod
    def parse(text: str) -> tuple[str, str] | None:
        """{起手符号}{指令}( {参数})? → (handler_key, arg)；非指令返回 None。

        Round 24：起手符号规范为 `%`，旧符号 `/` 继续兼容；符号只由正则消费，
        COMMAND_HANDLERS 的键永远不带符号。
        """
        match = re.match(COMMAND_PATTERN, text.strip())
        if match is None:
            return None
        raw_name, arg = match.group(1), (match.group(2) or "").strip()
        key = COMMAND_HANDLERS.get(raw_name)
        if key is None:
            return None
        return key, arg

    @staticmethod
    def is_command(text: str) -> bool:
        return CommandRouter.parse(text) is not None

    def is_live_cancel(self, group_id: str, text: str) -> bool:
        return bool(self._live and self._live.pending(group_id) and self.parse(text) == ("quit", ""))

    # ── 执行 ──────────────────────────────────────────────────

    async def handle(
        self,
        group_id: str,
        user_id: str,
        text: str,
        *,
        state: GroupState | None = None,
        message_id: Any = None,
        received_at: float | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """执行指令，返回 (模板键, 变量)。未知指令返回 ("", {}) 由调用方继续分诊。"""
        parsed = self.parse(text)
        if parsed is None:
            return "", {}
        key, arg = parsed
        if state is None:
            state = await self._sessions.get_or_create(group_id)
        handlers = {
            "help": self._cmd_help,
            "folders": self._cmd_folders,
            "puzzles": self._cmd_puzzles,
            "start": self._cmd_start,
            "hint": self._cmd_hint,
            "guidance": self._cmd_guidance,
            "current": self._cmd_current,
            "progress": self._cmd_progress,
            "quit": self._cmd_quit,
            "answer": self._cmd_answer,
        }
        if self._live and self._live.pending(group_id):
            if key == "quit":
                self._live.cancel(group_id)
                return "live_cancelled", {}
            if key == "start" or (key == "folders" and arg):
                raise TemplateError("live_wait")
        if key == "start" and arg == "真随机":
            if state.in_game:
                raise TemplateError("in_game_block")
            if not self._live or not self._live.enabled:
                raise TemplateError("live_disabled")
            return await self._live.start(group_id, state, message_id)
        started_at = state.started_at
        template, variables = await handlers[key](group_id, state, arg)
        if key in ("hint", "guidance", "current", "progress") and started_at is not None:
            await self._sessions.touch(group_id, now=received_at, epoch_started_at=started_at)
        selected_list = template == "puzzles_list" and variables.get("folder_no") == state.selected_folder_no(self._bank)
        if (template in ("help", "folders_selected") or selected_list) and self._live and self._live.enabled:
            variables["live_enabled"] = True
        return template, variables

    async def _require_puzzle(self, group_id: str, state: GroupState):
        """取当前题目；题目已失效时**先释放该群**再报错（批 A #3 + 批 B）。

        批 A #3：状态里存的是「题册序号 + 题目序号」位置编号，管理员删掉正在玩的
        那道题后 `in_game` 仍是 True 而题目已不存在 ⇒ 玩家被永久锁死（`%开汤` 撞
        in_game_block、`%答案`/`%提示` 全报 puzzle_missing，只能自己猜出 `%结束`）。

        批 B：编号会因增删而前移，所以真正的解析走 `puzzle_id`（见
        `PuzzleBank.resolve_active_puzzle`）。以下两种都算"这一局已失效"：
        - `missing`：题目确实被删了；
        - `drift`：旧状态没有 id 可锚定，落在编号上的已是另一道题——宁可结束，
          也绝不静默换题（那会让判定用错汤底，属于剧透级错误）。

        失效时一律就地 end_game 把群放出来，报错文案仍走既有模板。
        """
        if not state.in_game or state.folder_no is None or (state.puzzle_no is None and not state.live):
            raise TemplateError("not_in_game")
        puzzle, invalid = state.resolve_puzzle(self._bank)
        if puzzle is None or invalid:
            folder = self._bank.get_folder(state.folder_no)
            # 批 A #3 / Round 32（M1）：`end_game` 会把活对象上的 puzzle_no 置空，
            # 之后再读就只能拿到 None，玩家会看到「《卷》里没有第 None 题」。
            # 先把构造报错所需的值全部取到局部变量，再释放对局。
            failed_no = state.puzzle_no
            folder_title = folder.title if folder else f"第 {state.folder_no} 册"
            with suppress(KeyError, ValueError):
                await self._sessions.end_game(group_id)
            raise TemplateError(
                "puzzle_missing",
                no=failed_no,
                folder_title=folder_title,
            )
        return puzzle

    @staticmethod
    def _surface_with_options(puzzle) -> str:
        """选择型题目：汤面后追加编号选项（编号与玩家要发的答案写法一致）。

        选项文字来自题库数据，编号是格式而非文案；剧情型原样返回。
        """
        if puzzle.answer_type != "choice" or not puzzle.answer_options:
            return puzzle.surface
        listing = "\n".join(
            f"{index + 1}. {option}" for index, option in enumerate(puzzle.answer_options)
        )
        return f"{puzzle.surface}\n\n{listing}"

    # ── 各指令 ────────────────────────────────────────────────

    async def _cmd_help(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        return "help", {}

    async def _cmd_folders(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        if not arg:
            items = "\n".join(f"{f['no']}. {f['title']}（{f['puzzle_count']} 题）" for f in self._bank.list_folders())
            if not items:
                items = "（书架空空如也，等管理员上架）"
            return "folders_list", {"items": items}
        try:
            folder_no = int(arg)
        except ValueError as exc:
            raise TemplateError("folder_missing", no=_shorten_arg(arg)) from exc
        folder = self._bank.get_folder(folder_no)
        if folder is None:
            raise TemplateError("folder_missing", no=folder_no)
        try:
            await self._sessions.select_folder(group_id, folder_no, source=folder)
        except ValueError as exc:
            raise TemplateError("in_game_block") from exc
        return "folders_selected", {"no": folder_no, "title": folder.title}

    async def _cmd_puzzles(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        folder_no: int
        folder = None
        if arg:
            try:
                folder_no = int(arg)
            except ValueError as exc:
                raise TemplateError("folder_missing", no=_shorten_arg(arg)) from exc
            folder = self._bank.get_folder(folder_no)
        else:
            folder_no = state.selected_folder_no(self._bank)
            folder = self._bank.get_folder(folder_no)
        if folder is None or folder_no <= 0:
            if arg:
                raise TemplateError("folder_missing", no=_shorten_arg(arg) if not folder_no else folder_no)
            raise TemplateError("folder_not_selected")
        listing = self._bank.list_puzzles(folder_no)
        items = "\n".join(f"{entry['no']}. {entry['title']}" for entry in listing)
        if not items:
            items = "（这一册还没有题目）"
        return "puzzles_list", {"folder_no": folder_no, "folder_title": folder.title, "items": items}

    async def _cmd_start(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        if state.in_game:
            raise TemplateError("in_game_block")
        folder_no: int
        puzzle_no: int
        if arg:
            match = re.fullmatch(r"(\d+)\s*[-－—–]\s*(\d+)", arg)
            if match is None:
                raise TemplateError("folder_missing", no=_shorten_arg(arg))
            # Round 32（M8）：Python 3.11+ 对超长整数字符串直接抛 ValueError
            # （默认 4300 位上限）。玩家发一串超长数字就能让整个命令静默消失。
            try:
                folder_no, puzzle_no = int(match.group(1)), int(match.group(2))
            except ValueError as exc:
                raise TemplateError("folder_missing", no=_shorten_arg(arg)) from exc
        else:
            folder_no = state.selected_folder_no(self._bank)
            folder = self._bank.get_folder(folder_no) if folder_no > 0 else None
            if folder is None:
                raise TemplateError("folder_not_selected")
            if not folder.puzzles:
                raise TemplateError("puzzle_missing", no=1, folder_title=folder.title)
            count = len(folder.puzzles)
            puzzle_no = secrets.randbelow(count) + 1
        folder = self._bank.get_folder(folder_no)
        if folder is None:
            raise TemplateError("folder_missing", no=folder_no)
        puzzle = self._bank.get_puzzle(folder_no, puzzle_no)
        if puzzle is None:
            raise TemplateError("puzzle_missing", no=puzzle_no, folder_title=folder.title)
        # Round 22 评审 P1-01：选册 + 开局必须在同一事务内完成。
        # 原来分成 select_folder + start_game 两次 await，落盘让出事件循环时
        # 另一条 %开汤 会插进来，实测 50/50 次错配成「题册 2 / 题目 1」。
        # 批 B：同时绑定 puzzle_id——之后管理员增删题目导致编号重排，
        # 本局仍按 id 找回自己那道题，不会静默换成别的题。
        try:
            await self._sessions.begin_game(
                group_id, folder_no, puzzle_no, puzzle_id=puzzle.puzzle_id, source=folder,
            )
        except ValueError as exc:
            raise TemplateError("in_game_block") from exc
        return "start_game", {
            "folder_no": folder_no,
            "puzzle_no": puzzle_no,
            "folder_title": folder.title,
            "surface": self._surface_with_options(puzzle),
            "world_rules": f"（世界观备注：{folder.world_rules}）" if folder.world_rules else "",
        }

    async def _cmd_hint(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        puzzle = await self._require_puzzle(group_id, state)
        # 批 A #9：计数上限必须取「配置上限」与「本题实际条数」的较小值。
        # 旧实现先 reveal_hint(max_count=配置上限) 再判 used > len(hints)，于是
        # 提示条数少于上限的题（生成器常见：只给 2 条、上限 3）会出现「操作报
        # 已用尽、但 revealed_hints 已被推高」——实测连打 4 次 %提示 把计数从
        # 0 推到 3 而玩家一条也没多拿到；0 条提示的题更是连报三次"三条线索都给你了"。
        available = min(self._hint_limit, len(puzzle.hints))
        if available <= 0:
            raise TemplateError("hints_exhausted")
        try:
            used = await self._sessions.reveal_hint(group_id, max_count=available)
        except ValueError as exc:
            raise TemplateError("hints_exhausted") from exc
        return "hint_given", {"hint": puzzle.hints[used - 1], "used": used, "total": available}

    async def _cmd_guidance(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        puzzle = await self._require_puzzle(group_id, state)
        # 批 A #9：同 %提示，见 _cmd_hint 的说明。
        available = min(self._guidance_limit, len(puzzle.guidances))
        if available <= 0:
            raise TemplateError("guidances_exhausted")
        try:
            used = await self._sessions.reveal_guidance(group_id, max_count=available)
        except ValueError as exc:
            raise TemplateError("guidances_exhausted") from exc
        return "guidance_given", {"guidance": puzzle.guidances[used - 1], "used": used, "total": available}

    async def _cmd_current(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        puzzle = await self._require_puzzle(group_id, state)
        return "current", {"surface": self._surface_with_options(puzzle)}

    async def _cmd_progress(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        puzzle = await self._require_puzzle(group_id, state)
        total = len(puzzle.key_clues)
        threshold = self._bank.effective_clear_threshold(puzzle)
        return "progress", {
            "confirmed": len(state.confirmed_clues),
            "total_clues": total,
            "threshold": threshold,
        }

    async def _cmd_quit(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        if not state.in_game:
            raise TemplateError("not_in_game")
        await self._sessions.end_game(group_id)
        return "quit_done", {}

    async def _cmd_answer(self, group_id: str, state: GroupState, arg: str) -> tuple[str, dict[str, Any]]:
        puzzle = await self._require_puzzle(group_id, state)
        await self._sessions.end_game(group_id)
        clues = "\n".join(f"- {clue}" for clue in puzzle.key_clues) or "（本题未设关键线索）"
        return "answer_reveal", {"answer": puzzle.answer_text, "clues": clues}
