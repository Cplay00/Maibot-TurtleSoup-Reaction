"""每群游戏会话状态机：groups.json 持久化（group_id 主键 + stream_id 双写）与热重载恢复。

状态机（按群独立）：
    idle --%题册 <n>--> folder_selected --%开汤--> in_game --(通关)--> in_game(cleared)
    in_game --%答案 | %结束 | 超时--> idle（保留 folder_no 选择）
通关 = confirmed_clues ≥ clear_threshold；confirmed_clues 为单向锁存（只增不减）。

//// Round 22（并行判定）：两层锁 + 写合并
- `_lock`（内存临界区）：只包住「取状态 → 改字段 → 取快照所需版本号」，纯内存操作，
  微秒级；不同群的并发判定互不等待。
- `_write_lock`（磁盘写序）：全量落盘在内存锁【之外】执行，并做合并——若写入期间
  又有新变更，写完直接续写最新快照。20 个并发 touch 由「20 次串行 fsync」压成
  「1–2 次」，且每次都保证调用返回时自己的变更已落盘（不做延迟写、不掉数据）。
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import ReferenceType, ref

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from .storage import (
    atomic_write_json,
    finish_write,
    load_json_or_quarantine,
    normalize_safe_path,
)
from .store import Folder, Puzzle, PuzzleBank

_GROUPS_FORMAT_VERSION = 1


@dataclass(frozen=True)
class LiveRound:
    puzzle: Puzzle
    theme: Folder
    source: ReferenceType[Folder]  # 编号会重排，快照只保留原题册的弱引用


class GroupState(BaseModel):
    """单个 QQ 群的海龟汤会话状态。"""

    model_config = ConfigDict(extra="forbid")

    group_id: str = Field(description="QQ 群号（groups.json 的主键）")
    stream_id: str = Field(default="", description="聊天流 ID（双写：主键旁冗余字段）")
    folder_no: int | None = Field(default=None, description="当前所选文件夹序号（1 起，动态编号）")
    in_game: bool = Field(default=False, description="是否处于『游戏中』")
    puzzle_no: int | None = Field(default=None, description="当前题目序号（1 起，动态编号）")
    puzzle_id: str = Field(
        default="",
        description="当前题目的稳定 id（批 B）：对局绑定它，位置编号只用于展示；"
        "空串=升级前的旧对局，退回按编号解析",
    )
    ask_count: int = Field(default=0, description="本局已使用的提问次数（批 B：每局上限计数）")
    revealed_hints: int = Field(default=0, description="已放出提示条数")
    revealed_guidances: int = Field(default=0, description="已放出指引条数")
    confirmed_clues: list[int] = Field(
        default_factory=list,
        description="已确认关键线索下标（0 起，升序去重，单向锁存）",
    )
    cleared: bool = Field(default=False, description="本题是否已通关（通关后仍可继续答题）")
    last_activity: float = Field(default=0.0, description="最近一次 @bot 活动的 UNIX 时间戳")
    started_at: float | None = Field(default=None, description="本局开始时间戳")
    recent_qa: list[dict[str, Any]] = Field(
        default_factory=list,
        description="最近问答史（判定上下文；仅 {q, reaction} 枚举键，无模型自由文本），保尾截断",
    )
    _live: LiveRound | None = PrivateAttr(default=None)
    _selection: ReferenceType[Folder] | None = PrivateAttr(default=None)

    def matches_selection(self, folder: Folder) -> bool:
        return self._selection is None or self._selection() is folder

    def selected_folder_no(self, bank: PuzzleBank) -> int:
        if self.in_game and self.puzzle_id and not self._live:
            position = bank.locate_puzzle(self.puzzle_id)
            return position[0] if position else 0
        if self._selection is not None:
            return bank.folder_number(self._selection())
        return self.folder_no or 0

    @property
    def live(self) -> LiveRound | None:
        return self._live

    def resolve_puzzle(self, bank: PuzzleBank) -> tuple[Puzzle | None, str]:
        if self._live:
            return self._live.puzzle, ""
        return bank.resolve_active_puzzle(self.folder_no, self.puzzle_no, self.puzzle_id)

    def persisted(self) -> dict[str, Any]:
        if self._live:
            return self.model_dump(mode="json", include={"group_id", "stream_id", "folder_no"})
        return self.model_dump(mode="json", exclude={"recent_qa"})

    def finish(self) -> None:
        self.recent_qa = []
        if self._live:
            self._live = None
            self.puzzle_id = ""
            self.confirmed_clues = []
            self.revealed_hints = self.revealed_guidances = self.ask_count = 0
        self.in_game = False
        self.puzzle_no = None
        self.started_at = None
        self.cleared = False


class SessionStore:
    """groups.json 的内存视图 + 状态机迁移；每次迁移原子落盘，热重载后 load() 恢复。"""

    def __init__(self, path: Path | str) -> None:
        self._path = normalize_safe_path(path)
        self._groups: dict[str, GroupState] = {}
        self._stream_index: dict[str, str] = {}  # stream_id -> group_id
        self._lock = asyncio.Lock()  # 内存临界区（状态迁移 + 快照）
        self._write_lock = asyncio.Lock()  # 磁盘写序（与内存锁分离）
        self._version = 0  # 内存状态版本号（每次迁移 +1）
        self._persisted_version = 0  # 已确认落盘的版本号
        self._closed = False  # 实例已卸载（孤儿写线程不得再覆盖磁盘）

    def close(self) -> None:
        """标记实例关闭：此后一切落盘放弃（热重载时旧实例的孤儿写线程兜底）。"""
        self._closed = True
        for state in self._groups.values():
            if state.live:
                state.finish()

    # ── 装载与落盘 ────────────────────────────────────────────

    async def load(self) -> str:
        """从磁盘恢复全部群状态并重建 stream 索引（插件热重载恢复入口）。

        返回非空字符串 = 发生了容错（批 A #5：数据文件损坏已改名留档）。
        """
        async with self._lock:
            raw, note = load_json_or_quarantine(
                self._path, default={"version": _GROUPS_FORMAT_VERSION, "groups": {}}
            )
            groups_raw = (raw or {}).get("groups", {}) if isinstance(raw, dict) else {}
            groups: dict[str, GroupState] = {}
            skipped = 0
            for group_id, item in groups_raw.items():
                try:
                    state = GroupState.model_validate(item)
                    state.recent_qa = []
                    groups[str(group_id)] = state
                except ValidationError:
                    skipped += 1
            self._groups = groups
            self._rebuild_index()
            self._version = 0
            self._persisted_version = 0
            if skipped:
                extra = f"；跳过 {skipped} 个无法解析的群状态"
                note = (note + extra) if note else f"{self._path.name} 有 {skipped} 个群状态解析失败，已跳过"
            return note

    def _snapshot(self) -> dict[str, Any]:
        """内存状态快照（同步、无 await ⇒ 单线程事件循环内天然一致）。"""
        return {
            "version": _GROUPS_FORMAT_VERSION,
            "groups": {
                group_id: state.persisted() for group_id, state in self._groups.items()
            },
        }

    async def _commit(self, version: int) -> None:
        """保证「版本号 ≥ version」的状态已落盘；并发变更自动合并为尽量少的全量写。

        语义：调用返回时，自己这一笔变更【一定】已在磁盘上（不做延迟写）。
        合并只发生在「同一时间段内的多笔变更」——后来的写者发现前一个写者已经把
        更新的快照写完，就直接返回，不再重复一次 fsync。

        Round 22 评审 P2-01：卸载/热重载会取消任务，但取消只终止 `await`，
        **不会终止已经跑起来的线程**。若该线程随后才真正写盘，就会用旧快照覆盖
        新实例刚写好的 groups.json。这里给写入加 `_closed` 闸门：实例关闭后
        任何写入直接放弃（旧实例的孤儿线程不再碰磁盘）。
        """
        async with self._write_lock:
            while self._persisted_version < version:
                if self._closed:
                    return
                target = self._version
                payload = self._snapshot()
                # 序列化 + fsync + 回读校验全部在事件循环之外（实测 2.4–2.8 ms/次，
                # 原来直接阻塞事件循环，多群并发时会把判定请求的收发一起拖慢）。
                writer = asyncio.get_running_loop().run_in_executor(None, self._write_if_current, target, payload)
                if await finish_write(writer):
                    self._persisted_version = target

    def _write_if_current(self, target_version: int, payload: dict[str, Any]) -> bool:
        """过期快照交给提交循环合并重试，只有实际写入后才能确认版本。"""
        if self._closed or target_version < self._version:
            return False
        atomic_write_json(self._path, payload)
        return True

    def _rebuild_index(self) -> None:
        self._stream_index = {
            state.stream_id: group_id
            for group_id, state in self._groups.items()
            if state.stream_id
        }

    # ── 索引与查询 ────────────────────────────────────────────

    def group_ids(self) -> list[str]:
        return sorted(self._groups)

    def peek(self, group_id: str) -> GroupState | None:
        """同步内存读（闸门热路径专用）：不创建、不落盘、不加锁。"""
        return self._groups.get(group_id)

    async def get_or_create(self, group_id: str, stream_id: str = "") -> GroupState:
        """取群状态；不存在则创建（含 stream_id 重指向：聊天流重建后同群号新流）。

        本方法必须同步维护 stream 索引——索引只在 load() 时全量重建，
        运行期的一切变更都要在此处落索引，否则 get_by_stream 查不到。
        """
        async with self._lock:
            state = self._groups.get(group_id)
            changed = False
            if state is None:
                state = GroupState(group_id=group_id, stream_id=stream_id)
                self._groups[group_id] = state
                self._repoint_index(group_id, "", state.stream_id)
                changed = True
            elif stream_id and state.stream_id != stream_id:
                previous_stream = state.stream_id
                state.stream_id = stream_id
                self._repoint_index(group_id, previous_stream, stream_id)
                changed = True
            if not changed:
                return state
            self._version += 1
            version = self._version
        await self._commit(version)
        return state

    def _repoint_index(self, group_id: str, old_stream: str, new_stream: str) -> None:
        if old_stream and self._stream_index.get(old_stream) == group_id:
            del self._stream_index[old_stream]
        if new_stream:
            self._stream_index[new_stream] = group_id

    async def get_by_stream(self, stream_id: str) -> GroupState | None:
        """按聊天流反查群状态（闸门热路径：不出结果时不创建、不落盘）。"""
        async with self._lock:
            group_id = self._stream_index.get(stream_id)
            if group_id is None:
                return None
            return self._groups.get(group_id)

    def _require(self, group_id: str) -> GroupState:
        state = self._groups.get(group_id)
        if state is None:
            raise KeyError(f"群状态不存在（应先 get_or_create）: {group_id}")
        return state

    async def _mutate(self, group_id: str, mutate) -> GroupState:
        async with self._lock:
            state = self._require(group_id)
            mutate(state)
            if state.live:
                return state.model_copy(deep=True)
            self._version += 1
            version = self._version
            # Round 22 评审 P1-02：返回深拷贝快照，而不是活对象。
            # 原实现把活对象交给调用方，调用方在 `await _commit` 之后读
            # `state.revealed_hints` 时，另一个协程可能已再次自增——实测并发
            # 两次 %提示 都读到 2，导致「h1 从未展示 + 两人拿到同一条提示」。
            snapshot = state.model_copy(deep=True)
        await self._commit(version)
        return snapshot

    # ── 状态机迁移（每步原子落盘）──────────────────────────────

    async def select_folder(self, group_id: str, folder_no: int, *, source: Folder | None = None) -> GroupState:
        """%题册 <n>：记录所选文件夹（可在任意非游戏中状态执行）。"""

        def apply(state: GroupState) -> None:
            if state.in_game:
                raise ValueError("游戏中不可切换文件夹，请先 %结束 或 %答案")
            state.folder_no = folder_no
            state._selection = ref(source) if source else None

        return await self._mutate(group_id, apply)

    async def start_game(self, group_id: str, puzzle_no: int, *, now: float | None = None,
                         puzzle_id: str = "") -> GroupState:
        """%开汤：进入『游戏中』，重置本题全部进度字段。"""
        timestamp = now if now is not None else time.time()

        def apply(state: GroupState) -> None:
            if state.in_game:
                raise ValueError("已处于游戏中")
            state.in_game = True
            state.puzzle_no = puzzle_no
            state.puzzle_id = puzzle_id
            state.ask_count = 0
            state.revealed_hints = 0
            state.revealed_guidances = 0
            state.confirmed_clues = []
            state.cleared = False
            # 跨局隔离（批 A #4）：上一题的问答史绝不能被带进新题。
            # 旧实现漏了这一步，实测新题判定上下文里仍留着上一题的玩家原话
            # （可能含上一题汤底），且会锚定模型对本题的首判。
            state.recent_qa = []
            state.started_at = timestamp
            state.last_activity = timestamp

        return await self._mutate(group_id, apply)

    async def begin_game(self, group_id: str, folder_no: int, puzzle_no: int | None,
                         *, now: float | None = None, puzzle_id: str = "",
                         live: LiveRound | None = None, source: Folder | None = None) -> GroupState:
        """%开汤 的原子版本：选册 + 开局 + 重置进度在**同一事务**内完成。

        Round 22 评审 P1-01：原 `%开汤` 是 `select_folder` + `start_game` 两次
        独立事务，两次 await 之间会因落盘让出事件循环——实测 50/50 次并发
        `%开汤 1-1` 与 `%开汤 2-2` 交错后，状态变成「题册 2 / 题目 1」这种跨局
        错配：播报的是 A 题汤面，判定与 %答案 却用 B 题汤底（剧透级错误）。

        批 B：额外绑定 `puzzle_id`（稳定身份）。管理员之后增删题目导致编号重排时，
        对局仍按 id 找回自己那道题，不会静默换成别的题。
        """
        timestamp = now if now is not None else time.time()

        def apply(state: GroupState) -> None:
            if state.in_game:
                raise ValueError("已处于游戏中")
            if live and (self._closed or state.folder_no != folder_no):
                raise ValueError("生成期间题册选择已改变")
            state._live = live
            state._selection = live.source if live else (ref(source) if source else None)
            state.folder_no = folder_no
            state.in_game = True
            state.puzzle_no = puzzle_no
            state.puzzle_id = live.puzzle.puzzle_id if live else puzzle_id
            state.ask_count = 0
            state.revealed_hints = 0
            state.revealed_guidances = 0
            state.confirmed_clues = []
            state.cleared = False
            # 跨局隔离（批 A #4）：见 start_game 同一处说明。
            state.recent_qa = []
            state.started_at = timestamp
            state.last_activity = timestamp

        return await self._mutate(group_id, apply)

    # ── 批 B：每局提问额度 ────────────────────────────────────

    @staticmethod
    def question_quota_exhausted(state: GroupState, limit: int) -> bool:
        """是否已达到本局提问上限；`limit <= 0` 表示无限制（永不耗尽）。

        纯函数、无 await：闸门热路径与判定入口都能直接调用，不必进锁。
        语义是"上限"不是"剩余额度"——`ask_count` 在 commit_judgment 里递增，
        所以这里判 `>=`（第 limit+1 问被拒，前 limit 问都放行）。
        """
        if limit <= 0:
            return False
        return int(state.ask_count or 0) >= limit

    async def touch(self, group_id: str, *, now: float | None = None,
                    epoch_started_at: float | None = None) -> GroupState:
        """按玩家操作时间续期，旧局或乱序任务不能改写新时间。"""
        timestamp = now if now is not None else time.time()

        def apply(state: GroupState) -> None:
            if epoch_started_at is None:
                state.last_activity = timestamp
            elif state.in_game and state.started_at == epoch_started_at:
                state.last_activity = max(timestamp, state.last_activity)

        return await self._mutate(group_id, apply)

    async def append_qa(self, group_id: str, entry: dict[str, Any], *, max_recent: int) -> None:
        """追加一条问答史（保尾截断）；entry 仅允许 {q, reaction} 枚举键（P0：无模型自由文本）。"""
        allowed = {"q", "reaction"}
        unknown = set(entry) - allowed
        if unknown:
            raise ValueError(f"问答史字段不在白名单内: {sorted(unknown)}")
        # Round 22 评审 P2-05：max_recent <= 0 时 `[-0:]` 等于 `[0:]`（整表保留），
        # 会让 groups.json 与判定 prompt 无界增长。0 的语义是「不保留历史」。
        keep = max(0, int(max_recent))

        def apply(state: GroupState) -> None:
            merged = list(state.recent_qa) + [dict(entry)]
            state.recent_qa = merged[-keep:] if keep > 0 else []

        await self._mutate(group_id, apply)

    async def reveal_hint(self, group_id: str, *, max_count: int) -> int:
        """%提示：放出一条关键线索；返回新计数（超出上限抛错）。"""
        # Round 22 评审 P1-02：计数必须在锁内取得并返回（见 _mutate_with_result），
        # 不能在 await 之后从状态对象上读——并发时会被别的协程再自增。
        def apply(state: GroupState) -> int:
            if not state.in_game:
                raise ValueError("未处于游戏中")
            if state.revealed_hints >= max_count:
                raise ValueError("提示已全部放出")
            state.revealed_hints += 1
            return state.revealed_hints

        return await self._mutate_with_result(group_id, apply)

    async def reveal_guidance(self, group_id: str, *, max_count: int) -> int:
        """%指引：放出一条推理目标；返回新计数。"""

        def apply(state: GroupState) -> int:
            if not state.in_game:
                raise ValueError("未处于游戏中")
            if state.revealed_guidances >= max_count:
                raise ValueError("指引已全部放出")
            state.revealed_guidances += 1
            return state.revealed_guidances

        return await self._mutate_with_result(group_id, apply)

    async def confirm_clue(self, group_id: str, clue_index: int) -> bool:
        """单向锁存一条关键线索；返回是否为新确认（False=此前已确认）。"""
        newly_confirmed = await self.confirm_clues(group_id, [clue_index])
        return len(newly_confirmed) > 0

    async def confirm_clues(self, group_id: str, clue_indices: list[int]) -> list[int]:
        """批量单向锁存；在单次锁事务内返回本次新确认的下标（升序，幂等精确）。"""

        def apply(state: GroupState) -> list[int]:
            previous = set(state.confirmed_clues)
            merged = sorted(previous | set(clue_indices))
            state.confirmed_clues = merged
            return sorted(set(clue_indices) - previous)

        return await self._mutate_with_result(group_id, apply)

    async def mark_cleared(self, group_id: str) -> bool:
        """通关标记（仅首次跃迁返回 True，供只播报一次的语义）。"""

        def apply(state: GroupState) -> bool:
            if state.cleared:
                return False
            state.cleared = True
            return True

        return await self._mutate_with_result(group_id, apply)

    async def end_game(self, group_id: str) -> GroupState:
        """%答案 | %结束 | 超时：退出『游戏中』，保留文件夹选择。

        故意保留 confirmed_clues / revealed_hints / revealed_guidances
        （推理进度不复位，供 ts_groups 快照与复局参考）；cleared 归零——
        「通关」只描述进行中的一局。
        """

        def apply(state: GroupState) -> None:
            state.finish()

        return await self._mutate(group_id, apply)

    async def finish_if_epoch(
        self,
        group_id: str,
        *,
        epoch_puzzle_no: int | None,
        epoch_started_at: float | None,
        idle_cutoff: float | None = None,
    ) -> bool:
        """按 epoch 原子结束本局；返回是否真的由本次调用完成迁移。

        Round 22 评审 P1-03：选择型答对路径原来无条件 `end_game`。
        - 旧局作答（判定期间已 %结束 + %开汤）会把**新局**结束掉并公布旧汤底；
        - 两名玩家同时答对会各自公布一次答案。
        现在同锁内校验 epoch：只有当前仍是那一局时才迁移，且只返回一次 True。
        """
        def apply(state: GroupState) -> bool:
            if (not state.in_game or state.puzzle_no != epoch_puzzle_no
                    or state.started_at != epoch_started_at
                    or (idle_cutoff is not None and state.last_activity > idle_cutoff)):
                return False
            state.finish()
            return True

        return await self._mutate_with_result(group_id, apply)

    async def reset(self, group_id: str) -> GroupState:
        """ts_group_reset：整组状态复位到初始（保留群条目与 stream_id）。"""
        async with self._lock:
            previous = self._require(group_id)
            fresh = GroupState(group_id=group_id, stream_id=previous.stream_id)
            self._groups[group_id] = fresh
            self._repoint_index(group_id, previous.stream_id, fresh.stream_id)
            self._version += 1
            version = self._version
        await self._commit(version)
        return fresh

    # ── Round 22：并行判定支持 ────────────────────────────────

    async def snapshot(self, group_id: str) -> GroupState | None:
        """取一份深拷贝快照供判定使用（不持锁跑网络）。

        判定是 I/O 密集的（一次 Jev 调用 1–2 s），绝不能在持锁期间占着状态；
        用快照送模型 + 提交时校验 epoch，既保证同群多问并行，也保证不会把
        上一局的结果写进新一局。
        """
        async with self._lock:
            state = self._groups.get(group_id)
            return state.model_copy(deep=True) if state is not None else None

    async def commit_judgment(
        self,
        group_id: str,
        *,
        epoch_puzzle_no: int | None,
        epoch_started_at: float | None,
        newly_confirmed: list[int],
        qa_entry: dict[str, Any],
        max_recent: int,
        clear_threshold: int,
        now: float | None = None,
    ) -> dict[str, Any]:
        """一次判定回合的全部状态副作用，在【单个事务 + 单次落盘】内提交。

        原实现是 5 次独立写（touch → confirm_clues → mark_cleared → append_qa →
        touch），每次全量序列化 + fsync；判定并发时这些写会彼此排队。合并后
        一次判定只写一次盘。

        epoch 校验：判定期间该群可能已 %结束、%开汤换题或被 reset——此时本条
        判定的结论属于旧局，**只丢弃副作用**（不锁存线索、不记问答、不标通关），
        返回 stale=True 让调用方跳过播报。表情回应仍可照常贴（它绑定的是那条消息）。

        返回 {stale, newly_confirmed, cleared, confirmed_count}。
        """
        # Round 22 评审 P2-02：白名单校验必须在任何内存改动之前。
        # 原实现先写 confirmed_clues/cleared 再校验 qa_entry，非法输入会留下
        # 「半提交」内存状态（未递增版本、未落盘，但下一次 touch 会把它写进磁盘）——
        # P0 白名单就不再是零残留防线了。
        allowed = {"q", "reaction"}
        unknown = set(qa_entry) - allowed
        if unknown:
            raise ValueError(f"问答史字段不在白名单内: {sorted(unknown)}")
        keep = max(0, int(max_recent))
        async with self._lock:
            state = self._require(group_id)
            if (state.puzzle_no != epoch_puzzle_no
                    or state.started_at != epoch_started_at
                    or not state.in_game):
                return {"stale": True, "newly_confirmed": [], "cleared": False,
                        "confirmed_count": len(state.confirmed_clues)}
            previous = set(state.confirmed_clues)
            state.confirmed_clues = sorted(previous | set(newly_confirmed))
            fresh = sorted(set(newly_confirmed) - previous)
            cleared_now = False
            if state.confirmed_clues and len(state.confirmed_clues) >= clear_threshold and not state.cleared:
                state.cleared = True
                cleared_now = True
            merged = list(state.recent_qa) + [dict(qa_entry)]
            state.recent_qa = merged[-keep:] if keep > 0 else []
            # 批 B：提问计数并入同一事务（不额外写盘）。只在 stale=False 时递增，
            # 旧局判定不得消耗新局的提问额度。
            state.ask_count += 1
            # 未提供玩家操作时间时沿用入站时间，模型完成不续期。
            if now is not None:
                state.last_activity = max(state.last_activity, now)
            version = None
            if not state.live:
                self._version += 1
                version = self._version
            confirmed_count = len(state.confirmed_clues)
            ask_count = state.ask_count
        if version is not None:
            await self._commit(version)
        return {"stale": False, "newly_confirmed": fresh, "cleared": cleared_now,
                "confirmed_count": confirmed_count, "ask_count": ask_count}

    # ── 事务内取值变体 ────────────────────────────────────────

    async def _mutate_with_result(self, group_id: str, mutate):
        async with self._lock:
            state = self._require(group_id)
            result = mutate(state)
            if state.live:
                return result
            self._version += 1
            version = self._version
        await self._commit(version)
        return result
