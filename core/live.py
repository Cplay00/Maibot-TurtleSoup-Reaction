"""真随机开汤的创作方向和本进程内的避重检查。"""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import time
import unicodedata
from collections import deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any
from weakref import ref

from .errors import TemplateError
from .llm_pipeline import LlmPipeline, PipelineError
from .state import GroupState, LiveRound, SessionStore
from .store import Folder, Puzzle, PuzzleBank

_AXES = {
    "突破口": ("动作顺序", "缺席的对象", "数量差异", "听觉或触觉", "空间边界", "称谓的含义", "物件的用途", "观察者的局限"),
    "动机": ("谁能从失败中获益", "谁要阻止一件好事", "什么代价只有当事人知道", "谁需要别人误会自己", "什么比眼前的损失更重要", "谁想让一切保持原状", "什么值得放弃一次机会", "谁最怕自己的愿望成真"),
    "叙事": ("先果后因", "两个视角交错", "重复中出现一次例外", "两个看似无关的结果", "倒计时", "前后态度反转", "一次未完成的交接", "逐步消失的痕迹"),
}


def _fingerprint(text: str) -> frozenset[int]:
    normalized = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())
    return frozenset(hash(normalized[i:i + 2]) for i in range(max(1, len(normalized) - 1)))


def _similar(a: frozenset[int], b: frozenset[int]) -> bool:
    return 2 * len(a & b) >= 0.65 * (len(a) + len(b))


@dataclass(frozen=True)
class _Signature:
    surface: frozenset[int]
    answer: frozenset[int]
    clues: frozenset[int]

    @classmethod
    def of(cls, puzzle: Puzzle) -> _Signature:
        return cls(_fingerprint(puzzle.surface), _fingerprint(puzzle.answer_text),
                   _fingerprint("。".join(sorted(puzzle.key_clues))))

    def matches(self, other: _Signature) -> bool:
        return (_similar(self.surface, other.surface) or _similar(self.answer, other.answer)
                or _similar(self.clues, other.clues))


class LiveDiversity:
    def __init__(self) -> None:
        self._directions: deque[dict[str, str]] = deque(maxlen=3)
        self._recent: deque[_Signature] = deque(maxlen=32)

    def inspiration(self) -> str:
        direction = {
            key: secrets.choice([s for s in values if all(s != old[key] for old in self._directions)])
            for key, values in _AXES.items()
        }
        self._directions.append(direction)
        return "、".join(f"{key}从「{value}」切入" for key, value in direction.items())

    def accept(self, puzzle: Puzzle, existing: Iterable[Puzzle]) -> bool:
        # 检查和登记之间不让出事件循环，避免两群同时开出雷同题。只保留散列，不留原文。
        signature = _Signature.of(puzzle)
        if any(signature.matches(old) for old in self._recent):
            return False
        if any(signature.matches(_Signature.of(old)) for old in existing):
            return False
        self._recent.append(signature)
        return True


class LiveGames:
    def __init__(self, bank: PuzzleBank, sessions: SessionStore, pipeline: LlmPipeline,
                 send: Callable[..., Awaitable[None]], logger: Any, *, enabled: bool,
                 record: Callable[[str, str], None] | None = None) -> None:
        self._record = record
        self._bank = bank
        self._sessions = sessions
        self._pipeline = pipeline
        self._send = send
        self._logger = logger
        self._pending: dict[str, asyncio.Task] = {}
        self._diversity = LiveDiversity()
        self.enabled = enabled

    def pending(self, group_id: str) -> bool:
        return group_id in self._pending

    def cancel(self, group_id: str) -> None:
        task = self._pending.pop(group_id, None)
        if task:
            task.cancel()

    def configure(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            for group_id in list(self._pending):
                self.cancel(group_id)

    @staticmethod
    def _theme_json(folder: Folder) -> str:
        return json.dumps({
            "题册": folder.title, "背景": folder.background, "世界规则": folder.world_rules,
            "旧题避重参考": [
                {"标题": p.title[:48], "汤面": p.surface[:150], "谜底": p.answer_text[:300]}
                for p in folder.puzzles[-5:]
            ],
        }, ensure_ascii=False)

    async def start(self, group_id: str, state: GroupState, message_id: Any = None) -> tuple[str, dict[str, Any]]:
        folder_no = state.selected_folder_no(self._bank)
        folder = self._bank.get_folder(folder_no)
        if folder is None or not state.matches_selection(folder):
            raise TemplateError("folder_not_selected")
        task = asyncio.current_task()
        assert task is not None
        if self.pending(group_id):
            raise TemplateError("live_wait")
        self._pending[group_id] = task
        theme = folder.model_copy(update={"puzzles": []})
        started = time.monotonic()
        stage = "write"
        attempt = 0

        async def reviewing() -> None:
            nonlocal stage
            stage = "audit"
            await self._send(group_id, message_id, "live_auditing", {})

        try:
            await self._send(group_id, message_id, "live_pending", {"folder_title": theme.title})
            async with asyncio.timeout(self._pipeline.live_round_timeout):
                for attempt in range(2):
                    stage = "write"
                    direction = self._diversity.inspiration()
                    try:
                        draft = await self._pipeline.generate_live_puzzle(self._theme_json(folder), direction, reviewing)
                        stage = "validate"
                        puzzle = self._bank.validate_puzzle_data(draft)
                        if not self._diversity.accept(puzzle, folder.puzzles):
                            raise PipelineError("duplicate")
                    except (PipelineError, ValueError) as exc:
                        if attempt or (isinstance(exc, PipelineError) and exc.kind in (
                            "empty", "live_timeout", "live_unavailable", "live_limited", "live_truncated",
                        )):
                            raise
                        await self._send(group_id, message_id, "live_retry", {})
                        continue
                    break
            if (not self.enabled or self._pending.get(group_id) is not task
                    or self._sessions.peek(group_id) is not state or self._bank.get_folder(folder_no) is not folder
                    or theme != folder.model_copy(update={"puzzles": []})):
                raise PipelineError("stale")
            puzzle.puzzle_id = self._bank.new_puzzle_id()
            live = LiveRound(puzzle, theme, ref(folder))
            await self._sessions.begin_game(group_id, folder_no, None, live=live)
            if self._record:
                self._record("live", "")
            return "live_start", {
                "folder_title": theme.title, "surface": puzzle.surface,
                "world_rules": f"（世界观备注：{theme.world_rules}）" if theme.world_rules else "",
            }
        except Exception as exc:  # noqa: BLE001 —— 隔离宿主异常，避免模型原文或汤底外泄
            reason = exc.kind if isinstance(exc, PipelineError) else type(exc).__name__
            if isinstance(exc, TimeoutError):
                reason = "live_timeout"
            self._logger.warning(
                "真随机开汤失败 group=%s stage=%s attempt=%d reason=%s elapsed=%.1fs",
                group_id, stage, attempt + 1, reason, time.monotonic() - started,
            )
            if self._record and reason != "stale":
                self._record("live", reason)
            return "live_failed", {"live_reason": reason}
        finally:
            if self._pending.get(group_id) is task:
                del self._pending[group_id]
