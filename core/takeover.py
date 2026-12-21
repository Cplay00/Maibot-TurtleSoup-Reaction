"""闸门分诊：chat.receive.before_process 的全部分诊决策。

Hook 装饰器在 plugin.py 上（组件收集基于实例方法），本模块只承载决策逻辑：
- 非群聊 → continue；非游戏群非 @bot → continue（交还 MaiBot 正常流程）
- @bot 且匹配指令 → 任意状态截获后台执行（%题册 %开汤 本就是 idle 态指令）
- 未 @ 但文本为纯斜杠指令 → 同权截获执行（真机证据 A：放行会被 MaiBot
  人设 LLM 接走冒充主持人；COMMAND_PATTERN 锚定开头 + 命中指令名，
  正文提及 "%指令" 的闲聊不受影响）
- @bot 非指令 → 仅游戏中截获（判定；G2 为占位模板，G3 注入真实判定回调）
- 游戏中非 @bot → takeover_mode=full 时 abort（bot 静音）/ only_at 时 continue
- is_notify 系统通知 → 游戏群 abort，其余 continue
- 限流仅作用于判定路径（指令不消耗判定调用）；任务经 spawn 回调投递
  （plugin 层持引用 + 上限），超限回忙碌模板。
本模块不产出玩家可见文案——一律经 PersonaTexts 模板渲染。
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Awaitable, Callable, Coroutine
from dataclasses import dataclass
from inspect import CORO_CLOSED, getcoroutinestate
from typing import Any
from weakref import WeakKeyDictionary

from maibot_sdk import HookResult

from .commands import CommandRouter, TemplateError
from .constants import COMMAND_PATTERN
from .state import SessionStore
from .texts import PersonaTexts

_RoundKey = tuple[str, str, float | None]


@dataclass
class _QuestionQuota:
    game: _RoundKey
    admitted: int


def is_qq_event(event: dict[str, Any]) -> bool:
    platform = str(event.get("platform") or "").strip().lower()
    return platform in ("", "qq")


def command_word(text: str) -> str:
    """取指令词本身（去掉起手符号与参数），供采样日志标注 `command` 字段。

    解析失败返回空串——采样是旁路，不因文本怪而抛错。
    """
    match = re.match(COMMAND_PATTERN, str(text or "").strip())
    return match.group(1) if match else ""


class TakeoverGate:
    """消息分诊台。

    spawn(coro) -> bool：后台任务投递（plugin 层持引用与上限），False=已满。
    spawn_judge(coro) -> bool：判定专用投递（独立额度，不被生成任务挤占）；缺省回落 spawn。
    resolve_stream(group_id) -> str：聊天流解析（ctx.chat.get_stream_by_group_id），
    供首次接触的群补齐 stream_id（热路径不做 RPC）。
    judge：G3 注入的判定回调 async (group_id, user_id, text, message_id)；None=占位模板。
    sample：Round 25 注入的玩家消息采集回调
        async (group_id, user_id, nickname, text, kind, in_game, command)；None=不采集。
        只在**后台任务体内** await（hook 热路径禁止磁盘 IO，COOP §2.9）。
    """

    def __init__(
        self,
        sessions: SessionStore,
        router: CommandRouter,
        texts: PersonaTexts,
        portal,
        *,
        cooldown_sec: float,
        spawn: Callable[[Any], bool],
        resolve_stream: Callable[[str], Awaitable[str]],
        expire_idle: Callable[[str, float], Awaitable[bool]] | None = None,
        judge: Callable[..., Awaitable[None]] | None = None,
        spawn_judge: Callable[[Any], bool] | None = None,
        spawn_live: Callable[[Any], bool] | None = None,
        sample: Callable[..., Awaitable[None]] | None = None,
        takeover_mode: str = "full",
        reply_mode: str = "auto",
        max_questions_per_game: int = 0,
        logger=None,
    ) -> None:
        self._sessions = sessions
        self._router = router
        self._texts = texts
        self._portal = portal
        self._cooldown_sec = cooldown_sec
        self._spawn = spawn
        self._spawn_judge = spawn_judge or spawn
        self._spawn_live = spawn_live
        self._resolve_stream = resolve_stream
        self._expire_idle = expire_idle
        self._judge = judge
        self._sample = sample
        self._takeover_mode = takeover_mode
        self._reply_mode = reply_mode
        # 批 B：每局提问上限（0 = 无限制）
        self._max_questions = max(0, int(max_questions_per_game))
        self._log = logger
        self._cooldown: dict[tuple[str, str], float] = {}
        # 投递器只返回 bool。弱引用跟随协程生命周期，首次执行前取消也无需依赖 finally。
        self._pending_questions: WeakKeyDictionary[Coroutine[Any, Any, None], _QuestionQuota] = WeakKeyDictionary()

    def configure(self, *, takeover_mode: str, reply_mode: str, cooldown_sec: float | None = None,
                  max_questions_per_game: int | None = None) -> None:
        """配置热更新入口。

        批 A #8：`cooldown_sec` 原先只在 `__init__` 读一次，`on_config_update`
        调 configure 又不带它 ⇒ 管理员改 `[game].user_cooldown_sec` 后**永不生效**，
        必须重启插件。这里补上（缺省 None = 保持不变，兼容旧调用）。
        批 B：`max_questions_per_game` 同理由此下推；改上限对**进行中的局**立即生效
        （额度是读配置的，不写死进状态）。
        """
        self._takeover_mode = takeover_mode
        self._reply_mode = reply_mode
        if max_questions_per_game is not None:
            self._max_questions = max(0, int(max_questions_per_game))
        if cooldown_sec is not None:
            self._cooldown_sec = max(0.0, float(cooldown_sec))
            # 缩短冷却时清掉过期条目，避免旧时间戳继续压制玩家（同时也 prune 内存）
            now = time.time()
            if self._cooldown_sec <= 0:
                self._cooldown.clear()
            else:
                self._prune_cooldown(now)

    def _prune_cooldown(self, now: float | None = None) -> None:
        """清理已过冷却期的条目（批 A #8 附带：该字典原先只增不减）。

        长期运行下每个 (群, 用户) 都会留一条永不删除的记录；prune 由巡检任务
        周期调用，成本与群内活跃人数同阶。
        """
        timestamp = now if now is not None else time.time()
        window = self._cooldown_sec
        stale = [key for key, last in self._cooldown.items() if timestamp - last >= window]
        for key in stale:
            self._cooldown.pop(key, None)

    def forget_group(self, group_id: str) -> None:
        """群状态被复位/结束时清掉该群全部冷却记录（批 A #1 巡检与 %结束 共用）。"""
        for key in [k for k in self._cooldown if k[0] == group_id]:
            self._cooldown.pop(key, None)

    # ── MessageDict 提取 ──────────────────────────────────────

    @staticmethod
    def extract_self_id(message: dict[str, Any]) -> str:
        """self_id 双读取：统一适配器在顶层 account_id，基线在 additional_config.self_id。"""
        top = str(message.get("account_id") or "").strip()
        if top:
            return top
        additional = (message.get("message_info") or {}).get("additional_config") or {}
        return str(additional.get("self_id") or "").strip()

    @staticmethod
    def extract_group_id(message: dict[str, Any]) -> str | None:
        info = message.get("message_info") or {}
        group = info.get("group_info") or {}
        group_id = str(group.get("group_id") or "").strip()
        if not group_id:
            additional = info.get("additional_config") or {}
            group_id = str(additional.get("platform_io_target_group_id") or "").strip()
        return group_id or None

    @staticmethod
    def extract_user_id(message: dict[str, Any]) -> str:
        info = message.get("message_info") or {}
        user = info.get("user_info") or {}
        return str(user.get("user_id") or "").strip()

    @staticmethod
    def extract_nickname(message: dict[str, Any]) -> str:
        """玩家昵称（Round 25 样本采集用；仅作人工回看线索，不参与任何判定）。

        宿主不同适配器字段名不一致，按 cardname → nickname → 空 依次取；
        全部缺失时返回空串（采集照样工作，只是少一列线索）。
        """
        info = message.get("message_info") or {}
        user = info.get("user_info") or {}
        for key in ("user_cardname", "user_nickname", "nickname", "card"):
            value = str(user.get(key) or "").strip()
            if value:
                return value
        return ""

    @staticmethod
    def extract_text(message: dict[str, Any]) -> str:
        """raw_message 中 text 段拼接（at 段天然跳过）；无段则回退 plain_text 去首 @。"""
        raw = message.get("raw_message")
        pieces: list[str] = []
        if isinstance(raw, list):
            for segment in raw:
                if isinstance(segment, dict) and segment.get("type") == "text":
                    data = segment.get("data")
                    if isinstance(data, str):
                        pieces.append(data)
                    elif isinstance(data, dict):
                        pieces.append(str(data.get("text") or ""))
        text = "".join(pieces).strip()
        if text:
            return text
        plain = str(message.get("processed_plain_text") or "")
        return re.sub(r"^@\S+\s*", "", plain).strip()

    def _at_targets_self(self, message: dict[str, Any], self_id: str) -> bool:
        if message.get("is_at") or message.get("is_mentioned"):
            return True
        raw = message.get("raw_message")
        if not isinstance(raw, list) or not self_id:
            return False
        for segment in raw:
            if isinstance(segment, dict) and segment.get("type") == "at":
                target = str((segment.get("data") or {}).get("target_user_id") or "").strip()
                if target and target == self_id:
                    return True
        return False

    def _question_quota(self, game: _RoundKey, committed: int) -> _QuestionQuota:
        current = None
        pending = 0
        for job, quota in self._pending_questions.items():
            if quota.game == game and getcoroutinestate(job) != CORO_CLOSED:
                current = quota
                pending += 1
        if current is None:
            return _QuestionQuota(game, committed)
        # 提交后仍可能在贴表情，不能把同一次受理再加一遍。未提交就退出的任务
        # 则用「已提交 + 仍在途」收回名额，乱序完成也不会放走另一个在途名额。
        current.admitted = max(committed, min(current.admitted, committed + pending))
        return current

    # ── 分诊主流程（热路径：仅内存，无 IO）──────────────────────

    async def triage(self, message: Any = None, **kwargs: Any) -> HookResult:
        if not isinstance(message, dict) or not is_qq_event(message):
            return {"action": "continue"}
        group_id = self.extract_group_id(message)
        if group_id is None:
            return {"action": "continue"}  # 私聊等不在本插件职责内
        state = self._sessions.peek(group_id)  # O(1) 内存读
        in_game = bool(state and state.in_game)
        if message.get("is_notify"):
            return {"action": "abort" if in_game else "continue"}

        self_id = self.extract_self_id(message)
        at_bot = self._at_targets_self(message, self_id)
        text = self.extract_text(message)
        message_id = message.get("message_id")
        stream_id = str(message.get("session_id") or "").strip()

        if at_bot and text:
            if self._router.is_command(text):
                return self._dispatch_command(message, group_id, message_id, text)
            if in_game:
                # in_game 由 bool(state and state.in_game) 得出 ⇒ 这里 state 必非 None
                # （显式断言只为收窄类型给 mypy 看，不改变任何运行期语义）。
                assert state is not None
                user_id = self.extract_user_id(message)
                epoch = (state.puzzle_id, state.started_at)
                quota = self._question_quota((group_id, *epoch), state.ask_count)
                if self._max_questions and quota.admitted >= self._max_questions:
                    self._spawn_quiet(self._send_key(
                        group_id, message_id, "question_quota_exhausted",
                        {"limit": int(self._max_questions)}, stream_id=stream_id,
                    ))
                    return {"action": "abort"}
                remaining = self._cooldown_remaining(group_id, user_id)
                if remaining > 0:
                    self._spawn_quiet(self._send_key(
                        group_id, message_id, "cooldown_wait", {"seconds": math.ceil(remaining)}, stream_id=stream_id,
                    ))
                    return {"action": "abort"}
                job = self._run_judge(
                    group_id, user_id, text, message_id,
                    nickname=self.extract_nickname(message), epoch=epoch,
                    stream_id=stream_id, received_at=time.time(),
                )
                # 检查和预占之间不让出事件循环；无限制时也跟踪，以支持局中热改上限。
                quota.admitted += 1
                self._pending_questions[job] = quota
                accepted = False
                try:
                    accepted = self._spawn_judge(job)
                except RuntimeError as exc:
                    if self._log is not None:
                        self._log.warning("判定投递失败：%s", type(exc).__name__)
                finally:
                    if not accepted:
                        quota.admitted -= 1
                        self._pending_questions.pop(job, None)
                        job.close()
                if accepted:
                    self._mark_cooldown(group_id, user_id)
                else:
                    self._spawn_quiet(self._send_key(group_id, message_id, "busy", {}, stream_id=stream_id))
                return {"action": "abort"}
            return {"action": "continue"}  # 非游戏群 @bot 闲聊交还 MaiBot

        if at_bot and not text and in_game:
            spawn_ok = self._spawn(self._send_key(group_id, message_id, "media_only", {}, stream_id=stream_id))
            if not spawn_ok:
                pass  # 任务满时不再追加发送，直接拦截
            return {"action": "abort"}

        # 未 @ 的纯斜杠指令（真机证据 A，2026-11-08）：与 @ 指令同权截获执行，
        # 绝不放给 MaiBot 人设 LLM（放行 = LLM 冒充主持人乱答）。COMMAND_PATTERN
        # 锚定开头且须命中 10 指令名——正文提及 "%指令" 的闲聊不受影响；
        # 游戏中未 @ 的 %提示 等也由此不再被 full 模式静默丢弃。
        if text and self._router.is_command(text):
            return self._dispatch_command(message, group_id, message_id, text)

        if in_game and str(self._takeover_mode) == "full":
            return {"action": "abort"}
        return {"action": "continue"}

    def _dispatch_command(self, message: dict[str, Any], group_id: str, message_id: Any, text: str) -> HookResult:
        """现场出题使用生成额度，普通命令不必等模型返回。"""
        user_id = self.extract_user_id(message)
        spawn = self._spawn
        if self._spawn_live and self._router.parse(text) == ("start", "真随机"):
            spawn = self._spawn_live
        elif self._router.is_live_cancel(group_id, text):
            spawn = self._spawn_judge
        stream_id = str(message.get("session_id") or "").strip()
        spawn_ok = spawn(self._run_command(
            group_id, user_id, message_id, text, nickname=self.extract_nickname(message),
            stream_id=stream_id, received_at=time.time(),
        ))
        if not spawn_ok:
            self._spawn_quiet(self._send_key(group_id, message_id, "busy", {}, stream_id=stream_id))
        return {"action": "abort"}

    # ── 冷却（仅判定路径）──────────────────────────────────────

    def _spawn_quiet(self, coro) -> None:
        """COOP §2.9 Hook 热路径禁令：分诊体内禁止 await 网络 IO。

        提示类发送一律经 spawn 投递；投递被拒（任务满）时关闭协程并
        静默放弃提示——abort 语义不受影响，宁可提示丢失也绝不让 hook
        超时/抛错把接管变成 fail-open（SKIP 策略下宿主会按 continue 放行）。
        """
        if not self._spawn(coro):
            coro.close()

    def _cooldown_remaining(self, group_id: str, user_id: str, now: float | None = None) -> float:
        timestamp = now if now is not None else time.time()
        last = self._cooldown.get((group_id, user_id), 0.0)
        return max(0.0, self._cooldown_sec - (timestamp - last))

    def _mark_cooldown(self, group_id: str, user_id: str, now: float | None = None) -> None:
        timestamp = now if now is not None else time.time()
        self._cooldown[(group_id, user_id)] = timestamp

    # ── 后台任务体 ────────────────────────────────────────────

    async def _send_key(self, group_id: str, message_id: Any, key: str, variables: dict[str, Any],
                        *, stream_id: str = "") -> bool:
        state = await self._ensure_state(group_id, stream_id)
        text = self._texts.render(key, **variables)
        result = await self._portal.send_reply(
            state.stream_id, text, message_id, group_id=group_id, mode=self._reply_mode,
        )
        return isinstance(result, dict) and result.get("ok") is True

    async def _ensure_state(self, group_id: str, stream_id: str = ""):
        """以宿主入站会话为准，修复缓存中的旧账号或旧作用域。"""
        state = await self._sessions.get_or_create(group_id, stream_id=stream_id)
        if not state.stream_id:
            stream_id = await self._resolve_stream(group_id)
            if stream_id:
                state = await self._sessions.get_or_create(group_id, stream_id=stream_id)
        return state

    async def _run_command(self, group_id: str, user_id: str, message_id: Any, text: str,
                           *, nickname: str = "", stream_id: str = "", received_at: float | None = None) -> None:
        at = time.time() if received_at is None else received_at
        state = await self._ensure_state(group_id, stream_id)
        if self._expire_idle and await self._expire_idle(group_id, at) and command_word(text) != "开汤":
            return
        started = state.started_at
        if started is not None and started > at:
            return
        if not state.live:
            await self._sample_message(group_id, user_id, nickname, text, kind="cmd",
                                       in_game=state.in_game, command=command_word(text))
        if state is not self._sessions.peek(group_id) or state.started_at != started:
            return
        try:
            key, variables = await self._router.handle(
                group_id, user_id, text, state=state, message_id=message_id, received_at=at,
            )
        except TemplateError as exc:
            key, variables = exc.key, exc.variables
        if key not in ("start_game", "live_start"):
            await self._send_key(group_id, message_id, key, variables)
            return
        puzzle_no, started_at = state.puzzle_no, state.started_at
        delivered = released = False
        try:
            delivered = await self._send_key(group_id, message_id, key, variables)
        except (OSError, RuntimeError, TemplateError, ValueError) as exc:
            if self._log is not None:
                self._log.warning("开局汤面发送异常：%s", type(exc).__name__)
        finally:
            # 门户已完成发送降级。未确认时不重发，取消也只回滚发送前的那一局。
            if not delivered:
                released = await self._sessions.finish_if_epoch(
                    group_id, epoch_puzzle_no=puzzle_no, epoch_started_at=started_at,
                )
        if released and key == "live_start":
            await self._send_key(group_id, message_id, "live_failed", {})

    async def _run_judge(self, group_id: str, user_id: str, text: str, message_id: Any,
                         *, nickname: str = "", epoch: tuple[str, float | None] | None = None,
                         stream_id: str = "", received_at: float | None = None) -> None:
        at = time.time() if received_at is None else received_at
        state = await self._ensure_state(group_id, stream_id)
        if not state.in_game or (epoch and (state.puzzle_id, state.started_at) != epoch):
            return
        if self._expire_idle and await self._expire_idle(group_id, at):
            return
        epoch = epoch or (state.puzzle_id, state.started_at)
        live = state.live is not None
        await self._sessions.touch(group_id, now=at, epoch_started_at=state.started_at)
        if not live:
            await self._sample_message(group_id, user_id, nickname, text, kind="ask", in_game=True)
        current = self._sessions.peek(group_id)
        if epoch and (not current or (current.puzzle_id, current.started_at) != epoch):
            return
        if self._judge is not None:
            await self._judge(group_id, user_id, text, message_id)
            return
        # G2 占位：判定引擎 G3 上线前的固定提示
        await self._send_key(group_id, message_id, "judge_not_ready", {})

    async def _sample_message(self, group_id: str, user_id: str, nickname: str, text: str,
                              *, kind: str, in_game: bool, command: str = "") -> None:
        """Round 25：玩家消息采样（仅游戏内 @bot 提问与指令；闲聊不入库）。

        采集失败绝不能影响游戏：异常在此消化并只记 warn 级日志。
        运行在后台任务体内（_run_command / _run_judge），不在 hook 热路径。
        """
        if self._sample is None:
            return
        try:
            await self._sample(
                group_id, user_id, nickname, text, kind=kind, in_game=in_game, command=command,
            )
        except Exception as exc:  # noqa: BLE001 —— 采集是旁路，绝不影响判定/发送
            if self._log is not None:
                self._log.warning("玩家消息采样失败（不影响游戏）：%s", exc)
