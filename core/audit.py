"""统一交互日志（Round 31 批 D / #12）+ 统一时间戳。

用户要求把「玩家消息」与「判定 / 用量」整合成一份简易 JSON 日志，WebUI 相应调整。

设计（重要，别退回成"按文件隔离"）：
- **一个群一个 `logs/<群>.jsonl`**，用 `event` 区分三类记录：
    ask   玩家 @bot 提问（含原话）
    cmd   玩家指令（含原话）
    judge 一次判定（零玩家原话、零模型原文、含用量与耗时）
- 合并后**不能再靠"整文件不含汤底"来守 P0**（同一文件里本来就有玩家原话，
  而玩家完全可能在提问里复述汤底）。防线改为**按 event 分别做字段白名单**：
  judge 记录出现 text/nickname 之类玩家原话字段即抛错且不落盘。
  这是结构性闸门，比文件隔离更难被后续改动绕过。

时间戳：`ts`（Unix 秒）+ `at`（本地 `YYYY-MM-DD HH:MM:SS`）两者都写——
`ts` 供程序排序/比对，`at` 供人肉回看时直接读。

只收游戏内消息（用户选定）：@bot 的提问与指令；群友闲聊不入库。
"""

from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path
from typing import Any

from .constants import CHAT_LOG_FIELDS, JUDGE_LOG_FIELDS, LOG_FIELDS_UNION
from .storage import JsonlLog

# 单条玩家消息的落盘上限（字符）。采集用于分析语句处理能力，超长正文没有额外价值，
# 反而会把日志轮转打满（5MB × 3 档）。
MAX_TEXT_CHARS = 2000

# 昵称只作人工回看线索，同样截断（防脏数据）
MAX_NICKNAME_CHARS = 32

# 各类记录的字段白名单（结构性闸门；见模块 docstring）：
# judge 记录禁止出现 text/nickname ⇒ 玩家原话与模型原文都不落判定记录。
_FIELDS_BY_EVENT: dict[str, set[str]] = {
    "judge": JUDGE_LOG_FIELDS,
    "ask": CHAT_LOG_FIELDS,
    "cmd": CHAT_LOG_FIELDS,
}


def read_log_tail(path: Path, kind: str, limit: int) -> dict[str, Any]:
    """逐行统计当前日志，只保留最近匹配的记录。"""
    records: deque[dict[str, Any]] = deque(maxlen=max(1, min(limit, 1000)))
    total = skipped = 0
    try:
        with path.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except (ValueError, RecursionError):
                    skipped += 1
                    continue
                if not isinstance(record, dict):
                    skipped += 1
                    continue
                event = record.get("event")
                if kind == "judge" and event != "judge":
                    continue
                if kind == "chat" and event not in ("ask", "cmd"):
                    continue
                total += 1
                records.append(record)
    except FileNotFoundError:
        pass  # 初次使用或刚轮转
    return {"records": list(records), "total": total, "kind": kind, "skipped": skipped}


def now_pair(now: float | None = None) -> tuple[float, str]:
    """返回 (Unix 秒, 本地时间字符串)。测试可注入 now 以获得确定输出。"""
    ts = time.time() if now is None else float(now)
    return round(ts, 3), time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))


def _clip(text: str, limit: int) -> str:
    cleaned = str(text or "").strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[:limit] + "…"


class InteractionLog:
    """统一交互日志：一个群一个文件，写入时按 event 校验字段白名单。

    字段白名单在这里有两层作用：
    1. **P0**：判定记录绝不能带玩家原话/模型原文（`text` 不在 JUDGE_LOG_FIELDS 里）；
    2. **防蔓延**：以后想往日志里塞新字段必须先显式加进白名单，
       而不是顺手 `record["whatever"] = ...` 就落盘。
    """

    def __init__(self, log_path: Any, *, enabled_for_chat: bool = True) -> None:
        # 静态闸门用总并集；逐条按 event 精确校验在 write() 里做。
        self._log = JsonlLog(log_path, allowed_fields=set(LOG_FIELDS_UNION))
        # 玩家原话是否落盘（[game].collect_chat_log）。判定记录不受此开关影响——
        # 关掉采集不该让判定日志一起消失（那是运维诊断的唯一数据源）。
        self._enabled_for_chat = enabled_for_chat

    def bind_enabled(self, enabled: bool) -> None:
        """配置热更新：关闭后玩家消息不再写盘（已存在的记录保持可读）。"""
        self._enabled_for_chat = bool(enabled)

    @property
    def enabled(self) -> bool:
        return self._enabled_for_chat

    @property
    def path(self):
        return self._log.path

    @staticmethod
    def _validate(event: str, record: dict[str, Any]) -> None:
        """按 event 校验字段白名单；越界抛错（不落盘）。"""
        allowed = _FIELDS_BY_EVENT.get(event)
        if allowed is None:
            raise ValueError(f"未知的日志事件类型: {event!r}")
        unknown = set(record) - allowed
        if unknown:
            raise ValueError(
                f"{event} 记录字段不在白名单内: {sorted(unknown)}"
                "（判定记录禁止携带玩家原话/模型原文）"
            )
        if record.get("event") != event:
            raise ValueError(f"record['event'] 必须等于 {event!r}")

    async def write(self, record: dict[str, Any]) -> None:
        """写一条记录（event 必填）。越界字段抛错且不落盘。"""
        event = str(record.get("event") or "")
        if event in ("ask", "cmd") and not self._enabled_for_chat:
            return  # 玩家消息采集被关掉：静默跳过（判定记录不受影响）
        self._validate(event, record)
        await self._log.write(record)

    async def record_chat(
        self,
        *,
        group_id: str,
        user_id: str,
        nickname: str = "",
        text: str,
        kind: str,
        command: str = "",
        in_game: bool = False,
        now: float | None = None,
    ) -> None:
        """记一条玩家消息（ask=提问 / cmd=指令）。异常由调用方消化。"""
        if not self._enabled_for_chat:
            return
        ts, at = now_pair(now)
        await self.write({
            "event": kind,
            "ts": ts,
            "at": at,
            "group_id": str(group_id),
            "user_id": str(user_id),
            "nickname": _clip(nickname, MAX_NICKNAME_CHARS),
            "text": _clip(text, MAX_TEXT_CHARS),
            "kind": kind,
            "command": command,
            "in_game": bool(in_game),
        })

    async def record_judge(self, record: dict[str, Any]) -> None:
        """记一条判定记录；补 event 与时间戳后按 judge 白名单校验。

        字段顺序刻意固定为 event/ts/at 打头：同一份文件里 ask/cmd/judge 交错，
        把 `event` 放最前才好在原始文本里一眼扫出记录类型（也给 diff 更稳定的前缀）。
        """
        ts, at = now_pair()
        payload: dict[str, Any] = {
            "event": "judge",
            "ts": record.get("ts", ts),
            "at": record.get("at", at),
        }
        payload.update({k: v for k, v in record.items() if k not in ("event", "ts", "at")})
        await self.write(payload)

    def read_all(self) -> list[dict[str, Any]]:
        return self._log.read_all()

    def rotated_files(self):
        return self._log.rotated_files()


# 兼容别名：Round 25 的 ChatSampleLog 语义已并入 InteractionLog。
ChatSampleLog = InteractionLog
