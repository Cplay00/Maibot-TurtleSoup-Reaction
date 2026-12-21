"""QQ 门户层：贴表情、戳一戳、引用回复（A→C→纯文本 三级）与统一错误归类。

适配器与宿主的发送约束：
- 贴表情/戳一戳走适配器公开 API（跨 Runner ctx.api.call，生产已验证）；
- 引用回复 A=hybrid(reply+text 段) / C=OneBot 透传，失败逐级降级，末端纯文本
  （保证消息必达）。**B 路线已删除**：Host `_cap_send_text` 不读 reply_message，
  set_reply=True 且无引用目标时 send_service 告警并 return None——整条消息被
  丢弃（旧 compat 层的盲透传对新 ctx.send.* 代理无效，COOP §2.8）；
- reply 目标先本地校验：空 / "qq-"、"napcat-"、"notice-" 合成前缀 / int()==0 一律不发
  reply 段（Host 会静默丢弃整段）；负数放行（统一适配器合法，失败走降级）；
- "群消息投递未确认" 标记 error_kind，绝不自动重发；
- **所有 MaiBot 通道的发送（A=hybrid、末端纯 text）一律 `storage_message=False`**
  （真机改进①，2026-11-08）：Host `_cap_send_text/_cap_send_hybrid` 默认把插件发出的
  消息写进消息库，而 maisaka 的上下文恢复/复古回复窗口/主动回合读库时**不过滤**
  插件消息（`maisaka/runtime.py` 的 `find_messages` 只跳 is_notify）——模板回复一旦入库，
  planner/replyer 就会在游戏期间与重启后把它当上下文，生成不必要的 LLM 回复。
  `storage_message=False` 只跳过落库，不影响投递与回执。C 路线（OneBot 透传）
  本就不经 MaiBot 存储，无需处理；
- 用户侧的被接管消息无需打标：`chat.receive.before_process` 返回 abort 时
  bot.py 在 `chat_manager.register_message`（入库点）之前就 return——消息根本不入库；
- 本模块不产出任何玩家可见文案——降级末端文案由调用方用 PersonaTexts 渲染。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from ..core.constants import SEG_REPLY, SEG_TEXT

logger = logging.getLogger(__name__)

# SnowLuma 后端群发送投递确认失败的特征串（出现即不可自动重发）
DELIVERY_UNCONFIRMED_MARK = "群消息投递未确认"

DEFAULT_PREFIX = "adapter.napcat."
_ALTERNATE_PREFIX = "adapter.snowluma."
_PROBE_API = "message.set_msg_emoji_like"

# 出站 reply 目标的非法形态：合成通知 ID 前缀（整段会被 Host/适配器静默丢弃）
_REPLY_FORBIDDEN_PREFIXES = ("qq-", "napcat-", "notice-")


def valid_reply_target(message_id: Any) -> bool:
    """reply 目标合法性：非空、非合成通知 ID、非 0。负数放行（统一适配器合法）。"""
    text = str(message_id or "").strip()
    if not text:
        return False
    lowered = text.lower()
    if lowered.startswith(_REPLY_FORBIDDEN_PREFIXES):
        return False
    try:
        return int(text) != 0
    except ValueError:
        return True  # 非数字非空 ID（个别平台形态）交给出站链，失败走降级


def classify_error(exc: BaseException | str) -> str:
    message = str(exc)
    if DELIVERY_UNCONFIRMED_MARK in message:
        return "delivery_unconfirmed"
    if "message not found" in message:
        return "message_not_found"
    return "error"


class QQPortal:
    """对 Host 发送能力与适配器公开 API 的薄封装；无玩家可见文案。"""

    def __init__(self, ctx, *, logger: logging.Logger | None = None,
                 record: Callable[[str, str], None] | None = None) -> None:
        self._ctx = ctx
        self._record = record
        self._log = logger or logging.getLogger(__name__)
        self._prefix = DEFAULT_PREFIX

    async def probe_prefix(self) -> str:
        """运行时探测适配器 API 前缀（统一适配器 napcat/snowluma 双前缀等价；
        独立 NapCat 适配器只有 napcat 前缀）。探测失败按默认前缀放行（fail-open）。"""
        try:
            apis = await self._ctx.api.list()
            names = {item.get("name") for item in apis if isinstance(item, dict)}
        except Exception as exc:  # noqa: BLE001 —— 探测边界：失败按默认前缀放行
            self._log.warning("portal 前缀探测失败，按默认 %s 放行: %s", DEFAULT_PREFIX, exc)
            return self._prefix
        if (self._prefix + _PROBE_API) in names:
            return self._prefix
        if (_ALTERNATE_PREFIX + _PROBE_API) in names:
            self._prefix = _ALTERNATE_PREFIX
        return self._prefix

    @property
    def prefix(self) -> str:
        return self._prefix

    # ── 贴表情 / 戳一戳 ────────────────────────────────────────

    async def react(self, message_id: Any, emoji_id: int, *, set: bool = True) -> dict[str, Any]:
        """给消息贴/取消表情回应。返回 {ok, error_kind}；失败不吞（error_kind 归类）。"""
        return await self._message_action(_PROBE_API, message_id=message_id, emoji_id=emoji_id, set=set)

    async def poke(self, *, group_id: Any, user_id: Any) -> dict[str, Any]:
        """群聊拍一拍（贴表情降级链第二环）。返回 {ok, error_kind}。"""
        return await self._message_action("message.send_poke", user_id=user_id, group_id=group_id)

    async def _message_action(self, name: str, **params: Any) -> dict[str, Any]:
        try:
            receipt = await self._ctx.api.call(self._prefix + name, **params)
        except Exception as exc:  # noqa: BLE001 — 跨 Runner 异常统一转为降级信号
            return {"ok": False, "error_kind": classify_error(exc)}
        # SDK 解包成功的 result，但会原样返回不含 result 的宿主失败回执。
        if receipt is False:
            return {"ok": False, "error_kind": "error"}
        if isinstance(receipt, dict) and (
            receipt.get("success") is False or receipt.get("status") == "failed"
            or receipt.get("retcode", 0) not in (0, "0")
        ):
            error = receipt.get("error") or receipt.get("wording") or receipt.get("message") or ""
            return {"ok": False, "error_kind": classify_error(str(error))}
        return {"ok": True, "error_kind": ""}

    # ── 引用回复（A→C→纯文本；B 路线已删除，见模块 docstring）──────

    async def send_reply(
        self,
        stream_id: str,
        text: str,
        reply_to: Any,
        *,
        group_id: Any = None,
        mode: str = "auto",
    ) -> dict[str, Any]:
        """发送引用回复；失败逐级降级，末端纯文本。返回 {ok, route, error_kind}。

        A: ctx.send.hybrid([reply 段, text 段]) —— reply.data=dict、text.data=str
        C: action.call_data("send_group_msg", params=…) —— 适配器 @API 命名空间
        """
        result = await self._send_reply(stream_id, text, reply_to, group_id, mode)
        if self._record:
            self._record("send", "" if result["ok"] else "send_failed")
        return result

    async def _send_reply(self, stream_id: str, text: str, reply_to: Any, group_id: Any, mode: str) -> dict[str, Any]:
        can_reply = valid_reply_target(reply_to)
        routes: tuple[str, ...] = ("C", "text") if mode == "force_c" else ("A", "C", "text")
        if not can_reply:
            routes = ("text", "C") if str(group_id or "").isdigit() else ("text",)
        last_error = ""
        for route in routes:
            try:
                if route == "text":
                    sent = await self._ctx.send.text(text, stream_id, storage_message=False)
                elif route == "A":
                    sent = await self._send_via_hybrid(stream_id, text, reply_to)
                else:
                    sent = await self._send_via_passthrough(stream_id, text, reply_to, group_id)
            except Exception as exc:  # noqa: BLE001
                last_error = classify_error(exc)
                self._log.warning("发送路线 %s 失败: %s", route, last_error)
                if route == "text" or last_error == "delivery_unconfirmed" or isinstance(exc, TimeoutError) or any(
                    mark in str(exc).lower() for mark in ("timeout", "timed out", "超时")
                ):
                    return {"ok": False, "route": route, "error_kind": last_error}
                continue
            if sent:
                return {"ok": True, "route": route, "error_kind": ""}
            last_error = last_error or "send_rejected"
            self._log.warning("发送路线 %s 被拒绝（sent=False）", route)
        return {"ok": False, "route": routes[-1], "error_kind": last_error}

    async def _send_via_hybrid(self, stream_id: str, text: str, reply_to: Any) -> bool:
        segments = [
            {"type": SEG_REPLY, "data": {"target_message_id": str(reply_to)}},
            {"type": SEG_TEXT, "data": str(text)},
        ]
        return bool(await self._ctx.send.hybrid(segments, stream_id, storage_message=False))

    async def _send_via_passthrough(
        self, stream_id: str, text: str, reply_to: Any, group_id: Any
    ) -> bool:
        if group_id is None or str(group_id) == "":
            return False  # C 路线需要群号构造 OneBot 参数，缺省即视为失败进入降级
        message = [{"type": "text", "data": {"text": str(text)}}]
        if valid_reply_target(reply_to):
            message.insert(0, {"type": "reply", "data": {"id": str(reply_to)}})
        numeric = str(group_id)
        params: dict[str, Any] = {"group_id": int(numeric) if numeric.isdigit() else numeric, "message": message}
        receipt = await self._ctx.api.call(
            self._prefix + "action.call_data", action_name="send_group_msg", params=params,
        )
        if isinstance(receipt, dict) and receipt.get("success") is False:
            error = str(receipt.get("error") or "")
            if DELIVERY_UNCONFIRMED_MARK in error or "timeout" in error.lower() or "超时" in error:
                raise RuntimeError(DELIVERY_UNCONFIRMED_MARK)
            return False
        mid = receipt.get("message_id") if isinstance(receipt, dict) else None
        if not str(mid).removeprefix("-").isdigit() or not int(str(mid)):
            raise RuntimeError(DELIVERY_UNCONFIRMED_MARK)
        return True
