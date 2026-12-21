"""按功能统计连续失败，只向宿主授权的 QQ 插件管理员报告。"""

from __future__ import annotations

import asyncio
import re
import time
from typing import Literal

from maibot_sdk import Field, PluginConfigBase, PluginContext


class ReportSection(PluginConfigBase):
    """连续报错时私信 QQ 插件管理员。"""

    __ui_label__ = "主动的问题报告"

    mode: Literal["maisaka", "text", "off"] = Field(
        default="maisaka", description="管理员私信方式",
        json_schema_extra={"label": "报告方式", "hint": "maisaka 唤起一次主动对话，可能产生模型费用。text 只发固定文字。off 关闭报告。"},
    )
    """默认由 MaiSaka 主动私聊。无法启动时改发固定文字。"""
    admin_qq: str = Field(
        default="", pattern=r"^([1-9][0-9]{0,19})?$", description="收件管理员 QQ 号",
        json_schema_extra={"label": "管理员 QQ", "hint": "留空使用宿主插件管理权限中的第一位 QQ 管理员。指定号码也须在该名单内。"},
    )
    """可选填一名已有插件管理权限的管理员 QQ 号。"""
    account_id: str = Field(
        default="", pattern=r"^([1-9][0-9]{0,19})?$", description="用于发送私信的机器人 QQ 号",
        json_schema_extra={"label": "发送账号", "hint": "单账号可留空。多个机器人共用宿主时，填写负责发信的机器人 QQ 号。"},
    )
    """多账号时可指定发信的机器人。"""
    threshold: int = Field(
        default=3, ge=1, le=100, description="同一功能连续失败多少次才报告",
        json_schema_extra={"label": "连续失败次数", "hint": "按功能分别累计，成功一次后重新计数。一次操作内的自动重试只算一次。"},
    )
    """同一功能连续失败达到此次数时通知管理员。"""
    cooldown_minutes: int = Field(
        default=30, ge=1, le=1440, description="同一功能两次报告之间的最短间隔",
        json_schema_extra={"label": "报告冷却（分钟）", "hint": "冷却期间不重复通知。持续故障到期后在下一次失败时再报告。"},
    )
    """同一功能两次报告之间至少间隔多少分钟。"""


_SOURCES = {
    "judge": ("TS-JUDGE", "提问判定", "到海龟汤管理的 API 设置运行配置自检，检查判定任务和服务状态。"),
    "generate": ("TS-GEN", "后台生成", "检查文本生成任务、模型可用性和输出长度。"),
    "live": ("TS-LIVE", "现场出题", "检查生成任务和题册背景，必要时先关闭真随机开汤。"),
    "reaction": ("TS-REACT", "群消息贴表情", "确认 QQ 适配器在线，支持 set_msg_emoji_like，且账号可以回应群消息。"),
    "send": ("TS-SEND", "游戏消息发送", "检查 QQ 适配器连接、群发言权限和消息投递回执。"),
    "log": ("TS-LOG", "判定日志写入", "检查插件数据目录的剩余空间和写入权限。"),
    "task": ("TS-TASK", "游戏后台任务", "查看宿主的插件错误日志，检查数据目录和依赖，必要时重载插件。"),
    "patrol": ("TS-IDLE", "闲置对局巡检", "检查数据目录权限，并在状态与日志中检查异常对局。"),
}
_MODEL_ERRORS = {
    "auth_failed": ("AUTH", "模型鉴权失败", "检查对应服务的密钥和模型访问权限。"),
    "model_not_found": ("MODEL", "找不到模型", "核对模型 ID、任务名和接口地址。"),
    "invalid_request": ("CONFIG", "模型请求配置无效", "运行配置自检，核对接口地址、密钥和模型参数。"),
    "rate_limited": ("LIMIT", "模型服务限流", "检查服务额度，降低并发或稍后重试。"),
    "timeout": ("TIMEOUT", "模型请求超时", "检查网络和服务延迟，按需调高超时时间。"),
    "network": ("NETWORK", "无法连接模型服务", "检查网络、DNS、代理和模型服务状态。"),
    "blocked_address": ("ADDRESS", "接口地址未通过安全校验", "检查接口域名是否解析到可信的公网 HTTPS 地址。"),
    "reasoning_exhausted": ("TOKENS", "模型输出额度不足", "调高 max_tokens 或改用较少推理的模型。"),
    "malformed": ("FORMAT", "模型返回格式异常", "检查提示词和模型的 JSON 输出能力，确认响应未截断。"),
}
_ALIASES = {
    "live_timeout": "timeout", "live_limited": "rate_limited", "dns_failed": "network",
    "live_truncated": "reasoning_exhausted", "invalid_reaction": "malformed",
    "missing_answers_record": "malformed", "incomplete": "malformed",
}


def _report_text(source: str, kind: str, count: int) -> str:
    code, problem, fix = _SOURCES[source]
    if source in ("judge", "generate", "live"):
        detail = _MODEL_ERRORS.get(_ALIASES.get(kind, kind))
        if detail:
            suffix, reason, fix = detail
            code += "-" + suffix
            problem += f"，最近一次为{reason}"
    return f"海龟汤 Reaction · 主动的问题报告\n问题代码 {code}\n{problem}。已连续失败 {count} 次。\n建议{fix}"


class ProblemReports:
    def __init__(self, ctx: PluginContext, settings: ReportSection) -> None:
        self._ctx = ctx
        self.settings = settings
        self._counts: dict[str, int] = {}
        self._next_report: dict[str, float] = {}
        self._pending: dict[str, asyncio.Task[None]] = {}
        self._closed = False

    def record(self, source: str, kind: str = "") -> None:
        if self._closed or self.settings.mode == "off" or source not in _SOURCES:
            return
        if not kind:
            self._counts.pop(source, None)
            return
        count = self._counts.get(source, 0) + 1
        self._counts[source] = count
        if count < self.settings.threshold or source in self._pending:
            return
        now = time.monotonic()
        if now < self._next_report.get(source, 0):
            return
        self._next_report[source] = now + self.settings.cooldown_minutes * 60
        # 异常原文、群号、题目和玩家消息都不能成为主动对话的输入。
        text = _report_text(source, kind, count)
        task = asyncio.create_task(self._deliver(text))
        self._pending[source] = task
        task.add_done_callback(lambda _: self._pending.pop(source, None))

    async def close(self) -> None:
        self._closed = True
        tasks = tuple(self._pending.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _admin(self) -> str:
        permissions = await self._ctx.config.get("plugin.permission", [])
        if isinstance(permissions, list):
            for permission in permissions:
                if not isinstance(permission, str):
                    continue
                platform, _, user = permission.strip().partition(":")
                user = user.strip()
                if (platform.strip().lower() == "qq" and re.fullmatch(r"[1-9][0-9]{0,19}", user)
                        and (not self.settings.admin_qq or self.settings.admin_qq == user)):
                    return user
        return ""

    async def check(self) -> str:
        if self.settings.mode == "off":
            return "主动的问题报告已关闭。"
        try:
            if not await self._admin():
                return "问题报告未找到收件人，请在宿主的插件管理权限中添加 qq:管理员QQ号，并核对收件设置。"
        except Exception:  # noqa: BLE001 — 配置查询失败不能向管理页回显 RPC 原文
            return "暂时无法核对问题报告的收件权限。"
        mode = "MaiSaka 主动对话" if self.settings.mode == "maisaka" else "固定文字私信"
        return f"问题报告已匹配 QQ 插件管理员，连续失败 {self.settings.threshold} 次后使用{mode}。"

    async def _deliver(self, text: str) -> None:
        try:
            user = await self._admin()
            if not user:
                self._ctx.logger.warning("问题报告未发送，请核对 plugin.permission 中的 QQ 管理员和插件收件设置")
                return
            session = await self._ctx.chat.open_session(
                platform="qq", chat_type="private", user_id=user, account_id=self.settings.account_id,
            )
            if not isinstance(session, dict) or not session.get("success"):
                self._ctx.logger.warning("问题报告无法打开管理员私聊，请检查 QQ 账号、适配器和发送账号配置")
                return
            stream = session.get("stream") or session
            stream_id = stream.get("session_id") or stream.get("stream_id")
            if (not stream_id or stream.get("platform") != "qq" or stream.get("chat_type") != "private"
                    or stream.get("is_group_session") or stream.get("group_id") or str(stream.get("user_id")) != user
                    or (self.settings.account_id and str(stream.get("account_id")) != self.settings.account_id)):
                self._ctx.logger.warning("问题报告收件会话校验失败，已停止发送")
                return
            if self.settings.mode == "maisaka" and await self._trigger(stream_id, text):
                return
            if not await self._ctx.send.text(text, stream_id, storage_message=False):
                self._ctx.logger.warning("问题报告私信未发送成功，请检查 QQ 私聊权限")
        except Exception as exc:  # noqa: BLE001 — 报告通道不递归上报自身异常
            self._ctx.logger.warning("问题报告发送失败：%s", type(exc).__name__)

    async def _trigger(self, stream_id: str, text: str) -> bool:
        try:
            result = await self._ctx.maisaka.proactive.trigger(
                stream_id,
                "请只在当前私聊通知管理员这次故障，保留问题代码、次数和修复建议，不要执行操作或转发。\n" + text,
                reason="海龟汤插件连续报错",
            )
            return isinstance(result, dict) and result.get("success") is True and result.get("queued") is True
        except Exception as exc:  # noqa: BLE001 — 主动任务不可用时仍可发送固定私信
            self._ctx.logger.warning("唤起 MaiSaka 失败，改发固定私信：%s", type(exc).__name__)
            return False
