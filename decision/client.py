"""System One API 客户端。

契约要点：
- URL = base_url.rstrip("/") + "/systemone"，且 base_url 必须已含 /v1（不带 404）；
- 请求体 {model, state, questions}，questions 必须是 record（id→题），传数组 400；
- 响应 {model, answers, usage}；响应 model 回显比请求少一层前缀（勿做相等断言）；
- 一次请求可并行多题（noul+choice 同请求已实测通过）。

只向公网 HTTPS 地址发送判定请求，拒绝 localhost、环回、私有及保留地址
（字面量与 DNS 解析双重校验）。API Key 只进 Authorization 头，禁止打印/落日志。
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import socket
from typing import Any
from urllib.parse import unquote, urlsplit

import httpx

_ERROR_KIND_HTTP = {
    400: "invalid_request",
    401: "auth_failed",
    403: "auth_failed",
    422: "invalid_request",
    429: "rate_limited",
}


class SystemOneError(RuntimeError):
    """判定调用失败；kind 进入日志 error_kind 白名单，message 不外发玩家面。

    Round 6：新增 raw（≤2 KB 原始片段）——仅随失败任务槽进管理页错误日志，
    供管理员排查；绝不进 send_reply / ts_logs_get / 玩家可见面。
    """

    _RAW_LIMIT = 2048

    def __init__(self, kind: str, message: str = "", raw: str = "") -> None:
        super().__init__(message or kind)
        self.kind = kind
        self.raw = str(raw)[: self._RAW_LIMIT]


def validate_public_url(url: str) -> str:
    """验证公网 Jev 地址，不在错误信息中回显用户输入。"""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("接口地址格式或端口无效") from None
    if parts.scheme != "https" or not parts.hostname or port == 0:
        raise ValueError("请填写完整的 HTTPS 接口地址")
    if parts.username is not None or parts.query or parts.fragment or "\\" in url or any(c.isspace() for c in url):
        raise ValueError("接口地址不能包含账号、查询参数、片段、反斜线或空白")
    if not parts.path.rstrip("/").endswith("/v1"):
        raise ValueError("接口地址应以 /v1 结尾")
    host = parts.hostname.lower().strip(".")
    if not host:
        raise ValueError("接口地址缺少主机名")
    try:
        parsed = httpx.URL(url)
    except (httpx.InvalidURL, UnicodeError):
        raise ValueError("接口地址格式无效") from None
    if parsed.host.lower().strip(".") != host or host == "localhost" or host.endswith((".local", ".internal", ".lan")):
        raise ValueError("请使用公网接口地址")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return url  # 域名，字面量级校验通过（解析级校验见 _assert_resolvable）
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_reserved
        or ip.is_link_local
        or ip.is_unspecified
        or ip.is_multicast
    ):
        raise ValueError("请使用公网接口地址")
    return url


async def _assert_resolvable_host(url: str) -> None:
    """DNS 解析级防线：解析出的每个 IP 都不得是私有/保留地址。"""
    parts = urlsplit(url)
    host = parts.hostname or ""

    def _resolve() -> list[str]:
        infos = socket.getaddrinfo(host, None)
        return [str(info[4][0]) for info in infos]

    try:
        addresses = await asyncio.to_thread(_resolve)
    except OSError as exc:
        raise SystemOneError("dns_failed", f"DNS 解析失败: {exc}") from exc
    for address in addresses:
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_reserved
            or ip.is_link_local
            or ip.is_unspecified
            or ip.is_multicast
        ):
            raise SystemOneError("blocked_address", f"DNS 解析到私有/保留地址: {address}")


class SystemOneClient:
    """httpx 轻客户端：POST {base}/systemone；Bearer 认证；超时/代理可配。"""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_ms: int = 30000,
        proxy_url: str = "",
    ) -> None:
        self._base = validate_public_url(base_url.rstrip("/"))
        self._endpoint = self._base + "/systemone"
        self._model = model
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        try:
            proxy = httpx.URL(proxy_url) if proxy_url else None
            if proxy is not None and (
                not proxy.host
                or any(c.isspace() for c in unquote(proxy.host))
                or (proxy.port is not None and not 1 <= proxy.port <= 65535)
            ):
                raise ValueError("代理地址无效")
            # 显式传输层只使用 Jev 配置的代理，直连时不继承系统代理，保留环境证书设置。
            self._client = httpx.AsyncClient(
                timeout=max(1.0, timeout_ms / 1000),
                headers=headers,
                transport=httpx.AsyncHTTPTransport(proxy=proxy),
            )
        except (httpx.InvalidURL, ValueError, ImportError, TypeError, RuntimeError, OSError):
            raise ValueError("Jev 密钥或代理配置无效，请检查代理依赖。") from None

    @property
    def endpoint(self) -> str:
        return self._endpoint

    async def aclose(self) -> None:
        await self._client.aclose()

    async def query(self, state: Any, questions: dict[str, Any]) -> dict[str, Any]:
        """一次请求并行判定全部问题；返回 {answers, usage, output_len, model_echo}。

        questions 必须是 record（id→题对象）；错误统一抛 SystemOneError(kind)。
        """
        await _assert_resolvable_host(self._endpoint)
        payload = {"model": self._model, "state": state, "questions": questions}
        try:
            response = await self._client.post(self._endpoint, json=payload)
        except httpx.TimeoutException as exc:
            raise SystemOneError("timeout", str(exc)) from exc
        except httpx.HTTPError as exc:
            raise SystemOneError("network", str(exc)) from exc

        if response.status_code != 200:
            kind = _ERROR_KIND_HTTP.get(response.status_code, f"http_{response.status_code}")
            # 只留状态与归类；原始响应体截断后随任务槽进管理页（管理员排查用），不外发玩家面
            raise SystemOneError(kind, f"HTTP {response.status_code}", raw=response.text)
        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise SystemOneError("malformed", "响应非 JSON", raw=response.text) from exc
        answers = body.get("answers") if isinstance(body, dict) else None
        if not isinstance(answers, dict):
            raise SystemOneError("malformed", "响应缺少 answers record", raw=response.text)
        usage = body.get("usage") or {}
        return {
            "answers": answers,
            "usage": usage,
            "output_len": len(response.content),
            "model_echo": str(body.get("model") or ""),  # 与请求串不相等（少一层前缀），仅记录
        }
