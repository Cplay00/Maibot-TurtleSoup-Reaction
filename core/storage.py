"""持久化原语：原子写、JSONL 日志（轮转 + 字段白名单）、结果解包。

所有磁盘写入必须走本模块（临时文件 + os.replace），保证读者永远看不到半写状态。
可调阈值不在此硬编码：轮转参数由 constants.py 常量提供（LOG_ROTATE_BYTES /
LOG_KEEP_ROTATIONS），业务阈值一律走 config_model。
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from .constants import LOG_KEEP_ROTATIONS, LOG_ROTATE_BYTES

# ── 路径安全 ─────────────────────────────────────────────────────


def normalize_safe_path(path: Path | str) -> Path:
    """规范化并校验路径：拒绝任何 ``..`` 成分（Mimosa：路径穿越防护）。

    本插件所有磁盘路径都由 Host 授予的 ``ctx.paths.data_dir`` / ``runtime_dir``
    派生，调用方不得自行拼接外部输入；此函数作为最后一道静态防线。
    """
    normalized = Path(path)
    if ".." in normalized.parts:
        raise ValueError(f"路径不允许包含 '..': {normalized}")
    return normalized


# ── 原子写 ───────────────────────────────────────────────────────


_T = TypeVar("_T")


async def finish_write(writer: asyncio.Future[_T], publish: Callable[[], None] | None = None) -> _T:
    """Runner 重载会取消全部插件任务。写线程完成并同步内存后，才允许调用者释放写锁。"""
    cancelled = False
    while not writer.done():
        try:
            await asyncio.shield(writer)
        except asyncio.CancelledError:
            cancelled = True
    result = writer.result()
    if publish is not None:
        publish()
    if cancelled:
        raise asyncio.CancelledError
    return result


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    """临时文件 + fsync + os.replace：写入期间读者只会看到完整的旧文件或完整的新文件。

    临时文件由 tempfile.mkstemp 在目标同目录安全创建（无固定 pid 拼名）。
    """
    target = normalize_safe_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        # 已知取舍：replace 后未对目录 fsync，极端掉电下 rename 可能不持久。
        # 游戏状态与题库均可由用户重建/重录，可接受；不为此增加目录 fsync 开销。
    finally:
        if tmp_path.exists():  # replace 失败（如目标被锁）时清理残片
            tmp_path.unlink(missing_ok=True)


def atomic_write_text(path: Path | str, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))
    # Round 8 B4：写后回读校验——杜绝「以为存了其实没存」（落盘内容必须与内存一致）。
    reloaded = load_json(path, default=None)
    if reloaded != obj:
        raise OSError(f"写入回读校验失败（落盘内容与内存不一致）: {path}")


def load_json(path: Path | str, default: Any = None) -> Any:
    """读取 JSON；文件不存在返回 default；存在但损坏属数据事故，直接抛错。

    编码统一用 `utf-8-sig`：Windows 编辑器（记事本 / VS Code 默认保存选项）
    常给 UTF-8 加 BOM，严格 `utf-8` 会把 BOM 当正文而 `json.loads` 报
    `Unexpected UTF-8 BOM`。带不带 BOM 都是合法 UTF-8 文本，这里一并接受。
    """
    target = normalize_safe_path(path)
    if not target.exists():
        return default
    return json.loads(target.read_text(encoding="utf-8-sig"))


def load_json_or_quarantine(path: Path | str, default: Any = None) -> tuple[Any, str]:
    """容错读取（批 A #5）：损坏文件**改名留档**后返回 default，让插件继续可用。

    背景：`load_json` 对 JSONDecodeError 直接抛，而 `PuzzleBank.load()` /
    `SessionStore.load()` 都在 `on_load` 里被 await ⇒ 一个被写坏（或磁盘写满
    截断）的 bank.json / groups.json 会让**整个插件加载失败**：闸门、指令、
    判定全都没了。这比"题库暂时读不出来"严重得多。

    取舍：损坏数据不能静默丢弃——它可能包含用户唯一的题库。因此把原文件改名
    成 `<name>.corrupt-<YYYYmmdd-HHMMSS>` 而不是删除，然后再以空数据启动。
    返回 (数据, 说明)，说明为空字符串表示正常读取（无迁移、无损坏）。

    刻意不复用 `load_json` 的语义：`atomic_write_json` 的回读校验依赖
    `load_json` 的严格行为，容错只对"启动装载"这一个入口开放。
    """
    target = normalize_safe_path(path)
    if not target.exists():
        return default, ""
    try:
        return json.loads(target.read_text(encoding="utf-8-sig")), ""
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        try:
            corrupt = target.with_name(f"{target.name}.corrupt-{stamp}")
            os.replace(target, corrupt)
            note = f"{target.name} 解析失败（{type(exc).__name__}），已改名留档为 {corrupt.name}，本次以空数据启动"
        except OSError as move_error:  # 留档失败也不能让插件加载挂掉
            note = f"{target.name} 解析失败（{type(exc).__name__}），留档失败（{move_error}），本次以空数据启动"
        return default, note


def unwrap_result(result: Any, key: str | None = None) -> Any:
    """解包 Host 能力返回的 {"success": True, "result": …} 包装（G2+ 调用）。"""
    if isinstance(result, dict) and "success" in result:
        if key is not None and key in result:
            return result[key]
        if "result" in result:
            return result["result"]
    return result


# ── 内置默认文案（bundled defaults）管理 ─────────────────────────


def copy_bundled_file(data_path: Path | str, bundled_path: Path | str) -> None:
    """把包内 defaults/ 原始文件【字节级】还原到 data_dir（G4 门禁：reset 逐字节相等）。"""
    source = normalize_safe_path(bundled_path)
    atomic_write_bytes(normalize_safe_path(data_path), source.read_bytes())


def bundled_defaults_version(bundled_path: Path | str) -> str:
    return str(json.loads(normalize_safe_path(bundled_path).read_text(encoding="utf-8")).get("defaults_version") or "")


def ensure_bundled_file(data_path: Path | str, bundled_path: Path | str) -> str:
    """首启/版本迁移语义（G4 门禁，二选一已定：不一致即重拷）：
    - data 文件不存在 → 从包内拷贝（首启）；
    - data 的 defaults_version != 包内版本 → 字节级重拷（升级即重置为最新默认；
      用户自定义请经 WebUI 导出备份，G5 提供导出）；
    - 一致 → 保留现有文件（不动用户数据）。
    返回动作："copied" | "version_reset" | "corrupt_reset" | "kept"。

    Round 32 修复（H3）：**解析失败时先改名留档再重拷**。旧实现对
    `JSONDecodeError` 直接 `pass` 走重拷，于是「文件被写坏」和「版本升级」
    结果一样：管理员的自定义内容被出厂内容覆盖，且不留任何痕迹。
    现在区分两种情况：解析失败 → `.corrupt-<时间戳>` 留档 + `corrupt_reset`。
    编码用 `utf-8-sig` 兼容 Windows 编辑器写入的 BOM。
    """
    data = normalize_safe_path(data_path)
    bundled = normalize_safe_path(bundled_path)
    if not data.exists():
        copy_bundled_file(data, bundled)
        return "copied"
    data_version = ""
    try:
        data_version = str(
            json.loads(data.read_text(encoding="utf-8-sig")).get("defaults_version") or ""
        )
    except (json.JSONDecodeError, UnicodeDecodeError):
        # 数据事故：原文件可能含管理员唯一的内容，不能被重拷悄悄覆盖。
        stamp = time.strftime("%Y%m%d-%H%M%S")
        try:
            os.replace(data, data.with_name(f"{data.name}.corrupt-{stamp}"))
        except OSError:
            pass  # 留档失败也不能让加载挂掉
        copy_bundled_file(data, bundled)
        return "corrupt_reset"
    if data_version != bundled_defaults_version(bundled):
        copy_bundled_file(data, bundled)
        return "version_reset"
    return "kept"


# ── JSONL 日志（轮转 + 字段白名单）────────────────────────────────


class JsonlLog:
    """按行追加的结构化日志，超限轮转：active → .1 → .2 → .3（超过保留数删除最旧）。

    allowed_fields 非空时，record 含白名单之外的键立即抛错且不落盘——这是
    P0「日志无模型自由文本」的结构性闸门：调用方只能提供白名单字段。
    """

    def __init__(
        self,
        path: Path | str,
        *,
        rotate_bytes: int = LOG_ROTATE_BYTES,
        keep: int = LOG_KEEP_ROTATIONS,
        allowed_fields: set[str] | None = None,
    ) -> None:
        self._path = normalize_safe_path(path)
        self._rotate_bytes = rotate_bytes
        self._keep = keep
        self._allowed_fields = allowed_fields
        self._lock = asyncio.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _rotated_path(self, index: int) -> Path:
        return self._path.with_name(self._path.stem + "." + str(index) + self._path.suffix)

    async def write(self, record: dict[str, Any]) -> None:
        if self._allowed_fields is not None:
            unknown = set(record) - self._allowed_fields
            if unknown:
                raise ValueError(f"日志字段不在白名单内: {sorted(unknown)}")
        line = json.dumps(record, ensure_ascii=False)
        async with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # ASYNC230 已知取舍：单行追加（<1KB）阻塞耗时微秒级，不值得 to_thread 往返；
            # 批量/大写入走 atomic_write_bytes 的线程池路径。
            with open(self._path, "a", encoding="utf-8") as fh:  # noqa: ASYNC230
                fh.write(line + "\n")
                fh.flush()
            if self._path.exists() and self._path.stat().st_size >= self._rotate_bytes:
                self._rotate()

    def _rotate(self) -> None:
        # 从最旧开始逐级右移：.3 删除、.2→.3、.1→.2、active→.1
        oldest = self._rotated_path(self._keep)
        if oldest.exists():
            oldest.unlink()
        for index in range(self._keep - 1, 0, -1):
            src = self._rotated_path(index)
            if src.exists():
                os.replace(src, self._rotated_path(index + 1))
        if self._path.exists():
            os.replace(self._path, self._rotated_path(1))

    def read_all(self) -> list[dict[str, Any]]:
        """读取 active + 全部轮转文件的记录（按产生顺序），供诊断/测试。"""
        records: list[dict[str, Any]] = []
        sources = [self._rotated_path(i) for i in range(self._keep, 0, -1)]
        sources.append(self._path)
        for source in sources:
            if not source.exists():
                continue
            for line in source.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        return records

    def rotated_files(self) -> list[Path]:
        return [p for p in (self._rotated_path(i) for i in range(1, self._keep + 1)) if p.exists()]
