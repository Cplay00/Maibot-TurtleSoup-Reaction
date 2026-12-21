"""题库持久化：文件夹（世界观容器）与题目的 CRUD + 输入校验。

存储文件 bank.json（{"version":1, "folders":[…]}）；文件夹与题目序号均为
动态编号（列表顺序即序号，不落盘）——删除后自动重排，玩家侧 "n-m" 编号
在每次查询时生成。

可调阈值不在此硬编码：hint_limit / guidance_limit / clear_default_ratio
由 plugin.py 装配时从 config 传入（COOP §3.3）。
"""

from __future__ import annotations

import asyncio
import math
import re
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .storage import (
    atomic_write_json,
    finish_write,
    load_json_or_quarantine,
    normalize_safe_path,
)

_BANK_FORMAT_VERSION = 1


class Puzzle(BaseModel):
    """一道海龟汤题。"""

    model_config = ConfigDict(extra="forbid")

    puzzle_id: str = Field(
        default="",
        description="稳定 id（批 B）：对局绑定它而非列表编号，避免管理员增删题目导致静默换题",
    )
    title: str = Field(description="题目标题")
    surface: str = Field(description="汤面（真题目）")
    key_clues: list[str] = Field(default_factory=list, description="关键线索（条数不限）")
    hints: list[str] = Field(default_factory=list, description="提示（≤hint_limit，单句）")
    guidances: list[str] = Field(default_factory=list, description="指引（≤guidance_limit，单句）")
    answer_type: Literal["story", "choice"] = Field(default="story", description="答案类型（剧情/选择）")
    answer_text: str = Field(default="", description="汤底（答案）正文（story）；choice 时为正确选项串")
    answer_options: list[str] = Field(default_factory=list, description="choice 型的选项列表（≥2）")
    clear_threshold: int | None = Field(
        default=None,
        description="通关阈值（已确认关键线索数）；None = 用 clear_default_ratio 动态计算",
    )


class Folder(BaseModel):
    """题目文件夹：某类题目的集合，承载世界观架构、剧情结构与题目背景。"""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(description="文件夹标题")
    background: str = Field(default="", description="故事背景与世界观（整段，会喂给 AI 出题）")
    world_rules: str = Field(default="", description="兼容保留字段（新写入不再使用；历史数据读取时并入背景展示）")
    puzzles: list[Puzzle] = Field(default_factory=list, description="题目列表（顺序即编号）")


# ── Round 13：选择型题目的选项解析（把「玩家发的一句话」映射到选项下标）──
# 这里只做文本对齐，不含玩家可见文案（选项文字来自题库数据）。
_OPTION_SPLIT_RE = re.compile(r"[、,，;；/／|]+")
_OPTION_PREFIX_RE = re.compile(r"^(?:选项|答案|我选|我猜|选|我觉得|我认为|我感觉|可能是|应该是)\s*[:：是]?\s*")
_OPTION_SUFFIX_RE = re.compile(r"(?:吧|啊|呢|呀|啦)+$")
_OPTION_STRIP_CHARS = " \t\r\n。.！!、,，;；:：\"'“”‘’「」【】()（）"


def normalize_option(text: str) -> str:
    """选项比较口径：去首尾空白与常见标点、忽略内部空白（全角空格同样处理）。"""
    return re.sub(r"[\s\u3000]+", "", str(text).strip(_OPTION_STRIP_CHARS))


def match_option_index(text: str, options: list[str]) -> int | None:
    """玩家发言 → 选项下标（0 起）。识别四种写法：``1`` / ``A`` / ``选项2`` / 选项原文。

    先认「纯数字/单字母」，再认「去除作答前后缀后与选项原文严格相等」。
    都对不上返回 None（调用方按普通提问处理，不硬判）。

    安全红线：绝不得做无条件子串包含（norm in target）——当选项为短词（如人名「白音」）时，
    玩家「白音去过现场吗？」这类的正常提问会被全部误判为作答。
    """
    if not options:
        return None
    raw = str(text).strip()
    cleaned = _OPTION_PREFIX_RE.sub("", raw).strip(_OPTION_STRIP_CHARS)
    if not cleaned:
        return None
    if cleaned.isdecimal():
        try:
            index = int(cleaned) - 1
        except ValueError:
            return None
        return index if 0 <= index < len(options) else None
    if len(cleaned) == 1 and ("Ａ" <= cleaned <= "Ｚ" or "ａ" <= cleaned <= "ｚ"):
        cleaned = chr(ord(cleaned) - ord("Ａ") + ord("A"))
    if len(cleaned) == 1 and cleaned.isascii() and cleaned.isalpha():
        index = ord(cleaned.upper()) - ord("A")
        return index if 0 <= index < len(options) else None
    # 去首尾作答前后缀（「我觉得是他自己摔死的吧」→「他自己摔死的」）后精确比对
    de_suffixed = _OPTION_SUFFIX_RE.sub("", cleaned).strip(_OPTION_STRIP_CHARS)
    target = normalize_option(de_suffixed or cleaned)
    if not target:
        return None
    for index, option in enumerate(options):
        if normalize_option(option) == target:
            return index
    return None


def correct_option_index(puzzle: Puzzle) -> int | None:
    """正确选项下标：由 answer_text 与选项逐字比对得出（保存时已保证能对上）。"""
    target = normalize_option(puzzle.answer_text)
    if not target:
        return None
    for index, option in enumerate(puzzle.answer_options):
        if normalize_option(option) == target:
            return index
    return None


def split_option_text(text: str) -> list[str]:
    """把「甲、乙、丙」拆成选项列表（AI 草稿兜底解析）；拆不出 ≥2 项返回空列表。"""
    parts = [part.strip() for part in _OPTION_SPLIT_RE.split(str(text)) if part.strip()]
    return parts if len(parts) >= 2 else []


class PuzzleBank:
    """bank.json 的内存视图 + CRUD；每次变更原子落盘，读操作无锁。"""

    def __init__(
        self,
        path: Path | str,
        *,
        hint_limit: int,
        guidance_limit: int,
        clear_default_ratio: float,
    ) -> None:
        self._path = normalize_safe_path(path)
        self._hint_limit = hint_limit
        self._guidance_limit = guidance_limit
        self._clear_default_ratio = clear_default_ratio
        self._folders: list[Folder] = []
        self._positions: dict[str, tuple[int, int]] = {}
        self._revision = uuid.uuid4().hex
        self._lock = asyncio.Lock()

    def bind_limits(self, *, hint_limit: int, guidance_limit: int,
                    clear_default_ratio: float) -> None:
        """配置热更新入口：上限与通关比例在运行期可改。

        Round 23：原先这三个值只在 `__init__` 时读一次，`on_config_update` 又不重建
        PuzzleBank ⇒ 用户改 `[game].hint_limit` / `guidance_limit` **永远不生效**
        （保存与生成仍按旧上限校验，表现就是「写死了」）。
        """
        self._hint_limit = hint_limit
        self._guidance_limit = guidance_limit
        self._clear_default_ratio = clear_default_ratio

    # ── 装载与落盘 ────────────────────────────────────────────

    async def load(self) -> str:
        """装载题库；损坏文件改名留档后以空题库启动（批 A #5）。

        返回非空字符串 = 发生了容错（调用方据此告警）。
        """
        async with self._lock:
            raw, note = load_json_or_quarantine(
                self._path, default={"version": _BANK_FORMAT_VERSION, "folders": []}
            )
            folders_raw = (raw or {}).get("folders", []) if isinstance(raw, dict) else []
            # 结构合法但单条记录不合法（字段改名/手改坏）同样不能让插件起不来：
            # 跳过坏条目、保留好条目，比整个题库不可用更接近用户预期。
            folders: list[Folder] = []
            skipped = 0
            for item in folders_raw:
                try:
                    folders.append(Folder.model_validate(item))
                except ValidationError:
                    skipped += 1
            self._folders = folders
            self._revision = uuid.uuid4().hex
            if skipped:
                extra = f"；跳过 {skipped} 个无法解析的题册"
                note = (note + extra) if note else f"{self._path.name} 有 {skipped} 个题册解析失败，已跳过"
            # 批 B：给存量题目补发稳定 id（旧 bank.json / 手工导入都没有）。
            # ⚠️ 必须**立刻落盘**：真机实测 bank.json 可能几天不被写（管理员不保存
            # 题目），而 groups.json 里的对局已经绑定了内存里那个 id。一旦宿主重启，
            # 磁盘上的题库没有 id ⇒ 全部对局被判失效（玩家看到"题目不存在"）。
            assigned = self._ensure_puzzle_ids()
            self._reindex()
            if assigned:
                await self._save()
                note = (note + "；" if note else "") + f"已为 {assigned} 道题补发并写入稳定 id"
            return note

    def _ensure_puzzle_ids(self) -> int:
        """为缺失 puzzle_id 的题目补发 id；同时清理重复 id（手改/拷贝造成）。

        返回被改动的题目数量；0 表示无需改动（调用方据此决定是否落盘）。
        """
        seen: set[str] = set()
        assigned = 0
        for folder in self._folders:
            for puzzle in folder.puzzles:
                current = str(puzzle.puzzle_id or "").strip()
                if not current or current in seen:
                    current = self.new_puzzle_id()
                    while current in seen:  # 12 位十六进制，碰撞概率可忽略，但仍要闭环
                        current = self.new_puzzle_id()
                    puzzle.puzzle_id = current
                    assigned += 1
                seen.add(current)
        return assigned

    @property
    def revision(self) -> str:
        return self._revision

    def _check_revision(self, expected_revision: str | None) -> None:
        if expected_revision is not None and expected_revision != self._revision:
            raise ValueError("题库已变更，请刷新题库并重新选择后再试")

    def _reindex(self) -> None:
        self._positions = {
            puzzle.puzzle_id: (folder_no, puzzle_no)
            for folder_no, folder in enumerate(self._folders, 1)
            for puzzle_no, puzzle in enumerate(folder.puzzles, 1)
        }

    async def _commit(self) -> None:
        self._reindex()
        self._revision = uuid.uuid4().hex
        await self._save()

    async def _save(self) -> None:
        atomic_write_json(self._path, self.export())

    # ── 查询（动态编号）────────────────────────────────────────

    def folder_count(self) -> int:
        return len(self._folders)

    def list_folders(self) -> list[dict[str, Any]]:
        return [
            {"no": index + 1, "title": folder.title, "puzzle_count": len(folder.puzzles)}
            for index, folder in enumerate(self._folders)
        ]

    def get_folder(self, folder_no: int) -> Folder | None:
        index = folder_no - 1
        if 0 <= index < len(self._folders):
            return self._folders[index]
        return None

    def get_puzzle(self, folder_no: int, puzzle_no: int) -> Puzzle | None:
        folder = self.get_folder(folder_no)
        if folder is None:
            return None
        index = puzzle_no - 1
        if 0 <= index < len(folder.puzzles):
            return folder.puzzles[index]
        return None

    # ── 批 B：位置编号 → 稳定 id ──────────────────────────────
    # 状态里存的是「第几册第几题」这种**位置编号**，而编号是列表顺序算出来的。
    # 管理员在 WebUI 删一道题或一册书，后面所有编号都会前移，于是正在进行的对局
    # 会**静默指向另一道题**（实测：玩 B 题时删掉 A 题 → 判定用的汤底变成 C 的），
    # 判定、%答案、%提示 全部拿错题，且没有任何报错。
    #
    # 修法：给每道题一个稳定 `puzzle_id`（列表顺序之外的身份）。对局绑定 id，
    # 位置编号只用于展示。id 缺失（旧 bank.json / 手工导入）时在 load/import
    # 时补发，因此不需要用户重建题库，也不需要手改任何文件。
    #
    # 为什么不选"内容签名"：题目被管理员修正错别字（汤面/标题）时签名会变，
    # 从而把一局正常进行的游戏判死；id 不受文本编辑影响。

    def resolve_active_puzzle(self, folder_no: int | None, puzzle_no: int | None,
                              puzzle_id: str) -> tuple[Puzzle | None, str]:
        """解析当前对局的题目；返回 (题目, 失效原因)。

        - 有 `puzzle_id`：按 id 全局查找（无视编号重排）。
        - 无 `puzzle_id`（升级前存下的旧对局）：退回位置查找，行为与升级前一致。

        失效原因（非空即表示这一局已不能继续）：
        - ``"missing"``：题目确实已不存在（被管理员删除）。
        - ``"drift"``：位置编号还在，但已经不是开局那道题**且旧状态没有 id 可比**
          ——这是不可判定的情形，按"这一局已失效"处理，绝不静默换题。
        """
        if puzzle_id:
            puzzle = self.find_puzzle_by_id(puzzle_id)
            return (puzzle, "") if puzzle is not None else (None, "missing")
        puzzle = self.get_puzzle(folder_no or 0, puzzle_no or 0)
        if puzzle is None:
            return None, "missing"
        return puzzle, ""

    def folder_number(self, source: Folder | None) -> int:
        return next((i for i, folder in enumerate(self._folders, 1) if folder is source), 0)

    def find_puzzle_by_id(self, puzzle_id: str) -> Puzzle | None:
        position = self.locate_puzzle(puzzle_id)
        return self.get_puzzle(*position) if position else None

    def locate_puzzle(self, puzzle_id: str) -> tuple[int, int] | None:
        """按稳定 id 反查当前册号和题号，均从 1 开始。"""
        return self._positions.get(puzzle_id) if puzzle_id else None

    @staticmethod
    def new_puzzle_id() -> str:
        """新题目的稳定 id（12 位十六进制；与 WebUI task_id 同风格）。"""
        return uuid.uuid4().hex[:12]

    def list_puzzles(self, folder_no: int) -> list[dict[str, Any]]:
        folder = self.get_folder(folder_no)
        if folder is None:
            return []
        return [
            {"no": f"{folder_no}-{index + 1}", "title": puzzle.title}
            for index, puzzle in enumerate(folder.puzzles)
        ]

    def default_clear_threshold(self, puzzle: Puzzle) -> int:
        """通关阈值缺省值：ceil(clear_default_ratio × 关键线索数)，至少 1。"""
        return max(1, math.ceil(self._clear_default_ratio * len(puzzle.key_clues)))

    def effective_clear_threshold(self, puzzle: Puzzle) -> int:
        if puzzle.clear_threshold is None:
            return self.default_clear_threshold(puzzle)
        # 旧题库可能存有超出线索数的阈值，运行时兜底，不改写原题。
        return min(puzzle.clear_threshold, max(1, len(puzzle.key_clues)))

    def validate_puzzle_data(self, data: dict[str, Any]) -> Puzzle:
        """公开校验入口（WebUI 导入/保存前预检；与 add_puzzle/update_puzzle 同一规则）。"""
        return self._validate_puzzle_data(dict(data))

    def export(self) -> dict[str, Any]:
        """题库全量导出（WebUI Blob 下载用；不含任何配置/密钥）。"""
        return {
            "version": _BANK_FORMAT_VERSION,
            "folders": [folder.model_dump(mode="json") for folder in self._folders],
        }

    # ── 校验 ──────────────────────────────────────────────────

    def _validate_puzzle_data(self, data: dict[str, Any]) -> Puzzle:
        try:
            puzzle = Puzzle.model_validate(data)
        except ValidationError as exc:
            raise ValueError(f"题目字段校验失败: {exc}") from exc
        if not puzzle.title.strip():
            raise ValueError("题目标题不能为空")
        if not puzzle.surface.strip():
            raise ValueError("汤面不能为空")
        if not puzzle.key_clues or any(not clue.strip() for clue in puzzle.key_clues):
            raise ValueError("关键线索必须至少 1 条且非空")
        if len(puzzle.hints) > self._hint_limit:
            raise ValueError(f"提示条数超限（≤{self._hint_limit}）")
        if len(puzzle.guidances) > self._guidance_limit:
            raise ValueError(f"指引条数超限（≤{self._guidance_limit}）")
        for label, items in (("提示", puzzle.hints), ("指引", puzzle.guidances)):
            for item in items:
                if not item.strip() or "\n" in item:
                    raise ValueError(f"{label}每条必须为非空单句（不允许换行）")
        if puzzle.answer_type == "story" and not puzzle.answer_text.strip():
            raise ValueError("story 型汤底必须提供 answer_text")
        if puzzle.answer_type == "choice":
            if len(puzzle.answer_options) < 2 or any(not opt.strip() for opt in puzzle.answer_options):
                raise ValueError("choice 型汤底必须提供 ≥2 个非空选项")
            if not puzzle.answer_text.strip():
                raise ValueError("choice 型汤底必须提供 answer_text（正确选项）")
            # Round 13：正确答案必须能对上某个选项，否则玩家选中了也判不出对错
            if correct_option_index(puzzle) is None:
                raise ValueError(
                    "选择题的 answer_text 必须与其中一个选项完全一致（它是『哪个选项正确』的唯一依据）"
                )
        if puzzle.clear_threshold is not None and not 1 <= puzzle.clear_threshold <= len(puzzle.key_clues):
            raise ValueError(f"通关阈值（clear_threshold）必须为 1 到 {len(puzzle.key_clues)} 之间的整数，不能超过关键线索数")
        return puzzle

    def _require_folder(self, folder_no: int) -> Folder:
        folder = self.get_folder(folder_no)
        if folder is None:
            raise ValueError(f"文件夹不存在: {folder_no}")
        return folder

    # ── CRUD（全部原子落盘）───────────────────────────────────

    async def import_folders(self, items: list[Any]) -> int:
        """整批校验，只在一次原子写入成功后发布新题册。"""
        if not items:
            raise ValueError("题库中没有题册，请检查 folders 列表")
        async with self._lock:
            folders = self._folders.copy()
            total = 0
            for no, item in enumerate(items, 1):
                if not isinstance(item, dict):
                    raise TypeError(f"第 {no} 册必须是 JSON 对象")
                title = item.get("title")
                if not isinstance(title, str) or not title.strip():
                    raise ValueError(f"第 {no} 册的标题不能为空")
                puzzles = item.get("puzzles", [])
                if not isinstance(puzzles, list):
                    raise TypeError(f"第 {no} 册的 puzzles 必须是列表")
                folder = Folder(title=title.strip(), background=str(item.get("background") or ""),
                                world_rules=str(item.get("world_rules") or ""))
                for index, data in enumerate(puzzles, 1):
                    if not isinstance(data, dict):
                        raise TypeError(f"第 {no} 册第 {index} 题必须是 JSON 对象")
                    try:
                        puzzle = self._validate_puzzle_data({**data, "puzzle_id": self.new_puzzle_id()})
                    except ValueError as exc:
                        raise ValueError(f"第 {no} 册第 {index} 题：{exc}") from exc
                    folder.puzzles.append(puzzle)
                total += len(puzzles)
                folders.append(folder)

            def write() -> None:
                payload = {"version": _BANK_FORMAT_VERSION, "folders": [f.model_dump(mode="json") for f in folders]}
                atomic_write_json(self._path, payload)

            def publish() -> None:
                self._folders = folders
                self._reindex()
                self._revision = uuid.uuid4().hex

            await finish_write(asyncio.get_running_loop().run_in_executor(None, write), publish)
            return total

    async def add_folder(self, title: str, background: str = "", world_rules: str = "") -> int:
        if not title.strip():
            raise ValueError("文件夹标题不能为空")
        async with self._lock:
            self._folders.append(
                Folder(title=title.strip(), background=background, world_rules=world_rules)
            )
            await self._commit()
            return len(self._folders)

    async def update_folder(
        self,
        folder_no: int,
        *,
        title: str | None = None,
        background: str | None = None,
        world_rules: str | None = None,
        expected_revision: str | None = None,
    ) -> Folder:
        async with self._lock:
            self._check_revision(expected_revision)
            folder = self._require_folder(folder_no)
            if title is not None:
                if not title.strip():
                    raise ValueError("文件夹标题不能为空")
                folder.title = title.strip()
            if background is not None:
                folder.background = background
            if world_rules is not None:
                folder.world_rules = world_rules
            await self._commit()
            return folder

    async def delete_folder(self, folder_no: int) -> None:
        """删除文件夹（连带全部题目）；其余文件夹序号自动重排。

        BUG-G1-1 回归约束：必须按下标删除（del），禁用 list.remove——
        pydantic v2 的 == 是按字段值比较，remove 会误删第一个"值相等"的元素。
        """
        async with self._lock:
            self._require_folder(folder_no)
            del self._folders[folder_no - 1]
            await self._commit()

    async def add_puzzle(
        self, folder_no: int, data: dict[str, Any], *, expected_revision: str | None = None,
    ) -> int:
        """向文件夹追加题目（校验 + 落盘），返回题目数量。"""
        async with self._lock:
            self._check_revision(expected_revision)
            folder = self._require_folder(folder_no)
            payload = dict(data)
            # 批 B：新题一定拿新 id。外部传入的 id 不被信任（导入/粘贴可能带旧 id），
            # 否则两次导入同一批题会出现重复 id，对局绑定就会指向「另一道同 id 的题」。
            payload["puzzle_id"] = self.new_puzzle_id()
            puzzle = self._validate_puzzle_data(payload)
            folder.puzzles.append(puzzle)
            await self._commit()
            return len(folder.puzzles)

    async def archive_live(self, source: Folder | None, puzzle: Puzzle) -> tuple[int, int]:
        """通关后按原册身份收录，原册已被删除时不能写到同编号的新册。"""
        async with self._lock:
            folder_no = self.folder_number(source)
            if source is None or not folder_no or not puzzle.puzzle_id:
                raise ValueError("原题册或题目标识已失效")
            existing = self.locate_puzzle(puzzle.puzzle_id)
            if existing:
                if existing[0] == folder_no and self.get_puzzle(*existing) == puzzle:
                    return existing
                raise ValueError("题目标识冲突")
            saved = self._validate_puzzle_data(puzzle.model_dump())
            source.puzzles.append(saved)
            try:
                await self._commit()
            except (Exception, asyncio.CancelledError):
                source.puzzles.pop()
                self._reindex()
                raise
            return folder_no, len(source.puzzles)

    async def update_puzzle(
        self, folder_no: int, puzzle_no: int, updates: dict[str, Any], *,
        expected_puzzle_id: str | None = None, expected_revision: str | None = None,
    ) -> Puzzle:
        """局部更新题目字段；任何变更都会整体重校验（Puzzle extra=forbid 拒绝未知字段）。

        BUG-G1-2 回归约束：updates 采用【键存在即写入】语义——
        `{"clear_threshold": None}` 表示清空该字段（恢复按 ratio 自动计算），
        不传键则保持不变；两者不得混同。显式 None 传给非 Optional 字段
        （如 title）会被模型校验拒绝。
        """
        async with self._lock:
            self._check_revision(expected_revision)
            folder = self._require_folder(folder_no)
            index = puzzle_no - 1
            if not 0 <= index < len(folder.puzzles):
                raise ValueError(f"题目不存在: {folder_no}-{puzzle_no}")
            current = folder.puzzles[index]
            if expected_puzzle_id is not None and expected_puzzle_id != current.puzzle_id:
                raise ValueError("题目编号已变更，请刷新题库并重新选择题目")
            merged = current.model_dump()
            for key, value in updates.items():  # 键存在即写入（None = 清空，由模型校验把关）
                merged[key] = value
            # 批 B：编辑题目绝不允许改变 id（改了就等于把进行中的对局指向另一道题）。
            # 外部显式传 id 也一律以现值覆盖。
            merged["puzzle_id"] = current.puzzle_id or self.new_puzzle_id()
            updated = self._validate_puzzle_data(merged)
            folder.puzzles[index] = updated
            await self._commit()
            return updated

    async def delete_puzzle(self, folder_no: int, puzzle_no: int) -> None:
        """删除题目；同文件夹内其余题目序号自动重排。"""
        async with self._lock:
            folder = self._require_folder(folder_no)
            index = puzzle_no - 1
            if not 0 <= index < len(folder.puzzles):
                raise ValueError(f"题目不存在: {folder_no}-{puzzle_no}")
            folder.puzzles.pop(index)
            await self._commit()

    async def batch_delete(
        self, kind: str, items: list[Any], *, expected_revision: str | None = None,
    ) -> int:
        """批量删除（Round 4 B1）：先校验全部目标存在，再按序号降序删，最后一次落盘。

        编号即列表顺序（1-based）：必须降序删，否则先删的会让后续下标漂移。
        kind="folders" → items=[no, …]（连带其下全部题目）；
        kind="puzzles" → items=[[folder_no, puzzle_no], …]。
        """
        if kind not in ("folders", "puzzles"):
            raise ValueError(f"未知的批量删除类型: {kind}")
        if not isinstance(items, list):
            raise TypeError("批量删除目标必须是列表")
        if not items:
            return 0
        async with self._lock:
            self._check_revision(expected_revision)
            if kind == "folders":
                if any(type(no) is not int or no < 1 for no in items):
                    raise ValueError("题册编号必须是正整数")
                if len(set(items)) != len(items):
                    raise ValueError("题册编号重复")
                for no in items:
                    self._require_folder(no)
                for no in sorted(items, reverse=True):
                    del self._folders[no - 1]
            else:
                by_folder: dict[int, set[int]] = {}
                for pair in items:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise ValueError("每道题须提供题册编号和题目编号")
                    if any(type(no) is not int or no < 1 for no in pair):
                        raise ValueError("题册和题目编号必须是正整数")
                    folder_no, puzzle_no = pair
                    puzzle_nos = by_folder.setdefault(folder_no, set())
                    if puzzle_no in puzzle_nos:
                        raise ValueError(f"题目编号重复: {folder_no}-{puzzle_no}")
                    if puzzle_no > len(self._require_folder(folder_no).puzzles):
                        raise ValueError(f"题目不存在: {folder_no}-{puzzle_no}")
                    puzzle_nos.add(puzzle_no)
                for folder_no, puzzle_nos in by_folder.items():
                    folder = self._folders[folder_no - 1]
                    for puzzle_no in sorted(puzzle_nos, reverse=True):
                        folder.puzzles.pop(puzzle_no - 1)
            await self._commit()
            return len(items)
