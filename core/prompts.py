"""提示词库：defaults/prompts.json 的加载、版本迁移、恢复默认与严格渲染。

与 PersonaTexts 同构，差异：渲染 allow_braces=True（提示词中 JSON 示例的
字面花括号合法，{{…}} 转义占位符经 Formatter 正确处理）；不做什么
"花括号残留"检查——提示词不是玩家可见面。

Round 8 B1 预设结构：数据模型 {defaults_version, active, presets: {名: {键: 条目}}}。
兼容读取旧扁平结构（顶层 prompts）→ 自动搬进 presets["基础"] 并激活，
用户编辑零丢失；bundle 版本号未随结构升（结构迁移按形状识别，不触发字节级重拷）。
"""

from __future__ import annotations

import copy
import json
import re
from contextlib import suppress
from pathlib import Path
from typing import Any, ClassVar

from .constants import PROMPTS_FILE
from .sigil import migrate_command_sigil
from .storage import (
    atomic_write_json,
    bundled_defaults_version,
    copy_bundled_file,
    ensure_bundled_file,
    load_json,
    normalize_safe_path,
)
from .texts import render_strict, template_fields

_DEFAULTS_DIR = Path(__file__).resolve().parent.parent / "defaults"


class PromptsLib:
    """prompts.json 的运行时视图（预设结构）：键读写一律作用于当前激活预设。"""

    DEFAULT_PRESET = "基础"
    _PRESET_NAME_RE = re.compile(r"^[\w\-\u4e00-\u9fff]{1,24}$")

    def __init__(self, data_path: Path | str) -> None:
        self._path = normalize_safe_path(data_path)
        self._bundled = _DEFAULTS_DIR / PROMPTS_FILE
        self._data: dict[str, Any] = {}

    async def load(self) -> str:
        action = ensure_bundled_file(self._path, self._bundled)
        self._data = load_json(self._path, default={}) or {}
        if self._is_legacy(self._data):
            # Round 8 B1：旧扁平结构 → 预设结构，整体搬进「基础」预设（编辑零丢失）
            self._data = self._migrate_legacy(self._data)
            atomic_write_json(self._path, self._data)
            action = "preset_migrated"
        if self._merge_missing_bundled_keys():
            # Round 19：包内新增键补进本地（不升版本号的非破坏迁移，Round 8 B1 先例——
            # 升版本 = 字节级重拷，会把管理员对旧键的改写全部抹掉）
            atomic_write_json(self._path, self._data)
            action = "keys_merged"
        repaired = self._repair_literal_count_placeholders()
        if repaired:
            action = "placeholders_repaired"
        if self._migrate_command_sigil():
            action = "sigil_migrated"
        return action

    def _migrate_command_sigil(self) -> bool:
        """Round 24：把提示词模板里作为指令起手的 `/词` 换成 `%词`。

        存量部署的 `persona_texts_gen` 里写着「③所有命令词（如 /帮助 /开汤 /提示）」，
        人设生成会把这句话喂给模型——不改的话，模型产出的新文案会继续教旧符号。

        只动「词首位置的指令词」：`汤面/提示/指引`（并列分隔）与 `A/B` 之类正文
        斜杠原样保留。改前留 `.bak-sigil` 快照（每次覆盖），无改动不写盘（幂等）。
        """
        raw_before = self._path.read_text(encoding="utf-8") if self._path.exists() else ""
        changed = False
        for entries in self._presets().values():
            if not isinstance(entries, dict):
                continue
            for entry in entries.values():
                if not isinstance(entry, dict):
                    continue
                template = entry.get("template")
                if not isinstance(template, str):
                    continue
                migrated = migrate_command_sigil(template)
                if migrated != template:
                    entry["template"] = migrated
                    changed = True
        if changed:
            backup = self._path.with_suffix(self._path.suffix + ".bak-sigil")
            with suppress(OSError):
                backup.write_text(raw_before, encoding="utf-8")
            atomic_write_json(self._path, self._data)
        return changed

    # 条数占位符的修复表：(提示词键, 占位符名)
    _COUNT_PLACEHOLDERS: ClassVar[dict[str, str]] = {
        "field_hints": "hint_limit",
        "field_guidances": "guidance_limit",
    }
    _LITERAL_COUNT_RE = re.compile(r"(不超过\s*)\d+(\s*条)")

    def _repair_literal_count_placeholders(self) -> bool:
        """Round 23 追补：把存量模板里写死的条数换成占位符。

        为什么需要：`keys_merged` 只补缺键、绝不覆盖已有正文，而 Round 4 时代的
        `field_hints`/`field_guidances` 默认模板把条数写成了字面量（「不超过5条」）。
        结果 `[game].hint_limit` 改了也进不了提示词——用户报的「条数写死」正是这一层。

        只做定点替换（`不超过 N 条` → `不超过 {占位符} 条`），并同步 variables 清单，
        其余文字与用户改写原样保留；改前留 `.bak-limits` 备份。幂等：无字面量则不动。
        """
        before = json.dumps(self._data, ensure_ascii=False, indent=2) + "\n"
        changed = False
        for entries in self._presets().values():
            if not isinstance(entries, dict):
                continue
            for key, placeholder in self._COUNT_PLACEHOLDERS.items():
                entry = entries.get(key)
                if not isinstance(entry, dict):
                    continue
                template = str(entry.get("template") or "")
                if not template or f"{{{placeholder}}}" in template:
                    continue  # 没模板，或已是占位符
                def _swap(match: re.Match[str], name: str = placeholder) -> str:
                    return f"{match.group(1)}{{{name}}}{match.group(2)}"

                repaired, count = self._LITERAL_COUNT_RE.subn(_swap, template)
                if not count:
                    continue
                entry["template"] = repaired
                declared = entry.get("variables")
                if not isinstance(declared, list):
                    declared = []
                if placeholder not in declared:
                    declared.append(placeholder)
                entry["variables"] = declared
                changed = True
        if changed:
            backup = self._path.with_suffix(self._path.suffix + ".bak-limits")
            try:
                backup.write_text(before, encoding="utf-8")
            except OSError:
                pass  # 备份失败不阻断修复（数据文件本身仍走原子写）
            atomic_write_json(self._path, self._data)
        return changed

    def _merge_missing_bundled_keys(self) -> bool:
        """包内新增键补进所有预设：只【补缺】，本地已有键（含用户改写版）原样保留。

        缺失键多为代码必需的新流水线模板（缺了生成直接 TemplateError）；补缺是
        幂等的，无缺不做任何写入。返回是否发生补缺。
        """
        bundled = self._bundled_entries()
        if not bundled:
            return False
        changed = False
        for entries in self._presets().values():
            if not isinstance(entries, dict):
                continue
            for key, entry in bundled.items():
                if key not in entries:
                    entries[key] = copy.deepcopy(entry)
                    changed = True
        return changed

    # ── 结构兼容 ──────────────────────────────────────────────

    @staticmethod
    def _is_legacy(data: dict[str, Any]) -> bool:
        return "prompts" in data and "presets" not in data

    def _migrate_legacy(self, data: dict[str, Any]) -> dict[str, Any]:
        return {
            "defaults_version": str(data.get("defaults_version") or self.defaults_version),
            "active": self.DEFAULT_PRESET,
            "presets": {self.DEFAULT_PRESET: dict(data.get("prompts") or {})},
        }

    # ── 预设视图与操作 ────────────────────────────────────────

    def _presets(self) -> dict[str, dict[str, Any]]:
        presets = self._data.get("presets")
        return presets if isinstance(presets, dict) else {}

    def _active_name(self) -> str:
        presets = self._presets()
        active = str(self._data.get("active") or "")
        if active in presets:
            return active
        if self.DEFAULT_PRESET in presets:
            return self.DEFAULT_PRESET
        return next(iter(presets), "")

    def _entries(self) -> dict[str, Any]:
        return self._presets().get(self._active_name()) or {}

    def entries_of(self, name: str = "") -> dict[str, Any]:
        """Round 9：读取【指定预设】的键记录（空名或未知名 → 回退激活预设）。

        预设切换必须能看内容——此前编辑器只读激活预设，切到别的预设一片空白，
        等于"能建不能编辑"。
        """
        presets = self._presets()
        target = name if name in presets else self._active_name()
        return dict(presets.get(target) or {})

    def active_preset(self) -> str:
        return self._active_name()

    def presets(self) -> dict[str, int]:
        """全部预设（名字 → 键数）；ts_prompts_get / ts_preset_op 下发用。"""
        return {name: len(v) for name, v in sorted(self._presets().items()) if isinstance(v, dict)}

    @classmethod
    def _check_name(cls, name: str) -> str:
        cleaned = str(name or "").strip()
        if not cls._PRESET_NAME_RE.fullmatch(cleaned):
            raise ValueError("预设名只能用 1–24 个汉字、字母、数字、连字符或下划线，中间不能有空格")
        return cleaned

    def create_preset(self, name: str) -> None:
        """新建预设：以当前激活预设的内容为模板（另存为），随后可逐键改。"""
        cleaned = self._check_name(name)
        presets = self._presets()
        if cleaned in presets:
            raise ValueError(f"预设「{cleaned}」已经存在，换个名字吧。")
        presets[cleaned] = copy.deepcopy(self._entries())
        self._data["presets"] = presets
        atomic_write_json(self._path, self._data)

    def rename_preset(self, old: str, new: str) -> None:
        presets = self._presets()
        cleaned = self._check_name(new)
        if old not in presets:
            raise ValueError(f"预设「{old}」不存在，可能刚被删除。")
        if cleaned != old and cleaned in presets:
            raise ValueError(f"预设「{cleaned}」已经存在，换个名字吧。")
        renamed = {(cleaned if key == old else key): value for key, value in presets.items()}
        self._data["presets"] = renamed
        if self._data.get("active") == old:
            self._data["active"] = cleaned
        atomic_write_json(self._path, self._data)

    def delete_preset(self, name: str) -> None:
        """Round 10：唯一硬保护 = 启用中的预设不可删；内置「基础」非启用时也可删。"""
        presets = self._presets()
        if name not in presets:
            raise ValueError(f"预设不存在: {name}")
        if name == self._data.get("active"):
            raise ValueError(f"「{name}」正在启用中，不能删除。请先把别的设为启用。")
        if len(presets) <= 1:
            raise ValueError("至少要保留一个预设，不能全部删光。")
        presets.pop(name)
        atomic_write_json(self._path, self._data)

    def set_active(self, name: str) -> None:
        if name not in self._presets():
            raise ValueError(f"预设不存在: {name}")
        self._data["active"] = name
        atomic_write_json(self._path, self._data)

    # ── 键级操作（作用于激活预设）─────────────────────────────

    def _bundled_entries(self) -> dict[str, Any]:
        bundled = load_json(self._bundled, default={}) or {}
        if isinstance(bundled.get("presets"), dict):
            return bundled["presets"].get(self.DEFAULT_PRESET) or {}
        return bundled.get("prompts") or {}

    @classmethod
    def bundled_prompt_entries(cls) -> dict[str, Any]:
        """包内默认提示词键集（供 catalog 派生展示元数据，不读用户数据）。"""
        bundled = load_json(_DEFAULTS_DIR / PROMPTS_FILE, default={}) or {}
        if isinstance(bundled.get("presets"), dict):
            return bundled["presets"].get(cls.DEFAULT_PRESET) or {}
        return bundled.get("prompts") or {}

    def restore_key(self, key: str, preset: str = "") -> bool:
        """把指定预设中的单个键从包内 defaults 原值还原（Round 4 B2 作用域修复）。

        preset 为空 ⇒ 激活预设（Round 10：查看非启用预设时也可定点还原）。
        只影响该键、其余键不动；返回 False 表示 defaults 中没有该键（自定义新键无法还原）。
        """
        entry = self._bundled_entries().get(key)
        if entry is None:
            return False
        presets = self._presets()
        target = preset if preset in presets else (self._active_name() or self.DEFAULT_PRESET)
        self._data.setdefault("presets", {}).setdefault(target, {})[key] = copy.deepcopy(entry)
        self._data.setdefault("defaults_version", bundled_defaults_version(self._bundled))
        atomic_write_json(self._path, self._data)
        return True

    def reset_preset(self, name: str) -> None:
        """Round 10：把指定预设的全部键还原为内置默认（其余预设不动）。

        还原内容 = 包内出厂「基础」键集（该预设原有的非出厂键会被覆盖掉）；
        启用中的预设也允许整组还原（用户新规则：仅删除受启用保护）。
        """
        presets = self._presets()
        if name not in presets:
            raise ValueError(f"预设「{name}」不存在，可能刚被删除。")
        bundled = self._bundled_entries()
        if not bundled:
            raise ValueError("内置默认中没有键集，无法整组还原")
        presets[name] = copy.deepcopy(bundled)
        self._data["presets"] = presets
        atomic_write_json(self._path, self._data)

    def reset(self) -> None:
        """恢复默认：与包内 defaults/prompts.json 逐字节相等（G4 门禁）。"""
        copy_bundled_file(self._path, self._bundled)
        self._data = load_json(self._path, default={}) or {}

    def save_data(self, data: dict[str, Any]) -> None:
        """管理员确认保存（WebUI 编辑结果）：JSON 结构校验后原子落盘（含写后回读）。"""
        if self._is_legacy(data):
            data = self._migrate_legacy(data)
        presets = data.get("presets")
        if not isinstance(presets, dict) or not presets:
            raise TypeError("缺少 presets record")
        for name, entries in presets.items():
            if not isinstance(entries, dict):
                raise TypeError(f"预设 {name} 的键记录不是对象")
        data.setdefault("defaults_version", bundled_defaults_version(self._bundled))
        active = str(data.get("active") or "")
        data["active"] = active if active in presets else next(iter(presets))
        atomic_write_json(self._path, data)
        self._data = data

    def save_active_entries(self, entries: dict[str, Any], active_name: str = "") -> None:
        """Round 8 B1：页面只持有【激活预设】的键集——保存时只覆盖该预设，
        其余预设原样保留（页面上其它预设只有键数、没有全文，绝不能被整包覆盖）。"""
        if not isinstance(entries, dict) or not entries:
            raise TypeError("缺少 prompts 键记录")
        presets = self._presets()
        target = active_name if active_name in presets else self._active_name()
        if not target:
            raise TypeError("缺少 presets record")
        presets[target] = entries
        self._data["presets"] = presets
        self._data.setdefault("defaults_version", bundled_defaults_version(self._bundled))
        atomic_write_json(self._path, self._data)

    @property
    def defaults_version(self) -> str:
        return bundled_defaults_version(self._bundled)

    def _entry(self, key: str) -> dict[str, Any]:
        entry = self._entries().get(key)
        if isinstance(entry, dict):
            return entry
        # 本地缺键（如 load 补缺尚未落盘的运行中视图）→ 回退包内默认，生成不被卡死
        bundled = self._bundled_entries().get(key)
        return bundled if isinstance(bundled, dict) else {}

    def template(self, key: str) -> str:
        return str(self._entry(key).get("template") or "")

    def variables(self, key: str) -> list[str]:
        declared = self._entry(key).get("variables")
        if isinstance(declared, list):
            return [str(v) for v in declared]
        return sorted(template_fields(self.template(key)))

    def description(self, key: str) -> str:
        return str(self._entry(key).get("description") or "")

    def keys(self) -> list[str]:
        return sorted(self._entries())

    def render(self, key: str, **variables: Any) -> str:
        """严格渲染（allow_braces=True：提示词字面花括号合法）。"""
        return render_strict(self.template(key), variables, template_key=key, allow_braces=True)
