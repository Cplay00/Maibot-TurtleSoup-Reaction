"""人设固定输出词：加载、版本迁移、恢复默认与【严格】占位符渲染。

COOP §3.2：玩家可见的所有文本【只】来自 defaults/persona_texts.json 模板渲染——
本模块是唯一文本出口。代码不得内嵌任何玩家可见文案。

渲染规则：
- 模板占位符缺失 → TemplateError（缺一个变量都不允许把 "{xxx}" 原样发给玩家）；
- 玩家面渲染结果不得残留任何 { 或 }（变量值带入花括号同样算失败）；
- 占位符解析走 string.Formatter（正确处理 {{…}} 转义——prompts 侧模板用）。
"""

from __future__ import annotations

import re
from contextlib import suppress
from pathlib import Path
from string import Formatter
from typing import Any

from .constants import PERSONA_TEXTS_FILE
from .errors import TemplateError
from .sigil import migrate_command_sigil
from .storage import (
    atomic_write_json,
    bundled_defaults_version,
    copy_bundled_file,
    ensure_bundled_file,
    load_json,
    load_json_or_quarantine,
    normalize_safe_path,
)

_DEFAULTS_DIR = Path(__file__).resolve().parent.parent / "defaults"


def _has_content(text: Any) -> bool:
    """模板是否"有内容"：None 与空串/纯空白都算缺。

    Round 32（M6）：WebUI 允许把某个键清空后保存，清空的键必须回退到
    base → default → 出厂文案，而不是把空串渲染成一条空消息。
    """
    return text is not None and bool(str(text).strip())


def template_fields(template: str) -> set[str]:
    """模板声明的占位符集（Formatter 口径：{{…}} 转义不计入）。"""
    return {
        field_name
        for _, field_name, _, _ in Formatter().parse(template)
        if field_name
    }


def render_strict(
    template: str,
    variables: dict[str, Any],
    *,
    template_key: str = "",
    allow_braces: bool = False,
) -> str:
    """严格渲染：占位符缺失即抛 TemplateError（G4 门禁，取代旧 SafeDict 保留语义）。

    allow_braces=False（玩家面默认）：渲染结果残留任何花括号也算失败；
    allow_braces=True（提示词模板）：JSON 示例等字面花括号合法。
    """
    declared = template_fields(template)
    missing = declared - set(variables)
    if missing:
        raise TemplateError(
            "missing_placeholder",
            template_key=template_key,
            missing=",".join(sorted(missing)),
        )
    rendered = template.format_map(dict(variables))
    if not allow_braces and ("{" in rendered or "}" in rendered):
        # 变量值本身带入花括号同样算渲染失败（玩家面禁花括号，G4 覆盖率口径）
        raise TemplateError("brace residue", template_key=template_key)
    return rendered


class PersonaTexts:
    """persona_texts.json 的运行时视图：按 persona 组取模板，严格渲染。"""

    def __init__(self, data_path: Path | str, *, persona: str = "default", bot_name: str = "") -> None:
        self._path = normalize_safe_path(data_path)
        self._bundled = _DEFAULTS_DIR / PERSONA_TEXTS_FILE
        self._persona = persona
        self._bot_name = bot_name
        self._data: dict[str, Any] = {}

    async def load(self) -> str:
        """加载；首启拷贝；版本不一致走【非破坏合并迁移】（Round 8 B3）：
        内置组更新为随包出厂值、用户自建组原样保留、marg 仅当与出厂原样逐键相等才删除。
        JSON 改坏仍按数据事故重置（与旧 ensure 行为一致）。
        Round 24：追加指令起手符号自愈（`/帮助` → `%帮助`），见 _migrate_command_sigil。"""
        if not self._path.exists():
            action = ensure_bundled_file(self._path, self._bundled)  # 首启拷贝
            self._data = load_json(self._path, default={}) or {}
            return action
        # Round 32 修复（H3）：损坏时**改名留档**再重置，而不是静默字节级重拷。
        # 旧实现 `except JSONDecodeError: copy_bundled_file(...)` 会把管理员的
        # 自定义人设整体覆盖为出厂内容，且不留下任何 .bak / .corrupt 文件——
        # 用户唯一的文案资产就这样没了。BOM / GBK / 半写文件都属此列
        # （UnicodeDecodeError 旧实现根本没捕获，会直接让 on_load 失败）。
        data, note = load_json_or_quarantine(self._path, default=None)
        if note:
            # 留档后以出厂文案重建（与旧行为一致的可恢复路径，但多了一份原文件）
            copy_bundled_file(self._path, self._bundled)
            self._data = load_json(self._path, default={}) or {}
            return "corrupt_reset"
        self._data = data or {}
        if str(self._data.get("defaults_version") or "") != bundled_defaults_version(self._bundled):
            self._data = self._merge_migration(self._data)
            atomic_write_json(self._path, self._data)
            action = "version_migrated"
        else:
            action = "kept"
        if self._migrate_command_sigil():
            action = "sigil_migrated"
        return action

    def _migrate_command_sigil(self) -> bool:
        """Round 24：把存量文案里作为指令起手的 `/词` 换成规范符号 `%词`。

        为什么必须在【加载期】做：真机 data_dir 的 persona_texts.json 可能已被用户
        整组改写（如「名侦探雪莉」），部署绝不会覆盖它；文案里若仍教 `/开汤`，
        而帮助页/README 已改教 `%开汤`，玩家就会两套写法混着用。解析层两种符号都收，
        所以这步只影响「教什么」，不会让旧写法失效。

        安全边界：
        - 只替换词首位置的指令词（前一个字符不是汉字/字母/数字）——`汤面/提示/指引`
          这类并列分隔里的斜杠属于正文，绝不改动；
        - 迁移前留 `.bak-sigil` 快照（每次覆盖，供回滚）；
        - 幂等：没有可迁移的 `/指令` 就不写盘。
        """
        raw_before = self._path.read_text(encoding="utf-8") if self._path.exists() else ""
        groups = self._data.get("personas")
        fallbacks = self._data.get("fallbacks")
        changed = False
        for section in [*(groups.values() if isinstance(groups, dict) else []), fallbacks]:
            if not isinstance(section, dict):
                continue
            for key, text in list(section.items()):
                if not isinstance(text, str):
                    continue
                migrated = migrate_command_sigil(text)
                if migrated != text:
                    section[key] = migrated
                    changed = True
        if changed:
            backup = self._path.with_suffix(self._path.suffix + ".bak-sigil")
            with suppress(OSError):
                # 快照必须是【迁移前】的字节（迁移后写盘会覆盖它，回滚就失去意义）
                backup.write_text(raw_before, encoding="utf-8")
            atomic_write_json(self._path, self._data)
        return changed

    def _merge_migration(self, data: dict[str, Any]) -> dict[str, Any]:
        """Round 8 B3 非破坏迁移（绝不做字节级重拷——数据目录里有用户内容）：

        - **已有组一律原样保留**：真机 default 可能已被用户整组改写（名侦探雪莉），
          用户内容是权威，内置组绝不覆盖——出厂新文案经 base（无人物式）与
          restore_key/reset 通道到达用户；
        - 只【补齐】数据目录缺失的内置组（default/base）；
        - marg：仅当与 _legacy.marg 任一版本变体（0.2.0/0.3.0 出厂原样）逐键相等才删
          （多版本变体覆盖「先部署 A 再部署 B」的中间态）；用户编辑过的保留；
        - fallbacks 取出厂值；_legacy 块不落数据目录。
        """
        bundled = load_json(self._bundled, default={}) or {}
        personas = dict(data.get("personas") or {})
        legacy = bundled.get("_legacy") or {}
        variants = legacy.get("marg")
        candidate_variants = [
            v for v in (variants.values() if isinstance(variants, dict) else [variants])
            if isinstance(v, dict)
        ]
        if personas.get("marg") in candidate_variants:
            personas.pop("marg", None)
        for name, entries in (bundled.get("personas") or {}).items():
            if name not in personas or not isinstance(personas.get(name), dict):
                personas[name] = dict(entries or {})
        out = dict(data)
        out["personas"] = personas
        if bundled.get("fallbacks"):
            out["fallbacks"] = bundled["fallbacks"]
        out["defaults_version"] = bundled.get("defaults_version") or out.get("defaults_version")
        out.pop("_legacy", None)
        return out

    def restore_key(self, group: str, key: str) -> bool:
        """把人设输出词的单个键从包内 defaults 原值还原（Round 4 B2 作用域修复）。

        group 可为 personas 组名或 "fallbacks"；只影响该键、其余不动。
        返回 False 表示 defaults 中没有该组/键（自定义新组无法还原）。
        """
        defaults = load_json(self._bundled, default={}) or {}
        if group == "fallbacks":
            source = defaults.get("fallbacks") or {}
            if key not in source:
                return False
            self._data.setdefault("fallbacks", {})[key] = source[key]
        else:
            source = (defaults.get("personas") or {}).get(group)
            current = (self._data.get("personas") or {}).get(group)
            if isinstance(source, dict) and key in source:
                self._data.setdefault("personas", {}).setdefault(group, {})[key] = source[key]
            elif isinstance(current, dict) and key.startswith("live_") and key in self.live_defaults():
                current.pop(key, None)
            else:
                return False
        atomic_write_json(self._path, self._data)
        return True

    def builtin_group(self, group: str) -> dict[str, str]:
        """读包内 defaults 某人设组的原始全文（Round 8 A3：人设生成的基础文案）。

        数据目录里被改过的版本不影响本读取——基础锚点永远是随包出厂值。
        组不存在（如自定义组/被迁移删除的 marg）时回退 base → default；都没有则
        空 dict（调用方按"无基础文案"处理，不阻断生成）。
        """
        defaults = load_json(self._bundled, default={}) or {}
        personas = defaults.get("personas") or {}
        source = personas.get(group) if isinstance(personas.get(group), dict) else None
        if source is None:
            for candidate in ("base", "default"):
                if isinstance(personas.get(candidate), dict):
                    source = personas[candidate]
                    break
            else:
                source = {}
        return {str(k): str(v) for k, v in source.items() if str(v).strip()}

    def live_defaults(self) -> dict[str, str]:
        """旧人设缺少真随机输出词时，编辑器展示与聊天相同的回退文案。"""
        groups = self._data.get("personas") or {}
        defaults = {k: v for k, v in self.builtin_group("default").items() if k.startswith("live_")}
        for name in ("default", "base"):
            section = groups.get(name)
            if isinstance(section, dict):
                defaults.update({k: str(section[k]) for k in defaults if _has_content(section.get(k))})
        return defaults

    def groups(self) -> dict[str, int]:
        """全部人设组（名字 → 键数）；ts_persona_get / ts_preset_op 下发用。"""
        return {
            name: len(v)
            for name, v in sorted((self._data.get("personas") or {}).items())
            if isinstance(v, dict)
        }

    def group_texts(self, name: str = "") -> dict[str, str]:
        """取指定组（空 ⇒ 当前生效组）的键 → 文案（Round 23：供页面标注占位符）。"""
        groups = self._data.get("personas") or {}
        target = name if name in groups else self._persona
        source = groups.get(target)
        if not isinstance(source, dict):
            source = {}
        return {str(k): str(v) for k, v in source.items() if str(v).strip()}

    # ── 组级操作（Round 8 B1；Round 10 放开内置组保护）──────────

    _GROUP_NAME_RE = re.compile(r"^[\w\-\u4e00-\u9fff]{1,24}$")

    @classmethod
    def _check_group_name(cls, name: str) -> str:
        cleaned = str(name or "").strip()
        if cleaned == "fallbacks":
            raise ValueError("fallbacks 是保留名称，请换一个人设组名。")
        if not cls._GROUP_NAME_RE.fullmatch(cleaned):
            raise ValueError("组名只能用 1–24 个汉字、字母、数字、连字符或下划线，中间不能有空格")
        return cleaned

    def create_group(self, name: str) -> None:
        """新建人设组：以当前生效组的内容为模板（另存为），随后可逐键改。"""
        cleaned = self._check_group_name(name)
        groups = self._data.setdefault("personas", {})
        if cleaned in groups:
            raise ValueError(f"人设组「{cleaned}」已经存在，换个名字吧。")
        groups[cleaned] = dict(self._resolve_group(self._persona))
        atomic_write_json(self._path, self._data)

    def rename_group(self, old: str, new: str) -> None:
        """Round 10：重命名一律允许（含内置组与启用中的组）——启用组的指针同步
        （config.toml [persona].active_persona）由 plugin 层在重命名后处理。"""
        groups = self._data.setdefault("personas", {})
        cleaned = self._check_group_name(new)
        if old not in groups:
            raise ValueError(f"人设组「{old}」不存在，可能刚被删除。")
        if cleaned != old and cleaned in groups:
            raise ValueError(f"人设组「{cleaned}」已经存在，换个名字吧。")
        self._data["personas"] = {(cleaned if key == old else key): value for key, value in groups.items()}
        atomic_write_json(self._path, self._data)

    def delete_group(self, name: str) -> None:
        """Round 10：唯一硬保护 = 启用中的组不可删；内置组（default/base）非启用时也可删。"""
        groups = self._data.setdefault("personas", {})
        if name not in groups:
            raise ValueError(f"人设组「{name}」不存在，可能刚被删除。")
        if name == self.active_group:
            raise ValueError(f"「{name}」正在启用中，不能删除。请先把别的设为启用。")
        if len(groups) <= 1:
            raise ValueError("至少要保留一个人设组，不能全部删光。")
        groups.pop(name)
        atomic_write_json(self._path, self._data)

    def reset_group(self, group: str) -> None:
        """Round 10：把指定人设组的全部键还原为内置默认（其余组不动）。

        仅内置组（default/base）有出厂原样可还原；自定义组没有
        出厂文案，整组还原无从谈起 → 明确拒绝（逐键还原走 restore_key）。
        """
        groups = self._data.setdefault("personas", {})
        if group not in groups:
            raise ValueError(f"人设组「{group}」不存在，可能刚被删除。")
        bundled = (load_json(self._bundled, default={}) or {}).get("personas") or {}
        factory = bundled.get(group)
        if not isinstance(factory, dict) or not factory:
            raise ValueError(f"「{group}」是自定义组，没有出厂文案可整组还原；可以逐键「恢复该项默认」。")
        groups[group] = dict(factory)
        atomic_write_json(self._path, self._data)

    @property
    def active_group(self) -> str:
        """当前生效组名：配置组存在则用之；否则按 base → default 兜底（Round 8 B3）。"""
        groups = self._data.get("personas") or {}
        if isinstance(groups.get(self._persona), dict):
            return str(self._persona)
        if isinstance(groups.get("base"), dict):
            return "base"
        return "default"

    def reset(self) -> None:
        """恢复默认：与包内 defaults/ 原始文件逐字节相等（G4 门禁）。"""
        copy_bundled_file(self._path, self._bundled)
        self._data = load_json(self._path, default={}) or {}

    def export_data(self) -> dict[str, Any]:
        """全量数据（WebUI 读取用；不含任何配置/密钥；不含 _legacy 迁移锚块）。"""
        data = dict(self._data)
        data.pop("_legacy", None)
        return data

    def save_data(self, data: dict[str, Any]) -> None:
        """管理员确认保存（WebUI 编辑结果）：JSON 结构校验后原子落盘。"""
        if not isinstance(data.get("personas"), dict):
            raise TypeError("缺少 personas record")
        data.setdefault("defaults_version", bundled_defaults_version(self._bundled))
        atomic_write_json(self._path, data)
        self._data = data

    def set_persona(self, persona: str, bot_name: str = "") -> None:
        """配置热更新入口（active_persona / bot_name 变更时调用）。"""
        self._persona = persona
        self._bot_name = bot_name

    @property
    def persona(self) -> str:
        return self._persona

    @property
    def defaults_version(self) -> str:
        return bundled_defaults_version(self._bundled)

    def _resolve_group(self, persona: str | None) -> dict[str, Any]:
        """组解析：请求组 → base → default → 包内出厂文案（Round 10 追加的最后一环）。

        Round 10 允许删光非启用的内置组：数据文件里可能一个可用组都不剩，
        此时用包内 defaults 出厂文案顶上（只读、绝不写回数据文件），
        保证玩家永远拿到完整模板而不是空串。
        """
        group_name = persona or self._persona
        groups = self._data.get("personas", {})
        section = groups.get(group_name) if group_name else None
        if not isinstance(section, dict):
            for candidate in ("base", "default"):
                if isinstance(groups.get(candidate), dict):
                    section = groups[candidate]
                    break
            else:
                section = self.builtin_group("default")  # 包内出厂文案（只读兜底）
        return section

    def template(self, key: str, persona: str | None = None) -> str:
        """取模板原文：指定组 → base/default → 包内出厂文案 → fallbacks → 空串。

        Round 31 批 C 修复（真机实测缺口）：**自定义组缺少某个键**时，旧实现直接
        落到 `fallbacks` / 空串，于是：
          · `question_quota_exhausted` 这类新增键在旧的自定义组里
            永远拿不到（非破坏迁移只补"整组缺失的组"，不补组内缺失的键）；
          · 结果不是报错，而是 `render_strict("")` 渲染出**空串**——玩家触发上限
            时收到一条空消息，比报错更难排查。
        现在改为逐级回退到内置组的同名字段（base → default → 包内出厂），
        保证"组里没写这个键"时用的是出厂文案，而不是静默空串。

        Round 32（M6）：**空串/纯空白等同于缺键**。WebUI 允许把某个键清空并保存，
        旧实现只判 `is None`，于是空串被当成有效模板 → 玩家收到空消息。
        """
        section = self._resolve_group(persona)
        text = section.get(key)
        if not _has_content(text):  # 缺键 *或* 空串/纯空白
            groups = self._data.get("personas") or {}
            for candidate in ("base", "default"):
                other = groups.get(candidate)
                if isinstance(other, dict) and _has_content(other.get(key)):
                    text = other.get(key)
                    break
            else:
                bundled = self.builtin_group("default")
                if _has_content(bundled.get(key)):
                    text = bundled[key]
        if not _has_content(text):
            fallbacks = self._data.get("fallbacks", {})
            text = fallbacks.get(key, "")
        return str(text) if text is not None else ""

    def render(self, key: str, *, persona: str | None = None, **variables: Any) -> str:
        """严格渲染：bot_name 缺省注入；占位符缺失 → TemplateError（禁 "{xxx}" 出玩家面）。

        bot_name 兜底为空串（2026-11-08 用户改进②）：内置模板已全部去掉名字标签、
        由 bot 直接代入说话；字段保留仅供自定义模板使用，未配置时注入空串，
        避免再冒出臆造的「海龟汤主持人」字样。
        """
        variables.setdefault("bot_name", self._bot_name or "")
        text = render_strict(self.template(key, persona), variables, template_key=key)
        if key in ("help", "folders_selected", "puzzles_list") and variables.get("live_enabled") and "%开汤 真随机" not in text:
            text += "\n" + self.render("live_help", persona=persona)
        reason = variables.get("live_reason")
        if key == "live_failed" and reason in ("live_timeout", "live_limited", "live_unavailable", "live_truncated"):
            text += "\n" + self.render(reason, persona=persona)
        return text

    def placeholders(self, key: str, persona: str | None = None) -> set[str]:
        """模板声明的占位符集（覆盖率清单用）。"""
        return template_fields(self.template(key, persona))

    def known_keys(self, persona: str | None = None) -> set[str]:
        return set(self._resolve_group(persona))
