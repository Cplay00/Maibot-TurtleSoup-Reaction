"""WebUI 展示元数据单一来源（Round 4 · B2；Round 23 改为模板驱动）。

提示词库与人设输出词的「中文名 + 英文键 + 说明」都在这里维护，
由 ts_prompts_get / ts_persona_get 一并下发给页面（英文键只作副标题，不再当显示名）。
persona 生成（ts_persona_gen）也把这里的中文键名带进 LLM 提示，帮助模型写对语气。

⚠️ 本文件数据只进管理员页面与生成提示词，绝不写进 prompts.json / persona_texts.json
的生效路径（ts_prompts_save 会丢弃 display 字段，有回归测试锁死）。

Round 23 修因：原先提示词元数据是一张**手写静态表**，Round 19/22 新增的
`puzzle_structured` / `puzzle_audit` / `judge_escalation` 等键没登记，
页面上这些键的变量标签退化成英文原名（`{hint_limit}` 之类）——用户报的
「有部分函数标签未能成功注入中文描述」正是这个。现在：
1. 变量中文名从**模板声明的 variables**自动派生，保证「模板有什么就一定显示什么」；
2. 手写表只作覆盖（更贴切的中文名 + 标题 + 说明）；
3. 未登记的变量回退为英文原名，绝不显示空白。
"""

from __future__ import annotations

from typing import Any

# 变量中文名（跨键共用；手写覆盖自动派生）
_VARIABLE_LABELS: dict[str, str] = {
    "raw_text": "原始材料文本",
    "theme_json": "题册设定与旧题避重参考",
    "inspiration": "本轮创作方向",
    "hint_limit": "提示条数上限",
    "guidance_limit": "指引条数上限",
    "surface": "汤面（真题目）",
    "answer_text": "汤底（答案）",
    "key_clues": "关键线索",
    "draft_json": "草稿 JSON",
    "answer_lock_note": "答案锁定说明",
    "persona_name": "人设名称",
    "persona_desc": "人设描述",
    "keys_doc": "输出词键清单",
    "base_texts": "基础文案",
    "state_json": "题目状态",
    "questions_json": "问题清单",
}

# 提示词键的标题与说明（缺省时页面显示英文键）
_PROMPT_META: dict[str, dict[str, str]] = {
    "puzzle_live": {
        "title": "真随机开汤",
        "description": "玩家选定题册后发送 %开汤 真随机 时使用。根据题册设定现场创作，独立验题后开局，通关后收录。",
    },
    "puzzle_structured": {
        "title": "整题生成（结构化）",
        "description": "先解构材料（要素表 + 核心秘密），再逐句写汤面与三层线索；Round 19 主流程。",
    },
    "puzzle_structured_literal": {
        "title": "整题生成（结构化·原文即答案）",
        "description": "「原文即答案」变体：答案逐字使用原始材料，只写题面与三层线索。",
    },
    "puzzle_audit": {
        "title": "整题自审",
        "description": "独立验题师过七项清单（逐句映射/可达性/泄漏/分层/线索质量/一致性/格式），给出修订稿。",
    },
    "puzzle_from_raw": {
        "title": "整题生成（旧版直出）",
        "description": "旧版一次性直出整题（保留以兼容自定义预设）。",
    },
    "puzzle_from_raw_literal": {
        "title": "整题生成（旧版直出·原文即答案）",
        "description": "旧版一次性直出，答案逐字使用原始材料。",
    },
    "field_title": {
        "title": "生成标题",
        "description": "为当前题目重新起一个标题。",
    },
    "field_surface": {
        "title": "生成汤面",
        "description": "根据汤底（答案）重写题目的谜面部分。",
    },
    "field_key_clues": {
        "title": "生成关键线索",
        "description": "生成足以推理出真相的关键线索清单。",
    },
    "field_hints": {
        "title": "生成提示",
        "description": "生成不剧透的渐进式提示。",
    },
    "field_guidances": {
        "title": "生成指引",
        "description": "生成推理方向类的指引。",
    },
    "persona_texts_gen": {
        "title": "人设输出词生成",
        "description": "按人设描述生成全套主持输出词。",
    },
    "judge_degraded": {
        "title": "降级判定提示",
        "description": "决策模型不可用、由宿主 LLM 模拟判定时使用的指令头。",
    },
    "judge_escalation": {
        "title": "低置信复核提示",
        "description": "Jev 判定把握不足时，交给 LLM 做针对性复核的指令头。",
    },
}

# ── 人设输出词（defaults/persona_texts.json 的键）───────────────────
# length = 推荐字数区间（中文汉字计），Round 7：供 persona 生成提示与页面展示。
PERSONA_DISPLAY: dict[str, dict[str, Any]] = {
    "help": {"title": "玩法帮助", "length": "200–400", "description": "%帮助 的完整说明：玩法、表情图例与指令表。"},
    "folders_list": {"title": "题册列表", "length": "20–90", "description": "列出书架上的题册。"},
    "folders_selected": {"title": "题册已选", "length": "20–80", "description": "玩家选定题册后的回应。"},
    "puzzles_list": {"title": "题目列表", "length": "20–100", "description": "列出所选题册的目录。"},
    "start_game": {"title": "开局", "length": "100–250", "description": "%开汤 的开场白：汤面（真题目）、玩法与图例。"},
    "live_help": {"title": "真随机指令提示", "length": "20–60", "description": "开启后自动追加到 %帮助、选册回复和已选题册的目录。请保留完整指令 %开汤 真随机。"},
    "live_disabled": {"title": "真随机未开启", "length": "10–30", "description": "管理员尚未启用真随机开汤。"},
    "live_pending": {"title": "现场出题中", "length": "20–60", "description": "说明出题需要等待及取消方式。"},
    "live_wait": {"title": "正在出题", "length": "15–50", "description": "重复开汤或换册时提醒等待。"},
    "live_auditing": {"title": "真随机验题中", "length": "15–60", "description": "出题完成后通知玩家等待独立验题。"},
    "live_retry": {"title": "真随机重新出题", "length": "15–60", "description": "题目雷同或质量未达标时提示重出。"},
    "live_timeout": {"title": "生成超时", "length": "15–60", "description": "模型响应超时后追加到出题失败回复。"},
    "live_unavailable": {"title": "生成模型不可用", "length": "15–60", "description": "模型连接失败或无内容时追加到出题失败回复。"},
    "live_limited": {"title": "生成模型限流", "length": "15–60", "description": "遇到限流时追加到出题失败回复。"},
    "live_truncated": {"title": "模型输出不完整", "length": "15–80", "description": "出题或验题仅返回思考内容，或输出接近上限且无法解析时提示。"},
    "live_cancelled": {"title": "已取消出题", "length": "8–30", "description": "确认取消生成。"},
    "live_failed": {"title": "现场出题失败", "length": "15–60", "description": "无法开局时引导重试。"},
    "live_start": {"title": "真随机开局", "length": "60–180", "description": "展示现场生成的汤面、玩法和收录条件。"},
    "live_saved": {"title": "通关收录", "length": "15–60", "description": "通关后告知收录编号。"},
    "live_save_failed": {"title": "收录失败", "length": "20–70", "description": "通关后写入题库失败。"},
    "hint_given": {"title": "放出提示", "length": "40–130", "description": "%提示 放出一条关键线索。"},
    "hints_exhausted": {"title": "提示用尽", "length": "20–70", "description": "提示放完后的引导（改发 %指引）。"},
    "guidance_given": {"title": "给出指引", "length": "40–130", "description": "%指引 给出一条推理方向。"},
    "guidances_exhausted": {"title": "指引用尽", "length": "20–70", "description": "指引发完后的收束语。"},
    "current": {"title": "重看汤面", "length": "20–90", "description": "%当前 重新展示汤面（真题目）。"},
    "progress": {"title": "还原进度", "length": "30–100", "description": "%进度 报告关键线索确认进度与通关线。"},
    "quit_done": {"title": "退出游戏", "length": "20–80", "description": "%结束 不看答案离场。"},
    "answer_reveal": {"title": "公布答案", "length": "150–350", "description": "%答案 揭晓汤底（答案）与关键线索。"},
    "cleared": {"title": "通关播报", "length": "30–110", "description": "确认线索数达到通关线时的祝贺。"},
    "folder_missing": {"title": "题册不存在", "length": "10–45", "description": "编号越界时的提示。"},
    "folder_not_selected": {"title": "尚未选题册", "length": "10–45", "description": "未选题册就操作时的提示。"},
    "puzzle_missing": {"title": "题目不存在", "length": "10–45", "description": "题目编号越界时的提示。"},
    "not_in_game": {"title": "没有进行中的局", "length": "10–45", "description": "未开局就提问/操作时的提示。"},
    "in_game_block": {"title": "已在局中", "length": "10–45", "description": "开局状态下重复选题时的拦截语。"},
    "cooldown_wait": {"title": "提问冷却", "length": "10–45", "description": "同一玩家两次提问间隔太短时的等待提示。"},
    "busy": {"title": "忙碌", "length": "10–45", "description": "后台任务已满时的提示。"},
    "judge_not_ready": {"title": "判定引擎未就绪", "length": "10–45", "description": "决策模型不可用时的占位提示。"},
    "media_only": {"title": "媒体消息", "length": "10–45", "description": "只发图片/语音不加文字时的引导。"},
    "react_failed": {"title": "贴表情失败", "length": "10–45", "description": "表情回应失败时的口头判定兜底。"},
}

# 人设输出词的变量中文名（页面按点击复制用；未登记的回退英文原名）
_PERSONA_VARIABLE_LABELS: dict[str, str] = {
    "items": "列表内容",
    "title": "题册标题",
    "folder_no": "题册编号",
    "folder_title": "题册标题",
    "puzzle_no": "题目编号",
    "surface": "汤面（真题目）",
    "world_rules": "世界观备注",
    "hint": "本次提示",
    "guidance": "本次指引",
    "used": "已用条数",
    "total": "总条数",
    "confirmed": "已确认线索数",
    "threshold": "通关阈值",
    "total_clues": "线索总数",
    "answer": "汤底（答案）",
    "clues": "关键线索",
    "no": "编号",
    "seconds": "等待秒数",
    "reaction_label": "反应标签",
    "legend": "表情图例",
}


def _variables_of(template: str) -> list[str]:
    """从模板文本里抽 `{name}` 占位符（自动派生，保证不漏）。"""
    import re

    return sorted(set(re.findall(r"\{(\w+)\}", template or "")))


def prompts_display() -> dict[str, dict[str, Any]]:
    """返回提示词展示元数据（深拷贝语义：调用方可安全改写）。

    变量清单以**模板实际声明的 variables** 为准（缺声明时从模板文本抽取），
    中文名走 `_VARIABLE_LABELS` 覆盖；未登记变量回退英文原名（不显示空白）。
    """
    import copy

    from .prompts import PromptsLib

    bundled = PromptsLib.bundled_prompt_entries()
    out: dict[str, dict[str, Any]] = {}
    for key in sorted(bundled):
        entry = bundled.get(key) or {}
        template = str(entry.get("template") or "")
        declared = entry.get("variables")
        names = [str(v) for v in declared] if isinstance(declared, list) else _variables_of(template)
        meta = _PROMPT_META.get(key, {})
        out[key] = {
            "title": meta.get("title", key),
            "description": meta.get("description", str(entry.get("description") or "")),
            "variables": {name: _VARIABLE_LABELS.get(name, name) for name in names},
            "variable_order": names,
        }
    return copy.deepcopy(out)


def persona_display() -> dict[str, dict[str, Any]]:
    """返回人设输出词展示元数据（深拷贝语义）。

    变量中文名从**实际基础文案**里抽取（Round 23：原先手写表没有变量字段，
    页面上人设输出词的所有参数项都显示成英文原名）。
    """
    import copy

    out: dict[str, dict[str, Any]] = {}
    for key, meta in PERSONA_DISPLAY.items():
        item = copy.deepcopy(meta)
        item["variables"] = {}  # 由 persona_variables() 在运行时按组填充
        out[key] = item
    return copy.deepcopy(out)


def persona_variables(texts: dict[str, str]) -> dict[str, list[str]]:
    """按某组实际文案抽取每个键的占位符（供页面高亮与复制）。"""
    return {key: _variables_of(text) for key, text in texts.items()}


def persona_variable_labels() -> dict[str, str]:
    """人设输出词变量中文名（附英文原名兜底由调用方处理）。"""
    import copy

    return copy.deepcopy(_PERSONA_VARIABLE_LABELS)


def persona_keys_doc() -> str:
    """人设生成用的键清单（中文名 + 键 + 说明 + 推荐字数），供 LLM 对齐语气、篇幅与占位符。"""
    return "\n".join(
        f"- {meta['title']}（{key}）：{meta['description']}【推荐 {meta['length']} 字】"
        for key, meta in sorted(PERSONA_DISPLAY.items())
    )
