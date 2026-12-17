"""业务异常：跨模块复用的模板/业务错误类型。

TemplateError 原 定义于 commands.py，G4 起上移至此（texts.py 渲染层同样需要
抛占位符缺失错误）；commands.TemplateError 保留为兼容别名。
"""

from __future__ import annotations

from typing import Any


class TemplateError(Exception):
    """携带模板键与变量的业务/渲染异常（调用方渲染对应模板或按错误处理）。"""

    def __init__(self, key: str, **variables: Any) -> None:
        super().__init__(key)
        self.key = key
        self.variables = variables
