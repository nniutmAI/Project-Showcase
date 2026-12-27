"""模型结构化响应契约。

提示词负责告诉模型应该返回什么，本模块负责在信任边界上验证实际返回值。
这里只检查稳定的外层结构；业务字段的归一化和确定性校验仍由领域代码完成。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


class ResponseContractError(ValueError):
    """模型响应不符合约定的 JSON 结构。"""


@dataclass(frozen=True, slots=True)
class ResponseContract:
    """描述一个可版本化、可复用的 JSON 响应边界。"""

    name: str
    version: str
    root_key: str | None = None
    root_fields: dict[str, type | tuple[type, ...]] = field(default_factory=dict)
    item_fields: dict[str, type | tuple[type, ...]] = field(default_factory=dict)
    max_items: int = 500

    def validate(self, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ResponseContractError(f"{self.name} 顶层必须是 JSON 对象")
        self._validate_fields(value, self.root_fields, "顶层对象")
        if self.root_key is None:
            return value

        items = value.get(self.root_key)
        if not isinstance(items, list):
            raise ResponseContractError(f"字段 {self.root_key} 必须是数组")
        if len(items) > self.max_items:
            raise ResponseContractError(f"字段 {self.root_key} 最多允许 {self.max_items} 项")
        for index, item in enumerate(items, 1):
            if not isinstance(item, dict):
                raise ResponseContractError(f"{self.root_key}[{index}] 必须是对象")
            self._validate_fields(item, self.item_fields, f"{self.root_key}[{index}]")
        return value

    def repair_instruction(self, error: Exception) -> str:
        target = f"根字段 {self.root_key}（数组）" if self.root_key else "顶层对象"
        return (
            f"上一次响应未通过 {self.name} v{self.version} 契约：{error}。"
            f"请依据原输入重新生成完整响应；{target} 必须存在。"
            "只返回一个合法 JSON 对象，不要解释、不要使用 Markdown，也不要省略空数组。"
        )

    @staticmethod
    def _validate_fields(
        value: dict[str, Any],
        fields: dict[str, type | tuple[type, ...]],
        location: str,
    ) -> None:
        for name, expected in fields.items():
            if name not in value:
                raise ResponseContractError(f"{location} 缺少字段 {name}")
            if not isinstance(value[name], expected):
                expected_names = "/".join(item.__name__ for item in expected) if isinstance(expected, tuple) else expected.__name__
                raise ResponseContractError(f"{location}.{name} 必须是 {expected_names}")
        confidence = value.get("confidence")
        if confidence is not None and (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(float(confidence))
            or not 0 <= float(confidence) <= 1
        ):
            raise ResponseContractError(f"{location}.confidence 必须是 0 到 1 的有限数值")


PAGE_UNDERSTANDING_CONTRACT = ResponseContract(
    name="page_understanding",
    version="1.0",
    root_fields={
        "text": str,
        "content_types": list,
        "tables": list,
        "formulas": list,
        "figures": list,
        "confidence": (int, float),
        "warnings": list,
    },
)

PROCEDURE_EXTRACTION_CONTRACT = ResponseContract(
    name="procedure_extraction",
    version="1.0",
    root_key="projects",
    item_fields={"name": str, "steps": list, "required_equipment": list},
)

PROCEDURE_REFINEMENT_CONTRACT = ResponseContract(
    name="procedure_refinement",
    version="1.0",
    root_key="projects",
    item_fields={"name": str, "steps": list, "required_equipment": list},
)

COMMAND_EXTRACTION_CONTRACT = ResponseContract(
    name="command_extraction",
    version="1.0",
    root_key="sections",
    item_fields={
        "section": str,
        "category": str,
        "category_title": str,
        "instrument_family": str,
        "applicable_models": list,
        "commands": list,
    },
)

COMMAND_MATCH_CONTRACT = ResponseContract(
    name="command_match",
    version="1.0",
    root_key="matches",
    item_fields={
        "project_id": (int, type(None)),
        "step_id": (int, type(None)),
        "project_name": str,
        "step_description": str,
        "matched_command_id": (int, type(None)),
        "matched_command": str,
        "reason": str,
        "confidence": (int, float),
        "parameters": dict,
    },
)

RAG_ANSWER_CONTRACT = ResponseContract(
    name="rag_answer",
    version="1.0",
    root_fields={"answer": str, "citations": list, "confidence": (int, float), "gaps": list},
)
