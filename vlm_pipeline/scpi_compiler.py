"""检规参数与设备命令模板的确定性融合编译。

大模型只负责从手册候选中选择命令并给出参数绑定；本模块负责类型、枚举、量纲、
范围和占位符校验。任何未解析内容都会产生阻断错误，禁止把手册语法模板直接发送
到真实设备。
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Iterable


_PLACEHOLDER = re.compile(r"\{\s*([A-Za-z_][\w.-]*)\s*\}|<\s*([A-Za-z_][\w.-]*)\s*>")
_OPTIONAL_BLOCK = re.compile(r"\[([^\[\]]+)]")
_NUMBER_WITH_UNIT = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?)\s*([^\d\s].*?)?\s*$"
)
_UNSAFE_BINDING = re.compile(r"[\x00\r\n;]")
_SIGNED_NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"

_UNIT_DEFINITIONS: dict[str, tuple[str, Decimal]] = {
    "hz": ("frequency", Decimal("1")),
    "millihz": ("frequency", Decimal("1e-3")),
    "khz": ("frequency", Decimal("1e3")),
    "mhz": ("frequency", Decimal("1e6")),
    "ghz": ("frequency", Decimal("1e9")),
    "v": ("voltage", Decimal("1")),
    "mv": ("voltage", Decimal("1e-3")),
    "uv": ("voltage", Decimal("1e-6")),
    "kv": ("voltage", Decimal("1e3")),
    "a": ("current", Decimal("1")),
    "ma": ("current", Decimal("1e-3")),
    "ua": ("current", Decimal("1e-6")),
    "na": ("current", Decimal("1e-9")),
    "s": ("time", Decimal("1")),
    "ms": ("time", Decimal("1e-3")),
    "us": ("time", Decimal("1e-6")),
    "ns": ("time", Decimal("1e-9")),
    "ohm": ("resistance", Decimal("1")),
    "milliohm": ("resistance", Decimal("1e-3")),
    "kohm": ("resistance", Decimal("1e3")),
    "megaohm": ("resistance", Decimal("1e6")),
    "gohm": ("resistance", Decimal("1e9")),
    "f": ("capacitance", Decimal("1")),
    "mf": ("capacitance", Decimal("1e-3")),
    "uf": ("capacitance", Decimal("1e-6")),
    "nf": ("capacitance", Decimal("1e-9")),
    "pf": ("capacitance", Decimal("1e-12")),
    "h": ("inductance", Decimal("1")),
    "mh": ("inductance", Decimal("1e-3")),
    "uh": ("inductance", Decimal("1e-6")),
    "w": ("power", Decimal("1")),
    "mw": ("power", Decimal("1e-3")),
    "uw": ("power", Decimal("1e-6")),
    "pa": ("pressure", Decimal("1")),
    "kpa": ("pressure", Decimal("1e3")),
    "mpa": ("pressure", Decimal("1e6")),
    "ppm": ("ratio", Decimal("1e-4")),
    "ppb": ("ratio", Decimal("1e-7")),
    "%": ("ratio", Decimal("1")),
    "db": ("log_ratio", Decimal("1")),
    "dbm": ("power_level", Decimal("1")),
}

_PARAMETER_FIELD_ALIASES: dict[str, set[str]] = {
    "channel": {
        "channel", "ch", "chan", "inputchannel", "sourcechannel",
        "通道", "输入通道", "测量通道",
    },
    "range_label": {
        "range", "rangelabel", "measurementrange", "measurerange",
        "量程", "档位", "测量范围",
    },
    "nominal_value": {
        "value", "nominal", "nominalvalue", "setpoint", "pointvalue",
        "measurementvalue", "testpoint", "标称值", "检定点值", "设定值",
    },
}

_QUANTITY_PARAMETER_ALIASES: dict[str, tuple[set[str], set[str]]] = {
    "frequency": ({"frequency", "freq"}, {"frequency", "频率"}),
    "voltage": ({"voltage", "volt"}, {"voltage", "电压"}),
    "current": ({"current", "curr", "ampere"}, {"current", "电流"}),
    "resistance": ({"resistance", "res"}, {"resistance", "电阻"}),
    "capacitance": ({"capacitance", "cap"}, {"capacitance", "电容"}),
    "period": ({"period"}, {"period", "周期"}),
    "time": ({"time", "duration"}, {"time", "时间"}),
    "amplitude": ({"amplitude"}, {"amplitude", "幅值", "幅度"}),
    "power": ({"power"}, {"power", "功率"}),
    "pressure": ({"pressure"}, {"pressure", "压力"}),
}


@dataclass(frozen=True, slots=True)
class CompilationResult:
    """可序列化的命令编译结果。"""

    status: str
    command_template: str
    compiled_command: str
    bindings: dict[str, Any]
    errors: list[str]
    unresolved: list[str]

    @property
    def ready(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compile_scpi_command(
    command_template: str,
    bindings: dict[str, Any] | None = None,
    parameter_schema: Iterable[dict[str, Any]] | None = None,
) -> CompilationResult:
    """把命令模板编译为可发送命令；失败时不返回部分可执行结果。"""

    template = str(command_template or "").strip()
    supplied = dict(bindings or {})
    if not template or template == "N/A":
        return CompilationResult("not_applicable", template or "N/A", "", supplied, [], [])

    normalized = {_binding_key(key): value for key, value in supplied.items()}
    schemas = {
        _binding_key(item.get("name")): item
        for item in (parameter_schema or [])
        if isinstance(item, dict) and str(item.get("name") or "").strip()
    }
    errors: list[str] = []
    rendered_values: dict[str, str] = {}
    placeholders = list(dict.fromkeys(_placeholder_name(match) for match in _PLACEHOLDER.finditer(template)))

    for name in placeholders:
        key = _binding_key(name)
        if key not in normalized or normalized[key] in (None, ""):
            errors.append(f"缺少命令参数：{name}")
            continue
        rendered = _render_parameter(name, normalized[key], schemas.get(key), errors)
        if rendered is not None:
            rendered_values[key] = rendered

    def replace(match: re.Match[str]) -> str:
        name = _placeholder_name(match)
        return rendered_values.get(_binding_key(name), match.group(0))

    command = _PLACEHOLDER.sub(replace, template)
    command = _materialize_optional_headers(command, errors)
    unresolved = list(dict.fromkeys(_placeholder_name(match) for match in _PLACEHOLDER.finditer(command)))
    if unresolved:
        errors.append(f"仍有未绑定占位符：{', '.join(unresolved)}")
    if "[" in command or "]" in command:
        errors.append("命令仍包含无法确定的可选语法段")
    if len(command) > 1000:
        errors.append("编译后的 SCPI 命令超过 1000 字符")
    if any(char in command for char in ("\x00", "\r", "\n")):
        errors.append("编译后的 SCPI 命令包含非法控制字符")

    errors = list(dict.fromkeys(errors))
    return CompilationResult(
        "blocked" if errors else "ready",
        template,
        "" if errors else command.strip(),
        supplied,
        errors,
        unresolved,
    )


def command_parameter_names(template: str) -> list[str]:
    """供参数编辑器复用编译器的占位符规则。"""
    return list(dict.fromkeys(_placeholder_name(match) for match in _PLACEHOLDER.finditer(template)))


def merge_parameter_bindings(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """显式覆盖同名参数（含大小写/分隔符变体），不丢失中文业务字段。"""
    result = {}
    for name, value in [*defaults.items(), *overrides.items()]:
        key = _binding_key(name)
        for existing in list(result):
            if existing == name or key and _binding_key(existing) == key:
                del result[existing]
        result[name] = value
    return result


def bind_measurement_parameters(
    command_template: str,
    bindings: dict[str, Any] | None,
    parameter_schema: Iterable[dict[str, Any]] | None,
    measurement: dict[str, Any] | None,
    automatic_sources: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """把结构化检定点安全补入命令参数，并返回参数来源。

    只处理手册参数协议中声明且出现在命令模板内的占位符。显式参数永远优先；
    量程和标称值在协议声明数值单位时携带检定点单位，由编译器统一换算。
    """

    merged = dict(bindings or {})
    automatic_sources = automatic_sources or {}
    if not isinstance(automatic_sources, dict):
        raise ValueError("自动参数来源必须是 JSON 对象")
    point = measurement if isinstance(measurement, dict) else {}
    schema_items = [item for item in (parameter_schema or []) if isinstance(item, dict)]
    schemas = {
        _binding_key(item.get("name")): item
        for item in schema_items if str(item.get("name") or "").strip()
    }
    sources: dict[str, str] = {}
    quantity = str(point.get("quantity") or "")
    placeholders = list(dict.fromkeys(
        _placeholder_name(match) for match in _PLACEHOLDER.finditer(str(command_template or ""))
    ))
    for target in placeholders:
        key = _binding_key(target)
        schema = schemas.get(key)
        if schema is None:
            continue
        field = _parameter_field(target, quantity)
        source = automatic_sources.get(target)
        if source:
            value = _refresh_parameter_value(source, target, field, merged, point, schema)
            for name in list(merged):
                if _binding_key(name) == key:
                    del merged[name]
            # 即使来源被清空也保留动态绑定，让编译器阻断，禁止回退到旧默认值。
            sources[target] = source
            if value not in (None, ""):
                merged[target] = value
            continue
        if _binding_present(merged, key):
            continue
        if not field:
            continue
        explicit = _aliased_binding(merged, field, quantity)
        if explicit:
            source_name, value = explicit
            merged[target] = value
            sources[target] = f"parameters.{source_name}"
            continue
        value = _measurement_binding_value(field, point, schema)
        if value not in (None, ""):
            merged[target] = value
            sources[target] = f"measurement.{field}"
    return merged, sources


def _refresh_parameter_value(
    source: str,
    target: str,
    field: str,
    parameters: dict[str, Any],
    measurement: dict[str, Any],
    schema: dict[str, Any],
) -> Any:
    """客户端仅声明绑定关系；值必须从当前结构化字段重新读取。"""

    if field and source == f"measurement.{field}":
        return _measurement_binding_value(field, measurement, schema)
    if isinstance(source, str) and source.startswith("parameters."):
        name = source.removeprefix("parameters.")
        if (field and _binding_key(name) != _binding_key(target)
                and _parameter_field(name, str(measurement.get("quantity") or "")) == field):
            return parameters.get(name)
    raise ValueError(f"参数 {target} 的自动绑定来源无效")


def command_has_template_syntax(command: str) -> bool:
    """识别不能直接发送给设备的手册占位符或可选语法。"""

    text = str(command or "")
    return bool(_PLACEHOLDER.search(text) or "[" in text or "]" in text)


def convert_quantity_value(value: Any, source_unit: str, target_unit: str) -> float:
    """把常见计量单位换算到目标单位；量纲不一致时明确失败。"""

    try:
        decimal_value = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError("量值不是有效有限数值") from error
    if not decimal_value.is_finite():
        raise ValueError("量值不是有效有限数值")
    errors: list[str] = []
    converted = _convert_unit(decimal_value, source_unit, target_unit, "measurement", errors)
    if converted is None or errors:
        raise ValueError("；".join(errors) or "量值单位无法换算")
    return float(converted)


def derive_judgement_rule(
    measurement: dict[str, Any] | None,
    acceptance_criteria: str = "",
) -> dict[str, Any]:
    """把检规中的标称值和简单 MPE 转换为白名单判据。

    只处理无歧义的绝对误差、百分比误差和上下限。复杂公式、分段准确度或缺少
    单位的信息返回空对象，交由质量门禁要求人工结构化，绝不猜测。
    """

    measurement = measurement if isinstance(measurement, dict) else {}
    if str(measurement.get("decision_rule") or "direct") == "manual":
        return {}
    unit = str(measurement.get("unit") or "").strip()
    nominal = _measurement_number(measurement.get("nominal_value"), unit)
    mpe = str(measurement.get("maximum_permissible_error") or "").strip()
    criteria = str(acceptance_criteria or "").strip()
    rule: dict[str, Any] = {"unit": unit, "source": "measurement"}
    if nominal is not None:
        rule["expected_value"] = float(nominal)

    range_rule = _explicit_range_rule(mpe or criteria, unit)
    if range_rule:
        return {**rule, **range_rule}

    percent_match = re.search(rf"(?:±|\+/-)\s*({_SIGNED_NUMBER})\s*%", mpe)
    if percent_match and nominal is not None:
        rule["tolerance_percent"] = abs(float(percent_match.group(1)))
        return rule

    absolute_match = re.search(
        rf"(?:±|\+/-)\s*({_SIGNED_NUMBER})\s*([A-Za-z%Ωμµ]+)?",
        mpe,
    )
    if absolute_match and nominal is not None:
        source_unit = str(absolute_match.group(2) or unit)
        tolerance = _convert_unit(
            Decimal(absolute_match.group(1)), source_unit, unit, "maximum_permissible_error", [],
        )
        if tolerance is not None:
            rule["tolerance_absolute"] = abs(float(tolerance))
            return rule

    return {}


def _measurement_number(value: Any, target_unit: str) -> Decimal | None:
    parsed = _parse_number(str(value if value is not None else ""))
    if parsed is None:
        return None
    number, source_unit = parsed
    errors: list[str] = []
    converted = _convert_unit(number, source_unit, target_unit, "nominal_value", errors)
    return converted if not errors else None


def _binding_present(bindings: dict[str, Any], target_key: str) -> bool:
    return any(_binding_key(name) == target_key and value not in (None, "") for name, value in bindings.items())


def _aliased_binding(
    bindings: dict[str, Any],
    field: str,
    quantity: str,
) -> tuple[str, Any] | None:
    matches = [
        (str(name), value) for name, value in bindings.items()
        if value not in (None, "") and _parameter_field(name, quantity) == field
    ]
    if len({str(value).strip().casefold() for _, value in matches}) > 1:
        names = ", ".join(name for name, _ in matches)
        raise ValueError(f"参数别名存在冲突：{names}，请明确填写命令占位符参数")
    return matches[0] if matches else None


def _parameter_field(name: Any, quantity: str) -> str:
    key = _semantic_key(name)
    for field, aliases in _PARAMETER_FIELD_ALIASES.items():
        if key in aliases:
            return field
    quantity_key = _semantic_key(quantity)
    for parameter_aliases, quantity_aliases in _QUANTITY_PARAMETER_ALIASES.values():
        if key in parameter_aliases and any(alias in quantity_key for alias in quantity_aliases):
            return "nominal_value"
    return ""


def _measurement_binding_value(
    field: str,
    measurement: dict[str, Any],
    schema: dict[str, Any],
) -> Any:
    value = measurement.get(field)
    if value in (None, "") or field == "channel":
        return value
    parameter_type = str(schema.get("type") or "string").strip().lower()
    target_unit = str(schema.get("unit") or "").strip()
    fallback_unit = str(measurement.get("unit") or "").strip()
    text = str(value).strip()
    parsed = _parse_number(text)
    if parameter_type in {"number", "integer", "float"} and target_unit and fallback_unit:
        if parsed is not None and not parsed[1]:
            return f"{text} {fallback_unit}"
    return value


def _explicit_range_rule(text: str, target_unit: str) -> dict[str, Any]:
    match = re.search(
        rf"({_SIGNED_NUMBER})\s*([A-Za-z%Ωμµ]+)?\s*(?:~|～|至|到)\s*"
        rf"({_SIGNED_NUMBER})\s*([A-Za-z%Ωμµ]+)?",
        str(text or ""),
    )
    if not match:
        return {}
    errors: list[str] = []
    lower = _convert_unit(
        Decimal(match.group(1)), str(match.group(2) or target_unit), target_unit, "lower_limit", errors,
    )
    upper = _convert_unit(
        Decimal(match.group(3)), str(match.group(4) or target_unit), target_unit, "upper_limit", errors,
    )
    if errors or lower is None or upper is None or lower > upper:
        return {}
    return {"lower_limit": float(lower), "upper_limit": float(upper)}


def _render_parameter(
    name: str,
    value: Any,
    schema: dict[str, Any] | None,
    errors: list[str],
) -> str | None:
    text = str(value).strip()
    if _UNSAFE_BINDING.search(text):
        errors.append(f"参数 {name} 包含不允许的控制符或命令分隔符")
        return None
    schema = schema or {}
    parameter_type = str(schema.get("type") or "string").strip().lower()
    allowed = schema.get("enum") if isinstance(schema.get("enum"), list) else []
    if allowed:
        matched = next((item for item in allowed if str(item).casefold() == text.casefold()), None)
        if matched is None:
            errors.append(f"参数 {name} 不在允许值集合：{', '.join(map(str, allowed))}")
            return None
        text = str(matched)

    if parameter_type not in {"number", "integer", "float"}:
        return text

    parsed = _parse_number(text)
    if parsed is None:
        errors.append(f"参数 {name} 必须是数值，当前为“{text}”")
        return None
    number, source_unit = parsed
    target_unit = str(schema.get("unit") or "").strip()
    converted = _convert_unit(number, source_unit, target_unit, name, errors)
    if converted is None:
        return None
    minimum = _decimal(schema.get("minimum", schema.get("min")))
    maximum = _decimal(schema.get("maximum", schema.get("max")))
    if minimum is not None and converted < minimum:
        errors.append(f"参数 {name}={converted:g} 小于手册下限 {minimum:g}")
    if maximum is not None and converted > maximum:
        errors.append(f"参数 {name}={converted:g} 大于手册上限 {maximum:g}")
    if parameter_type == "integer" and converted != converted.to_integral_value():
        errors.append(f"参数 {name} 必须是整数")
    return _format_decimal(converted)


def _parse_number(value: str) -> tuple[Decimal, str] | None:
    match = _NUMBER_WITH_UNIT.match(value.replace("μ", "u").replace("µ", "u").replace("Ω", "ohm"))
    if not match:
        return None
    try:
        return Decimal(match.group(1)), str(match.group(2) or "").strip()
    except InvalidOperation:
        return None


def _convert_unit(
    value: Decimal,
    source_unit: str,
    target_unit: str,
    name: str,
    errors: list[str],
) -> Decimal | None:
    if not target_unit:
        if source_unit:
            errors.append(f"参数 {name} 带单位 {source_unit}，但手册未声明命令单位")
            return None
        return value
    source = _unit_key(source_unit or target_unit)
    target = _unit_key(target_unit)
    if source not in _UNIT_DEFINITIONS or target not in _UNIT_DEFINITIONS:
        if source == target:
            return value
        errors.append(f"参数 {name} 的单位无法转换：{source_unit or '无单位'} → {target_unit}")
        return None
    source_dimension, source_scale = _UNIT_DEFINITIONS[source]
    target_dimension, target_scale = _UNIT_DEFINITIONS[target]
    if source_dimension != target_dimension:
        errors.append(f"参数 {name} 的单位量纲不一致：{source_unit} → {target_unit}")
        return None
    return value * source_scale / target_scale


def _materialize_optional_headers(command: str, errors: list[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        content = match.group(1).strip()
        if any(token in content for token in ("|", "{", "}", "<", ">")):
            errors.append(f"可选语法段无法自动确定：[{content}]")
            return match.group(0)
        return content

    previous = None
    while previous != command and _OPTIONAL_BLOCK.search(command):
        previous = command
        command = _OPTIONAL_BLOCK.sub(replace, command)
    return command


def _placeholder_name(match: re.Match[str]) -> str:
    return str(match.group(1) or match.group(2))


def _binding_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").casefold())


def _semantic_key(value: Any) -> str:
    return re.sub(r"[\W_]+", "", str(value or "").casefold(), flags=re.UNICODE)


def _unit_key(value: str) -> str:
    raw = str(value or "").strip().replace("μ", "u").replace("µ", "u")
    # SI 前缀区分大小写：mΩ 是毫欧，MΩ 是兆欧；mHz 与 MHz 同理。
    case_sensitive = {
        "mΩ": "milliohm", "mOhm": "milliohm", "mohm": "milliohm",
        "MΩ": "megaohm", "MOhm": "megaohm", "Mohm": "megaohm",
        "kΩ": "kohm", "KΩ": "kohm", "kOhm": "kohm",
        "GΩ": "gohm", "GOhm": "gohm",
        "mHz": "millihz", "MHz": "mhz", "GHz": "ghz", "kHz": "khz",
    }
    if raw in case_sensitive:
        return case_sensitive[raw]
    return raw.casefold().replace("ω", "ohm").replace("Ω", "ohm")


def _decimal(value: Any) -> Decimal | None:
    if value in (None, ""):
        return None
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return None


def _format_decimal(value: Decimal) -> str:
    result = format(value.normalize(), "f")
    if "." in result:
        result = result.rstrip("0").rstrip(".")
    return result or "0"
