"""Bounded tool dispatch with conservative, text-grounded scalar provenance checks."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import re
import time


TOOLBOX_VERSION = "phase2a-toolbox-20261011"
_CATALOG = json.loads((Path(__file__).parent / "contracts.json").read_text(encoding="utf-8"))
_PARAMETERS = {row["function_schema"]["function"]["name"]:
               row["function_schema"]["function"]["parameters"] for row in _CATALOG["tools"]}
_CONTEXT_KEYS = set(_CATALOG["argument_context"]["required_per_clinical_argument"])


def _json_value(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float and math.isfinite(value):
        return
    if type(value) is list:
        for item in value:
            _json_value(item)
        return
    if type(value) is dict and all(type(k) is str for k in value):
        for item in value.values():
            _json_value(item)
        return
    raise ValueError("Action must contain only finite JSON values with string object keys.")


def _check_arguments(arguments, schema):
    """Validate the declared JSON shape at every depth without converting values."""
    _json_value(arguments)
    def equal(a, b):
        if type(a) is dict and type(b) is dict:
            return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
        if type(a) is list and type(b) is list:
            return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        if type(a) is bool or type(b) is bool:
            return type(a) is type(b) and a == b
        return a == b
    def check(value, rule, path):
        allowed = rule.get('type')
        allowed = allowed if isinstance(allowed, list) else [allowed] if allowed else []
        kind = {str:'string', bool:'boolean', int:'integer', float:'number',
                list:'array', dict:'object', type(None):'null'}[type(value)]
        if allowed and kind not in allowed and not (kind == 'integer' and 'number' in allowed):
            raise ValueError(f'Invalid type for {path}')
        if 'enum' in rule and not any(equal(value, option) for option in rule['enum']):
            raise ValueError(f'Invalid enum for {path}')
        if type(value) is dict:
            properties = rule.get('properties', {})
            extra = rule.get('additionalProperties', True)
            if set(rule.get('required', [])) - value.keys() or extra is False and set(value) - properties.keys():
                raise ValueError(f'Unknown or missing tool argument: {path}')
            for key, item in value.items():
                if key in properties:check(item, properties[key], f'{path}.{key}')
                elif isinstance(extra, dict):check(item, extra, f'{path}.{key}')
        elif type(value) is list:
            if not rule.get('minItems', 0) <= len(value) <= rule.get('maxItems', math.inf):
                raise ValueError(f'Invalid item count for {path}')
            for index, item in enumerate(value):check(item, rule.get('items', {}), f'{path}[{index}]')
            if rule.get('uniqueItems') and any(equal(item, old) for i, item in enumerate(value) for old in value[:i]):
                raise ValueError(f'Duplicate items for {path}')
        elif type(value) is str:
            if not rule.get('minLength', 0) <= len(value) <= rule.get('maxLength', math.inf):
                raise ValueError(f'Invalid length for {path}')
            if 'pattern' in rule and not re.search(rule['pattern'], value):
                raise ValueError(f'Invalid format for {path}')
        elif type(value) in (int, float):
            if not rule.get('minimum', -math.inf) <= value <= rule.get('maximum', math.inf):
                raise ValueError(f'Invalid numeric range for {path}')
    if type(arguments) is not dict:
        raise ValueError('arguments must be an object')
    check(arguments, schema, 'arguments')


def validate_action(action):
    """Return None for one valid action; raise ValueError before any tool execution."""
    _json_value(action)
    if type(action) is not dict:
        raise ValueError("Exactly one action object is required")
    kind = action.get("action")
    allowed = {"action", "information_gap"}
    if kind == "tool":
        allowed |= {"tool_name", "arguments"}
        if action.get("tool_name") == "calculate_adult":
            allowed.add("argument_context")
    if kind not in ("answer", "clarify", "tool") or set(action) - allowed:
        raise ValueError("Invalid action or extra action fields")
    if "information_gap" in action and (type(action["information_gap"]) is not str or
                                         len(action["information_gap"]) > 500):
        raise ValueError("information_gap must be a string of at most 500 characters")
    if kind != "tool":
        return
    name = action.get("tool_name")
    if type(name) is not str or name not in _PARAMETERS:
        raise ValueError("Unregistered tool")
    _check_arguments(action.get("arguments"), _PARAMETERS[name])
    context = action.get("argument_context", [])
    if type(context) is not list:
        raise ValueError("argument_context must be an array")
    for item in context:
        if type(item) is not dict or set(item) - _CONTEXT_KEYS:
            raise ValueError("Invalid argument_context entry")
        if type(item.get("field")) is not str or item["field"] not in _PARAMETERS["calculate_adult"]["properties"]:
            raise ValueError("Unknown argument_context field")


# shortcut: finite phrases check provenance, not full clinical meaning; expand only after reviewed failures.
_LABELS = {
    "age_years": r"年龄|age|(?=\d+(?:\.\d+)?\s*岁)",
    "max_wall_thickness_mm": r"最大(?:左室)?室壁厚(?:度)?|最大左室壁厚(?:度)?|最大壁厚|maximum\s+(?:LV\s+)?wall\s+thickness|MWT",
    "la_diameter_mm": r"左房(?:前后)?径|左心房(?:前后)?径|LA\s+(?:anteroposterior\s+)?diameter|left\s+atrial\s+(?:AP\s+)?diameter",
    "lvot_gradient_mmhg": r"LVOT\s*(?:最大|峰值|静息|Valsalva(?:激发)?|激发)?(?:压差|梯度)|LVOT\s+(?:(?:peak|maximum)\s+)?gradient|左室流出道(?:最大|峰值|静息|Valsalva(?:激发)?|激发)?(?:压差|梯度)",
    "lvef_percent": r"LVEF|左室射血分数|ejection\s+fraction",
    "family_history_scd": r"家族猝死(?:史)?|猝死家族史|一(?:[、和及与/]?二)?级亲属.{0,30}猝死|family\s+history\s+of\s+(?:SCD|sudden\s+(?:cardiac\s+)?death)",
    "nsvt": r"NSVT|非持续性室(?:性心动过速|速)",
    "unexplained_syncope": r"(?:不明原因|原因不明|无法解释)(?:的)?晕厥|unexplained\s+syncope|(?:没有|从未(?:发生)?|否认|无)\s*(?:过)?晕厥|\bno\s+syncope",
    "prior_cardiac_arrest_or_sustained_vt_vf": r"心脏骤停|心搏骤停|(?<!非)持续性(?:室速|VT|室性心律失常)|室颤|(?<![A-Za-z])VF(?![A-Za-z])|cardiac\s+arrest|(?<!non-)sustained\s+VT|ventricular\s+fibrillation",
    "syndromic_or_metabolic_hcm": r"综合征(?:性)?|代谢(?:性|病)|syndromic|metabolic|Fabry|RASopathy",
    "competitive_athlete": r"竞技运动员|竞技训练|竞技(?:运动|体育|活动|比赛)|竞赛运动员|精英运动员|competitive\s+athlete|elite\s+athlete",
    "prior_septal_reduction": r"室间隔减容|室间隔切除|酒精消融|化学消融|septal\s+reduction|myectomy|septal\s+ablation",
    "lv_apical_aneurysm": r"心尖(?:部)?室壁瘤|apical\s+aneurysm",
    "extensive_lge_gte15pct": r"广泛(?:的)?LGE|广泛(?:的)?延迟强化|extensive\s+LGE|LGE\s*(?:≥|>=)\s*15\s*%",
}
_UNITS = {"age_years": (r"岁|years?|yrs?", {"years", "year", "yr", "岁"}),
          "max_wall_thickness_mm": (r"mm(?![A-Za-z])|毫米", {"mm", "毫米"}),
          "la_diameter_mm": (r"mm(?![A-Za-z])|毫米", {"mm", "毫米"}),
          "lvot_gradient_mmhg": (r"mm\s*Hg|毫米汞柱", {"mmhg", "毫米汞柱"}),
          "lvef_percent": (r"%|％", {"%", "％", "percent"})}
_UNKNOWN = r"未知|不详|不明确|不清楚|不确定|(?:无法|不能|尚不能|难以|不)(?:完全)?排除|疑似|可能|未(?:提供|记录|明确|确认|报告|询问|做|行|查|检查|检测|评估|排除)|待(?:查|核|确认)|unknown|uncertain|not\s+(?:assessed|tested|known|excluded)"
_NEGATIVE = r"从未|未见|未发现|未接受|未行过|已排除|否认|没有|不是|并非|无|阴性|\bno\b|\bnot\b|\babsent\b|negative|excluded|denies"
_ABSENCE_COVERAGE = {
    "prior_cardiac_arrest_or_sustained_vt_vf": [r"心脏骤停|心搏骤停|cardiac\s+arrest", r"(?<!非)持续性(?:室速|VT|室性心律失常)|(?<!non-)sustained\s+VT", r"持续性室性心律失常|室颤|(?<![A-Za-z])VF(?![A-Za-z])|ventricular\s+fibrillation"],
    "syndromic_or_metabolic_hcm": [r"综合征(?:性)?|syndromic", r"代谢(?:性|病)|metabolic"],
    "prior_septal_reduction": [r"室间隔减容|septal\s+reduction|室间隔切除|myectomy", r"室间隔减容|septal\s+reduction|酒精消融|化学消融|septal\s+ablation"],
}
_SEPARATOR = r"[；;。\n，,!?！？]|(?<!\d)\.(?!\d)|但是|但|然而|\bbut\b"

SECONDARY_HISTORY = 'prior_cardiac_arrest_or_sustained_vt_vf'
HISTORY_LABELS = {
    'prior_cardiac_arrest': r'心脏骤停|心搏骤停|cardiac\s+arrest',
    'prior_sustained_vt': r'(?<!非)持续性(?:室速|室性心动过速|VT)|(?<!non-)sustained\s+(?:VT|ventricular\s+tachycardia)',
    'prior_vf': r'室颤|心室颤动|(?<![A-Za-z])VF(?![A-Za-z])|ventricular\s+fibrillation',
}
HISTORY_UMBRELLA = r'(?<!非)持续性室性心律失常'
_LABELS.update(HISTORY_LABELS)


def history_observations(field, text):
    """Resolve each named event's polarity, never lend another event's unknown/positive."""
    if re.search(r'更正|纠正|记录有误|写错', text):
        correction = re.search(r'实际|应为|正确(?:为|是)', text)
        if correction:text=text[correction.end():]
    result = []
    pattern = '|'.join(f'(?P<e{i}>{p})' for i, p in enumerate([*HISTORY_LABELS.values(), HISTORY_UMBRELLA]))
    names = [*HISTORY_LABELS, 'umbrella']
    for clause in _clauses(text):
        matches = list(re.finditer(pattern, clause, re.I))
        prior = None
        for i, match in enumerate(matches):
            name = names[int(match.lastgroup[1:])]
            prefix = clause[matches[i-1].end() if i else 0:match.start()]
            suffix = clause[match.end():matches[i+1].start() if i+1 < len(matches) else len(clause)]
            # A modifier after this event ends before enumeration or the next event's prefix.
            suffix = re.split(r'[、]|(?:或|及|和|与)', suffix, maxsplit=1)[0]
            prefix = re.split(r'[、]', prefix)[-1]
            value = (None if re.search(_UNKNOWN, prefix + suffix, re.I) else
                     False if re.search(_NEGATIVE, prefix + suffix, re.I) else
                     True if re.search(r'有|曾|发生|记录证实|\bpresent\b|\bhistory of\b', prefix, re.I) else
                     prior if i and re.fullmatch(r'\s*[、及和或与/\s]*', prefix) else None)
            if name == field or name == 'umbrella' and field != 'prior_cardiac_arrest':
                result.append(value)
            prior = value
    return result


def _clauses(text):
    # An explicit enumeration belongs to its parent clause, including its negation.
    text = re.sub(r'[，,]\s*(包括|包含|including\b)\s*', r' \1 ', text, flags=re.I)
    return re.split(_SEPARATOR, text)


def clinical_literal(field, text):
    """A treatment not received is not an assessment not performed."""
    if field == 'prior_septal_reduction' and not re.search(r'评估|检查|核实|确认', text):
        text = re.sub(r'未(?:做|行)(?:过)?(?=\s*(?:室间隔减容(?:治疗)?|室间隔切除(?:术)?|酒精消融(?:治疗|术)?))', '未接受', text)
    if field == 'competitive_athlete':
        text = re.sub(r'非(?=竞技运动员|竞赛运动员|精英运动员)', '不是', text)
        text = re.sub(r'(?:不|未)(?:参加|参与|从事|进行)(?=\s*竞技(?:运动|体育|活动|比赛|训练))', '没有', text)
    return text


def _observations(field, text):
    """Return explicit matching facts; None denotes unresolved mentions."""
    if field in HISTORY_LABELS:
        return history_observations(field, text)
    observations = []
    for clause in _clauses(text):
        label = re.search(_LABELS[field], clause, re.I)
        if field == "age_years" and not label:
            label = re.search(r"\d+(?:\.\d+)?\s*岁", clause)
        if not label:
            continue
        clause = clinical_literal(field, clause)
        if re.search(_UNKNOWN, clause, re.I):
            observations.append(None)
            continue
        if field not in _UNITS:
            present = not bool(re.search(_NEGATIVE, clause, re.I))
            other_labels = [m for other, pattern in _LABELS.items() if other != field and other not in _UNITS
                            for m in re.finditer(pattern, clause, re.I)]
            mixed_polarity = not present and re.search(r"有|发现|存在|阳性|\bpresent\b|\bpositive\b|\bdetected\b",
                                                       re.sub(_NEGATIVE, "", clause, flags=re.I), re.I)
            negative = re.search(_NEGATIVE, clause, re.I)
            shared_negative = negative and negative.start() <= min([label.start()] + [m.start() for m in other_labels])
            if (other_labels and not shared_negative) or mixed_polarity:
                observations.append(None)
                continue
            if field == 'family_history_scd' and present and label.group().lower() == '家族猝死':
                observations.append(None)
                continue
            subset = re.search(r'级亲属中的?|级亲属\s*[:：]\s*(?=父|母|兄|弟|姐|妹|儿|女|子)', clause)
            if (field == 'family_history_scd' and not present and subset and not re.match(
                    r'\s*(?:所有(?:人|成员|亲属)|全体(?:成员|亲属)|全部(?:成员|亲属))', clause[subset.end():])):
                observations.append(None)
                continue
            if not present and any(not re.search(pattern, clause, re.I) for pattern in _ABSENCE_COVERAGE.get(field, [])):
                observations.append(None)
            else:
                observations.append(present)
            continue
        if re.search(_NEGATIVE, clause, re.I):
            observations.append(None)
            continue
        unit = _UNITS[field][0]
        number = r"(?P<value>-?\d+(?:\.\d+)?)\s*(?:" + unit + r")"
        prefix = r"(?:" + _LABELS[field] + r")[^\d;；，,。\n]{0,24}"
        pattern = number if field == "age_years" else prefix + number
        matches = list(re.finditer(pattern, clause, re.I))
        if field == "lvot_gradient_mmhg" and (not re.search(r"静息|rest|Valsalva|乏氏", clause, re.I) or
                                                re.search(r"运动|exercise", clause, re.I)):
            observations.append(None)
        else:
            observations.extend(float(match.group("value")) for match in matches)
    return observations


def _provenance_reason(field, value, records, messages):
    if len(records) != 1 or not _CONTEXT_KEYS <= records[0].keys():
        return "missing_or_duplicate_context"
    item = records[0]
    if item["status"] != "known" or item["value"] != value or (type(item["value"]) is bool) != (type(value) is bool):
        return "unknown_conflict_or_value_mismatch"
    if item["origin"] not in _CATALOG["argument_context"]["origins"]:
        return "unsupported_origin"
    index, quote = item["message_index_or_report_location"], item["quote"]
    if type(index) is not int or not 1 <= index <= len(messages):
        return "invalid_user_message_index"
    message = messages[index - 1]
    if type(quote) is not str or not quote or quote not in message:
        return "quote_not_in_user_message"
    if field in _UNITS and (type(item["unit"]) is not str or item["unit"].lower() not in _UNITS[field][1]):
        return "unit_mismatch"
    if field == "lvot_gradient_mmhg" and (type(item["measurement_condition"]) is not str or
            not re.search(r"rest|静息|Valsalva|乏氏", item["measurement_condition"], re.I)):
        return "unverified_measurement_condition"
    facts = _observations(field, quote)
    if not facts or any(fact is None or fact != value for fact in facts):
        return "source_does_not_confirm_field_value_unit_or_condition"
    quote_start = message.find(quote)
    quote_end = quote_start + len(quote)
    left, right = 0, len(message)
    for separator in re.finditer(_SEPARATOR, message):
        if separator.end() <= quote_start:
            left = separator.end()
        elif separator.start() >= quote_end:
            right = separator.start()
            break
    if any(fact is None or fact != value for fact in _observations(field, message[left:right])):
        return "surrounding_source_negates_or_qualifies_quote"
    later = [message[quote_end:]] + messages[index:]
    if any(fact is None or fact != value for text in later for fact in _observations(field, text)):
        return "later_conflict_or_correction"
    return None


def ground_calculator_action(action, messages):
    """Reuse the frozen provenance checker without asking the model to invent quotes."""
    result = copy.deepcopy(action)
    if result.get('tool_name') != 'calculate_adult':
        return result
    result['argument_context'] = []
    units = {'age_years': 'years', 'max_wall_thickness_mm': 'mm', 'la_diameter_mm': 'mm',
             'lvot_gradient_mmhg': 'mmHg', 'lvef_percent': '%'}
    for field, value in result['arguments'].items():
        if value is None:
            continue
        found = False
        for index in reversed(range(len(messages))):
            for quote in _clauses(messages[index]):
                if not quote.strip():
                    continue
                item = dict(field=field, value=value, status='known', origin='user_statement',
                            message_index_or_report_location=index + 1, quote=quote,
                            unit=units.get(field), measurement_condition=quote if field == 'lvot_gradient_mmhg' else None)
                if _provenance_reason(field, value, [item], messages) is None:
                    result['argument_context'].append(item)
                    found = True
                    break
            if found:
                break
    return result


class Toolbox:
    def __init__(self, corpus, assets_dir):
        self.corpus = corpus
        spec = importlib.util.spec_from_file_location("_six_group_adult", Path(assets_dir) / "calculator/adult_tool.py")
        self.adult = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.adult)

    def dispatch(self, action, user_messages, call_id):
        start = time.monotonic()
        event = dict(call_id=call_id, tool_name=None, tool_version=TOOLBOX_VERSION,
                     arguments=None, argument_context=[], raw_result=None, status="invalid_action",
                     elapsed_seconds=0.0, entered_final_context=False)
        try:
            _json_value(action)
            if type(action) is dict:
                event.update(tool_name=action.get("tool_name"), arguments=copy.deepcopy(action.get("arguments")),
                             argument_context=copy.deepcopy(action.get("argument_context", [])))
            validate_action(action)
            if action["action"] != "tool":
                raise ValueError("dispatch requires a tool action")
        except (ValueError, TypeError, RecursionError) as exc:
            event["raw_result"] = {"status": "invalid_action", "error": str(exc)}
            event["elapsed_seconds"] = time.monotonic() - start
            return event
        try:
            name, arguments = action["tool_name"], copy.deepcopy(action["arguments"])
            if name == "calculate_adult":
                messages = [m if type(m) is str else m["content"] for m in user_messages
                            if type(m) is str or (type(m) is dict and m.get("role") == "user" and type(m.get("content")) is str)]
                rejected = []
                for field, value in arguments.items():
                    if value is None:
                        continue
                    records = [item for item in event["argument_context"] if item["field"] == field]
                    reason = _provenance_reason(field, value, records, messages)
                    if reason:
                        arguments[field] = None
                        rejected.append(dict(field=field, rejected_value=value, reason=reason))
                event.update(tool_version=self.adult.TOOL_VERSION, effective_arguments=arguments,
                             provenance_rejections=rejected)
                result = self.adult.calculate_adult(arguments)
            elif name == "search_evidence":
                result = self.corpus.search(arguments["query"], source_ids=arguments.get("source_ids"))
            else:
                result = self.corpus.read_source(arguments["source_id"], arguments["pdf_pages"])
            event.update(raw_result=result, status=result["status"])
        except Exception as exc:
            event.update(status="failed", raw_result={"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        event["elapsed_seconds"] = time.monotonic() - start
        return event
