"""Tool-neutral observation views and deterministic longitudinal comparisons."""
import itertools
import math
from provoke.clinical.toolbox import HISTORY_LABELS
from datetime import date

UNIT_SCALE = {'mm': ('mm', 1), '毫米': ('mm', 1), 'cm': ('mm', 10), '厘米': ('mm', 10),
    'mmhg': ('mmHg', 1), '毫米汞柱': ('mmHg', 1), '%': ('%', 1), '％': ('%', 1),
    'percent': ('%', 1), 'years': ('years', 1), 'year': ('years', 1), '岁': ('years', 1),
    'bpm': ('bpm', 1), 'ml': ('mL', 1), 'l': ('mL', 1000), 'kg': ('kg', 1)}
CONTEXT_KEYS = ('subject_id', 'field', 'condition', 'modality', 'treatment_phase')


def normalized_value(item: dict) -> tuple:
    value, unit = item.get('value'), item.get('unit')
    if item.get('field')=='la_diameter_method':
        from provoke.clinical.inputs import method_value
        value=method_value('la_diameter_method',value)
    if type(value) in (int, float):
        target, factor = UNIT_SCALE.get((unit or '').lower().replace(' ', ''), (unit, 1))
        return value * factor, target
    return value, unit


def equivalent(left: dict, right: dict) -> bool:
    a, ua = normalized_value(left)
    b, ub = normalized_value(right)
    if ua != ub or type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b and ua == ub
    return math.isclose(a, b, abs_tol=1e-9) if type(a) in (int, float) and type(b) in (int, float) else a == b


def clinical_view(facts: list[dict], subject_id: str) -> list[dict]:
    """Keep every measurement context; tools select their own inputs separately."""
    groups = {}
    for item in facts:
        if item.get('active', True) and item['subject_id'] == subject_id:
            groups.setdefault(tuple(item.get(k) for k in CONTEXT_KEYS), []).append(item)
    result = []
    for items in groups.values():
        if items[0]['field'] in HISTORY_LABELS:
            result.extend(dict(item,contributing_fact_ids=[item['id']]) for item in items)
            continue
        dates = {i.get('date') for i in items}
        latest = max(i.get('date') or '' for i in items)
        candidates = items if None in dates and len(dates) > 1 else [i for i in items if (i.get('date') or '') == latest]
        uncertain = any(i['status'] in ('unknown', 'conflicting') for i in candidates)
        conflict = (None in dates and len(dates) > 1) or any(not equivalent(i, candidates[-1]) for i in candidates)
        row = dict(candidates[-1], contributing_fact_ids=[i['id'] for i in candidates])
        if conflict or uncertain:
            row.update(value=None, status='conflicting' if conflict else candidates[-1]['status'])
        result.append(row)
    return result


def compare_observations(facts: list[dict], subject_id: str, fields: list[str]) -> dict:
    rows = [dict(f, normalized_value=normalized_value(f)[0], normalized_unit=normalized_value(f)[1])
            for f in facts if f['subject_id'] == subject_id and f.get('active', True) and (not fields or f['field'] in fields)]
    rows.sort(key=lambda f: (f['field'], f.get('date') or '', f['id']))
    pairs, omitted = [], 0
    for left, right in itertools.combinations(rows, 2):
        if left['field'] != right['field']:
            continue
        if len(pairs) >= 100:
            omitted += 1
            continue
        reasons = []
        if any(r['status'] not in ('known', 'negated') for r in (left, right)):
            reasons.append('unresolved_observation')
        for r in (left, right):
            try: date.fromisoformat(r.get('date') or '')
            except ValueError: reasons.append('missing_or_invalid_date')
        if left.get('date') == right.get('date'):
            reasons.append('same_date_not_longitudinal_change')
        if any(not r.get('modality') or r['modality'].lower() == 'unknown' for r in (left, right)):
            reasons.append('unknown_modality')
        elif left['modality'].lower() != right['modality'].lower():
            reasons.append('different_modality')
        for key in ('condition', 'treatment_phase'):
            if left.get(key) != right.get(key):
                reasons.append('different_' + key)
        numeric = all(type(r['normalized_value']) in (int, float) for r in (left, right))
        if not numeric:
            reasons.append('non_numeric_observation')
        if left['normalized_unit'] != right['normalized_unit'] or numeric and not left['normalized_unit']:
            reasons.append('incompatible_or_unknown_units')
        pairs.append({'field': left['field'], 'from_fact': left['id'], 'to_fact': right['id'],
            'comparability': 'not_directly_comparable' if reasons else 'comparable',
            'reasons': sorted(set(reasons)), 'delta': None if reasons else right['normalized_value'] - left['normalized_value'],
            'unit': left['normalized_unit'], 'condition': left.get('condition'), 'modality': left.get('modality')})
    return {'status': 'ok' if rows else 'insufficient_data', 'subject_id': subject_id,
            'observations': rows, 'comparisons': pairs, 'omitted_comparisons': omitted,
            'dependencies': {r['id']: r['id'] for r in rows},
            'interpretation_limit': 'A comparable numerical difference does not establish progression, measurement significance or treatment failure.'}
