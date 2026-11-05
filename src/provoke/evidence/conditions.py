"""Source-grounded condition extraction with conservative, reusable fact matching."""
import operator
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt
from provoke.clinical.context import clinical_view, normalized_value


class Predicate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    field: str
    operator: Literal['eq', 'ne', 'ge', 'gt', 'le', 'lt']
    value: StrictBool | StrictInt | StrictFloat | str | None
    unit: str | None
    condition: str | None
    modality: str | None
    treatment_phase: str | None
    quote: str = Field(min_length=1)


class SourceCondition(BaseModel):
    model_config = ConfigDict(extra='forbid')
    summary: str = ''
    evidence_id: str
    quote: str = Field(min_length=1)
    predicates: list[Predicate] = Field(max_length=12)
    exceptions: list[str]
    limitations: list[str]


class ConditionExtraction(BaseModel):
    model_config = ConfigDict(extra='forbid')
    conditions: list[SourceCondition] = Field(max_length=10)
    unresolved: list[str]


def source_metadata(source: dict) -> dict:
    keys = ('formal_title', 'source_type', 'version_year', 'publication_date', 'region',
            'retrieval_policy', 'published_corrections', 'revision_date', 'approval_date')
    return {k: source.get(k) for k in keys}


def evidence_scope(source: dict, as_of: str | None, region: str | None, time_sensitive=False) -> dict:
    policy = source.get('retrieval_policy') or {}
    return {'source_type': source.get('source_type'), 'version_year': source.get('version_year'),
            'publication_date': source.get('publication_date'), 'revision_date': source.get('revision_date'),
            'approval_date': source.get('approval_date'),
            'region': source.get('region'), 'retrieval_policy': policy,
            'corrections': [{'doi': c.get('doi'), 'date': c.get('online_date'), 'locations': c.get('locations'),
                'local_status': c.get('local_status')} for c in source.get('published_corrections') or []],
            'requested_as_of': as_of, 'requested_region': region,
            'historical_only': policy.get('mode') == 'historical_only',
            'current_status_verified': False,
            'freshness_gap': bool(time_sensitive),
            'notice': 'Version-specific local evidence; current regulatory/label status requires a current authoritative source.'}


def align_quote(quote: str, original: str) -> tuple:
    """Align PDF layout only; return raw characters/offsets, never fuzzy clinical text."""
    if quote and quote in original:
        start = original.index(quote)
        return quote, {'method': 'exact', 'start': start, 'end': start + len(quote)}
    for dehyphenate in (False, True):
        def canonical(text):
            skipped = set()
            if dehyphenate:
                for m in re.finditer(r'(?<=[A-Za-z])\s*-\s*\n\s*(?=[A-Za-z])', text):
                    skipped.update(range(m.start(), m.end()))
            offsets = [i for i, c in enumerate(text) if not c.isspace() and i not in skipped]
            return ''.join(text[i] for i in offsets), offsets
        needle, _ = canonical(quote)
        haystack, offsets = canonical(original)
        index = haystack.find(needle) if needle else -1
        if index >= 0:
            start, end = offsets[index], offsets[index + len(needle) - 1] + 1
            return original[start:end], {'method': 'pdf_whitespace_dehyphenation' if dehyphenate else 'pdf_whitespace',
                'start': start, 'end': end}
    return None, None


def match_conditions(proposals: list[dict], evidence: list[dict], facts: list[dict], subject_id: str) -> dict:
    by_id = {e['evidence_id']: e for e in evidence}
    view, accepted, rejected = clinical_view(facts, subject_id), [], []
    operations = {'eq': operator.eq, 'ne': operator.ne, 'ge': operator.ge, 'gt': operator.gt, 'le': operator.le, 'lt': operator.lt}
    for raw in proposals:
        proposal = SourceCondition.model_validate(raw).model_dump()
        original = by_id.get(proposal['evidence_id'], {}).get('original_text', '')
        aligned_quote, span = align_quote(proposal['quote'], original)
        if aligned_quote is None:
            rejected.append({'condition': proposal, 'reason': 'quote_not_in_submitted_evidence'})
            continue
        proposal['proposed_quote'], proposal['quote'] = proposal['quote'], aligned_quote
        proposal['quote_alignment'], proposal['unverified_constraints'] = span, []
        for kind in ('exceptions', 'limitations'):
            verified = []
            for q in proposal[kind]:
                aligned_quote, _ = align_quote(q, original)
                if aligned_quote is None:
                    proposal['unverified_constraints'].append({'kind': kind, 'text': q})
                else:
                    verified.append(aligned_quote)
            proposal[kind] = verified
        for predicate in proposal['predicates']:
            aligned_quote, span = align_quote(predicate['quote'], proposal['quote'])
            if span:
                span = {**span, 'start': span['start'] + proposal['quote_alignment']['start'],
                    'end': span['end'] + proposal['quote_alignment']['start']}
            else:
                aligned_quote, span = align_quote(predicate['quote'], original)
            if span is None:
                proposal['unverified_constraints'].append({'kind': 'predicate', 'text': predicate['quote']})
            predicate['proposed_quote'], predicate['quote'] = predicate['quote'], aligned_quote or predicate['quote']
            predicate['quote_alignment'] = span
        matches, dependencies = [], {}
        for predicate in proposal['predicates']:
            candidates = [f for f in view if f['field'] == predicate['field'] and all(
                predicate.get(k) is None or f.get(k) == predicate[k] for k in ('condition', 'modality', 'treatment_phase'))]
            value, unit = normalized_value(predicate)
            literal_number = type(predicate['value']) in (int, float) and not any(
                float(n) == predicate['value'] for n in re.findall(r'(?<![\d.])-?\d+(?:\.\d+)?', predicate['quote']))
            result, reason, ids = 'unknown', 'missing_or_ambiguous_patient_fact', []
            span = predicate['quote_alignment']
            parent = proposal['quote_alignment']
            if span is None:
                reason = 'predicate_quote_not_in_source'
            elif not parent['start'] <= span['start'] < span['end'] <= parent['end']:
                reason = 'predicate_outside_condition_span'
            elif isinstance(predicate['value'], str) and align_quote(predicate['value'], predicate['quote'])[0] is None:
                reason = 'scalar_text_not_literal_in_condition'
            elif literal_number:
                reason = 'threshold_not_in_source_quote'
            elif type(value) is bool:
                # Exposure, intolerance and contraindication cannot share an unverified boolean label.
                reason = 'boolean_source_semantics_unverified'
            elif len(candidates) == 1 and candidates[0]['status'] in ('known', 'negated'):
                fact = candidates[0]
                actual, actual_unit = normalized_value(fact)
                ids = fact.get('contributing_fact_ids', [fact['id']])
                dependencies.update({i: i for i in ids})
                if (type(actual) is bool) != (type(value) is bool) or actual_unit != unit:
                    reason = 'incompatible_fact_type_or_unit'
                else:
                    try:
                        result, reason = ('met' if operations[predicate['operator']](actual, value) else 'not_met'), 'literal_comparison_only'
                    except TypeError:
                        reason = 'incompatible_fact_type'
            matches.append(dict(predicate=predicate, status=result, reason=reason, fact_refs=ids))
        status = ('unknown' if proposal['unverified_constraints'] or not matches or any(m['status'] == 'unknown' for m in matches) else
            'conditional' if proposal['exceptions'] or proposal['limitations'] else
            'not_met' if any(m['status'] == 'not_met' for m in matches) else 'criteria_matched')
        accepted.append(dict(proposal, match_status=status, matches=matches, dependencies=dependencies,
            exception_assessment='unresolved' if proposal['exceptions'] or proposal['unverified_constraints'] else 'not_extracted_not_proof_of_absence',
            semantic_validation='model_extracted_condition_requires_clinical_review'))
    return {'status': 'partial' if rejected or any(c['unverified_constraints'] for c in accepted) else 'ok' if accepted else 'empty', 'conditions': accepted,
            'rejected': rejected, 'automatic_treatment_eligibility': False,
            'limitation': 'Exact quotes and scalar matching only; conditional/disjunctive semantics and completeness require review. Never an automated prescription.'}
