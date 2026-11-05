"""Source-defined HCM calculators. Pure arithmetic; no model or network calls."""
import math


AF_SOURCE = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12354316/'
KIDS_SOURCE = 'https://jamanetwork.com/journals/jamacardiology/fullarticle/2747608'
HCMSQ_SOURCE = ('https://www.bmsmedical.com/content/dam/bms-medical/pdf/'
                'HCMSQ%20v2.0%207d-recall%20manual%20v1.0.pdf')

UNITS = {'age_years': 'years', 'age_at_diagnosis_years': 'years',
         'la_diameter_mm': 'mm', 'max_wall_thickness_z': 'z_score',
         'la_diameter_z': 'z_score', 'lvot_gradient_mmhg': 'mmHg', 'nyha_class': 'class'}
FIELD_LABELS = {
    'age_at_diagnosis_years': '首次确诊HCM年龄（儿童需确认首次表现不早于1岁）',
    'hcm_diagnosis': '已确诊肥厚型心肌病', 'prior_af': '既往或目前房颤',
    'nyha_class': '窦性心律时NYHA心功能分级（I至IV）',
    'la_diameter_method': '左房前后径：超声胸骨旁长轴（非容积或CMR）',
    'prior_sustained_vt_vf': '既往持续性室速或心室颤动',
    'syndromic_or_metabolic_hcm': '综合征、神经肌肉病或先天代谢异常所致HCM',
    'hcm_presentation_before_one_year': '1岁前已有HCM表现（不是仅看后来确诊年龄）',
    'max_wall_thickness_z': '最大左室壁厚Z分数（Lopez 2017体表面积校正）',
    'la_diameter_z': '左房直径Z分数（Neilan 2009体表面积校正）',
    'max_wall_thickness_z_reference': '最大壁厚Z分数参考：lopez_2017',
    'la_diameter_z_reference': '左房直径Z分数参考：neilan_2009',
    'lvot_gradient_method': '最大静息或Valsalva连续波多普勒流出道压差，非运动激发',
}
METHOD_SPECS = {
    'hcm_af': {
        'required_fields': ['age_years', 'age_at_diagnosis_years', 'la_diameter_mm',
            'nyha_class', 'prior_af', 'hcm_diagnosis', 'la_diameter_method'],
        'outcome': 'new_onset_atrial_fibrillation', 'time_horizon_years': 5,
        'source_references': [AF_SOURCE,
            'https://professional.heart.org/en/guidelines-and-statements/hcm-af-risk-calculator',
            'https://doi.org/10.1161/CIRCEP.120.009796'],
    },
    'hcm_risk_kids': {
        'required_fields': ['age_years', 'age_at_diagnosis_years', 'hcm_diagnosis',
            'prior_sustained_vt_vf', 'syndromic_or_metabolic_hcm', 'unexplained_syncope',
            'hcm_presentation_before_one_year',
            'nsvt', 'max_wall_thickness_z', 'la_diameter_z', 'max_wall_thickness_z_reference',
            'la_diameter_z_reference', 'lvot_gradient_mmhg', 'lvot_gradient_method'],
        'outcome': 'sudden_cardiac_death_or_equivalent_event', 'time_horizon_years': 5,
        'source_references': [KIDS_SOURCE, 'https://hcmriskkids.org/'],
    },
    'hcmsq': {'required_fields': [], 'outcome': 'patient_reported_symptom_burden',
              'time_horizon_years': None, 'source_references': [HCMSQ_SOURCE]},
}
BOOLEAN_FIELDS = {'prior_af', 'hcm_diagnosis', 'prior_sustained_vt_vf',
                  'syndromic_or_metabolic_hcm', 'hcm_presentation_before_one_year',
                  'unexplained_syncope', 'nsvt'}


def calculate(method: str, values: dict) -> dict:
    """Explicit types/units and complete inputs only; never impute absent negatives.

    Caller must ground inputs and model-specific definitions in the same patient's
    records. NSVT means >=3 ventricular beats >=120 bpm for <30 s, from >=24 h
    ambulatory ECG; unexplained syncope has no identified alternative cause.
    Values use canonical units above, not raw strings or unconverted measurements.
    """
    if type(method) is not str or method not in METHOD_SPECS:
        return {'status': 'invalid_input', 'reason': 'Unknown calculation method'}
    spec = METHOD_SPECS[method]
    result = {'method': method, 'outcome': spec['outcome'],
              'time_horizon_years': spec['time_horizon_years'],
              'source_references': list(spec['source_references']),
              'validation_status': 'engineering_checks_only'}
    if method == 'hcm_af':
        result['validation_note'] = (
            'validation_status refers only to the Provoke implementation, not the original HCM-AF method. '
            'The original method has published development/validation (2021) and subsequent external validation (2025); '
            'see source_references. This implementation has not undergone independent clinical validation.')
    if type(values) is not dict:
        return dict(result, status='invalid_input', reason='values must be a dictionary')
    if method == 'hcmsq':
        return dict(result, status='not_applicable', enabled=False,
            reason='HCMSQ disabled: selected version, validated Chinese language and use permission '
                   'not verified; official v2.0 7-day manual states validation is ongoing. '
                   'Do not substitute a homemade translation or the 24-hour validation.')
    required = spec['required_fields']
    missing = [field for field in required if values.get(field) is None]
    invalid = ['Unknown input field: ' + str(field) for field in values if field not in required]
    for field in required:
        value = values.get(field)
        if value is None:
            continue
        if field in BOOLEAN_FIELDS:
            valid = type(value) is bool
        elif field in UNITS:
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
            if valid and field not in ('max_wall_thickness_z', 'la_diameter_z'):
                valid = value >= 0
            if field == 'la_diameter_mm' and valid:
                valid = value > 0
            if field == 'nyha_class':
                valid = type(value) is int and 1 <= value <= 4
        else:
            valid = type(value) is str and bool(value.strip())
        if not valid:
            invalid.append('Invalid type, nonfinite value or impossible value: ' + field)
    if not invalid and not any(field in missing for field in ('age_years', 'age_at_diagnosis_years')):
        if values['age_at_diagnosis_years'] > values['age_years']:
            invalid.append('Age at diagnosis cannot exceed age at evaluation')
    if invalid:
        return dict(result, status='invalid_input', invalid_reasons=invalid, missing_fields=missing)
    if missing:
        return dict(result, status='insufficient_data', missing_fields=missing)
    inapplicable = []
    if values['hcm_diagnosis'] is False:
        inapplicable.append('Requires an established HCM diagnosis')
    if method == 'hcm_af':
        if values['prior_af']:
            inapplicable.append('Incident AF model is not applicable after AF has been diagnosed')
        if values['la_diameter_method'] != 'echo_parasternal_long_axis':
            inapplicable.append('Requires transverse LA diameter on parasternal-long-axis echocardiography')
        if inapplicable:
            return dict(result, status='not_applicable', not_applicable_reasons=inapplicable)
        score = (2 * math.floor(values['la_diameter_mm'] / 6)
                 + 3 * math.floor(values['age_years'] / 10)
                 - 2 * math.floor(values['age_at_diagnosis_years'] / 10)
                 + 3 * (values['nyha_class'] >= 2))
        index = score * 0.186 - 3.923
        baseline = 0.893
        result.update(score=score, risk_group='low' if score < 18 else 'intermediate' if score < 22 else 'high',
            interpretation='Incident AF only; not SCD, stroke risk, or an anticoagulation decision.')
    else:
        if (not 1 <= values['age_years'] <= 16 or values['age_at_diagnosis_years'] < 1
                or values['hcm_presentation_before_one_year']):
            inapplicable.append('Model population: ages 1–16 and no HCM presentation before age 1')
        for field in ('prior_sustained_vt_vf', 'syndromic_or_metabolic_hcm'):
            if values[field]:
                inapplicable.append('Excluded model population: ' + field)
        for field, expected in [('max_wall_thickness_z_reference', 'lopez_2017'),
                ('la_diameter_z_reference', 'neilan_2009'),
                ('lvot_gradient_method', 'rest_or_valsalva')]:
            if values[field] != expected:
                inapplicable.append('Requires model-specific definition: ' + field + '=' + expected)
        if inapplicable:
            return dict(result, status='not_applicable', not_applicable_reasons=inapplicable)
        wall = values['max_wall_thickness_z']
        try:
            index = (0.2171364 * (wall - 11.09) - 0.0047562 * (wall ** 2 - 174.12)
                     + 0.130365 * (values['la_diameter_z'] - 1.92)
                     + 0.429624 * values['unexplained_syncope'] + 0.1861694 * values['nsvt']
                     - 0.0065555 * (values['lvot_gradient_mmhg'] - 21.8))
        except OverflowError:
            return dict(result, status='invalid_input', invalid_reasons=['Numerical overflow'])
        baseline = 0.949437808
        if not math.isfinite(index):
            return dict(result, status='invalid_input', invalid_reasons=['Numerical overflow'])
        result.update(prognostic_index=index,
            interpretation='Five-year SCD/equivalent composite; not a stand-alone ICD recommendation.')
    try:
        if not math.isfinite(index):
            raise OverflowError
        probability = -math.expm1(math.log(baseline) * math.exp(index)) * 100
    except (OverflowError, ValueError):
        return dict(result, status='invalid_input', invalid_reasons=['Numerical overflow'])
    result.update(status='ok', result_value=probability, result_unit='%', risk_5yr_percent=probability)
    return result
