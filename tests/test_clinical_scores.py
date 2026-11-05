"""Deterministic arithmetic and applicability checks; not clinical validation."""
import copy
import json
import unittest

from provoke.clinical.scores import calculate


AF = dict(age_years=62, age_at_diagnosis_years=49, la_diameter_mm=43,
          nyha_class=2, prior_af=False, hcm_diagnosis=True,
          la_diameter_method='echo_parasternal_long_axis')
KIDS = dict(age_years=11, age_at_diagnosis_years=10, hcm_diagnosis=True,
            hcm_presentation_before_one_year=False,
            prior_sustained_vt_vf=False, syndromic_or_metabolic_hcm=False,
            unexplained_syncope=False, nsvt=False, max_wall_thickness_z=10,
            la_diameter_z=1.8, max_wall_thickness_z_reference='lopez_2017',
            la_diameter_z_reference='neilan_2009', lvot_gradient_mmhg=20,
            lvot_gradient_method='rest_or_valsalva')


class ClinicalScoreTests(unittest.TestCase):
    def test_af_rounds_down_bins_and_reports_incident_af(self):
        result = calculate('hcm_af', AF)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['score'], 27)
        self.assertAlmostEqual(result['result_value'], 28.7971791871914, places=10)
        self.assertEqual(result['outcome'], 'new_onset_atrial_fibrillation')
        self.assertEqual(result['time_horizon_years'], 5)
        self.assertEqual(result['result_unit'], '%')

    def test_af_bin_boundaries(self):
        for field, below, above, increment in [('la_diameter_mm', 41.9, 42, 2),
                ('age_years', 59.9, 60, 3), ('age_at_diagnosis_years', 39.9, 40, -2)]:
            with self.subTest(field=field):
                left = calculate('hcm_af', dict(AF, **{field: below}))
                right = calculate('hcm_af', dict(AF, **{field: above}))
                self.assertEqual(right['score'] - left['score'], increment)

    def test_kids_matches_original_centered_polynomial(self):
        result = calculate('hcm_risk_kids', KIDS)
        self.assertEqual(result['status'], 'ok')
        self.assertAlmostEqual(result['prognostic_index'], 0.112006968, places=12)
        self.assertAlmostEqual(result['result_value'], 5.63828197400212, places=10)
        self.assertEqual(result['outcome'], 'sudden_cardiac_death_or_equivalent_event')

    def test_kids_binary_predictors_change_risk(self):
        result = calculate('hcm_risk_kids', dict(KIDS, unexplained_syncope=True, nsvt=True))
        self.assertAlmostEqual(result['prognostic_index'], 0.727800368, places=12)
        self.assertGreater(result['result_value'], 5.63828197400212)

    def test_missing_is_not_negative_and_invalid_takes_precedence(self):
        for method, values, field in [('hcm_af', AF, 'prior_af'),
                                     ('hcm_risk_kids', KIDS, 'nsvt')]:
            for absent in ('omit', None):
                with self.subTest(method=method, absent=absent):
                    data = dict(values)
                    data.pop(field)
                    if absent is None:
                        data[field] = None
                    result = calculate(method, data)
                    self.assertEqual(result['status'], 'insufficient_data')
                    self.assertIn(field, result['missing_fields'])
                    self.assertNotIn('result_value', result)
            result = calculate(method, dict(values, age_years=float('nan'), **{field: None}))
            self.assertEqual(result['status'], 'invalid_input')
            json.dumps(result, allow_nan=False)

    def test_rejects_boolean_number_nonfinite_string_and_unknown_field(self):
        for bad in (True, '62', float('nan'), float('inf'), -1):
            with self.subTest(bad=bad):
                result = calculate('hcm_af', dict(AF, age_years=bad))
                self.assertEqual(result['status'], 'invalid_input')
                self.assertNotIn('result_value', result)
        for field, bad in [('prior_af', 0), ('nyha_class', 2.0), ('nyha_class', 5)]:
            self.assertEqual(calculate('hcm_af', dict(AF, **{field: bad}))['status'], 'invalid_input')
        self.assertEqual(calculate('hcm_af', dict(AF, la_volume=43))['status'], 'invalid_input')
        self.assertEqual(calculate('hcm_af', [])['status'], 'invalid_input')
        self.assertEqual(calculate('unknown', {})['status'], 'invalid_input')

    def test_prior_af_and_not_hcm_do_not_generate_estimate(self):
        for changes in ({'prior_af': True}, {'hcm_diagnosis': False},
                        {'la_diameter_method': 'cmr_volume'}):
            self.assertEqual(calculate('hcm_af', dict(AF, **changes))['status'], 'not_applicable')
        self.assertEqual(calculate('hcm_af', dict(AF, age_at_diagnosis_years=63))['status'], 'invalid_input')

    def test_kids_age_bounds_and_exclusions(self):
        for age in (1, 16):
            self.assertEqual(calculate('hcm_risk_kids', dict(KIDS, age_years=age,
                age_at_diagnosis_years=age))['status'], 'ok')
        for changes in ({'age_years': .9, 'age_at_diagnosis_years': .9}, {'age_years': 16.1},
                {'age_at_diagnosis_years': .5}, {'prior_sustained_vt_vf': True},
                {'syndromic_or_metabolic_hcm': True}, {'hcm_diagnosis': False},
                {'max_wall_thickness_z_reference': 'adult_mm'},
                {'la_diameter_z_reference': 'other_reference'},
                {'lvot_gradient_method': 'exercise'}):
            with self.subTest(changes=changes):
                self.assertEqual(calculate('hcm_risk_kids', dict(KIDS, **changes))['status'], 'not_applicable')

    def test_unverified_hcmsq_is_explicitly_disabled(self):
        result = calculate('hcmsq', {'items': [0] * 9})
        self.assertEqual(result['status'], 'not_applicable')
        self.assertFalse(result['enabled'])
        self.assertIn('language', result['reason'])
        self.assertNotIn('result_value', result)

    def test_extreme_json_numbers_do_not_raise_or_leak_nonfinite_output(self):
        for method, data, field in [('hcm_af', AF, 'age_years'),
                ('hcm_risk_kids', KIDS, 'max_wall_thickness_z')]:
            result = calculate(method, dict(data, **{field: 10 ** 1000}))
            self.assertEqual(result['status'], 'invalid_input')
            json.dumps(result, allow_nan=False)

    def test_infant_presentation_is_excluded_even_if_diagnosed_later(self):
        self.assertEqual(calculate('hcm_risk_kids', dict(KIDS,
            hcm_presentation_before_one_year=True))['status'], 'not_applicable')

    def test_inputs_are_not_mutated_and_output_json_is_finite(self):
        data = copy.deepcopy(KIDS)
        result = calculate('hcm_risk_kids', data)
        self.assertEqual(data, KIDS)
        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
