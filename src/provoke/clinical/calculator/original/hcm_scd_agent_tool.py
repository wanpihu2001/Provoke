#!/usr/bin/env python3
"""HCM Risk-SCD (2014) / HCM Risk-Kids (2019) deterministic agent tool.

Input: a JSON-compatible dictionary of patient facts (see TOOL_SCHEMA).
Output: a structured dictionary with a 5-year risk OR explicit missing/exclusion errors.
Core logic: age-based model selection, clinical applicability checks, original
published Cox equations, and risk-modifier flags kept separate from the score.

Not a certified medical device. Must be cross-checked against reference tools
and clinically reviewed before use with patients.
"""

import argparse
import json
import math
import sys
from typing import Any, Dict, Mapping

ADULT_REFERENCE = "https://doi.org/10.1093/eurheartj/eht439"
PEDIATRIC_REFERENCE = "https://doi.org/10.1001/jamacardio.2019.2861"
ESC_REFERENCE = "https://doi.org/10.1093/eurheartj/ehad194"

TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "hcm_scd_agent_tool",
        "description": (
            "Calculate published 5-year sudden cardiac death/equivalent-event risk "
            "for primary-prevention hypertrophic cardiomyopathy. Automatically uses "
            "HCM Risk-Kids at age 1 to <16 and HCM Risk-SCD at age >=16. "
            "Never infer a missing variable as false. Pediatric inputs require validated "
            "echo z-scores. Returns JSON with errors if prerequisites are absent. "
            "Not an ICD recommendation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "age_years": {"type": "number", "description": "Age at evaluation in years; ESC adult threshold is 16."},
                "max_wall_thickness_mm": {"type": ["number", "null"], "description": "Adult maximum LV wall thickness (mm); not used in pediatric formula."},
                "la_diameter_mm": {"type": ["number", "null"], "description": "Adult LA anteroposterior diameter (mm), not LA volume."},
                "mwt_z_score": {"type": ["number", "null"], "description": "Pediatric maximum LV wall thickness z-score from a validated pediatric echo reference."},
                "la_diameter_z_score": {"type": ["number", "null"], "description": "Pediatric LA diameter z-score from a validated pediatric echo reference."},
                "lvot_gradient_mmhg": {"type": ["number", "null"], "description": "Max LVOT gradient at rest or Valsalva (mmHg), NOT exercise-only gradient."},
                "family_history_scd": {"type": ["boolean", "null"], "description": "Adult model predictor: confirmed HCM-related SCD family history. Omit/null if unknown."},
                "nsvt": {"type": ["boolean", "null"], "description": "Confirmed NSVT on ambulatory ECG; false only if assessed and absent."},
                "unexplained_syncope": {"type": ["boolean", "null"], "description": "Unexplained syncope before/at assessment; false only if assessed and absent."},
                "prior_cardiac_arrest_or_sustained_vt_vf": {"type": ["boolean", "null"], "description": "Secondary prevention history; must be explicitly false to score."},
                "syndromic_or_metabolic_hcm": {"type": ["boolean", "null"], "description": "Syndromic/metabolic HCM (e.g. RASopathy/Fabry); must be explicitly false."},
                "competitive_athlete": {"type": ["boolean", "null"], "description": "Elite/competitive athlete; neither ESC model should be used if true."},
                "prior_septal_reduction": {"type": ["boolean", "null"], "description": "Previous surgical myectomy or alcohol septal ablation; this tool conservatively withholds prediction if true."},
                "lvef_percent": {"type": ["number", "null"], "description": "Optional decision modifier, ejection fraction in percent. NOT included in model equation."},
                "lv_apical_aneurysm": {"type": ["boolean", "null"], "description": "Optional additional clinical risk marker, not in either equation."},
                "extensive_lge_gte15pct": {"type": ["boolean", "null"], "description": "Optional CMR marker, LGE >=15% of LV mass; not in either equation."},
                "z_score_reference": {"type": ["string", "null"], "description": "Optional reference/nomogram name for pediatric z-score traceability."},
            },
            "required": ["age_years"],
            "additionalProperties": False,
        },
    },
}
ALLOWED_FIELDS = set(TOOL_SCHEMA["function"]["parameters"]["properties"])
BOOLEAN_FIELDS = {
    "family_history_scd", "nsvt", "unexplained_syncope",
    "prior_cardiac_arrest_or_sustained_vt_vf", "syndromic_or_metabolic_hcm",
    "competitive_athlete", "prior_septal_reduction",
    "lv_apical_aneurysm", "extensive_lge_gte15pct",
}
NUMERIC_FIELDS = {
    "age_years", "max_wall_thickness_mm", "la_diameter_mm",
    "mwt_z_score", "la_diameter_z_score", "lvot_gradient_mmhg", "lvef_percent",
}


def _empty_result(model=None, year=None, citation=None):
    return {
        "status": None, "model": model, "model_year": year,
        "model_reference": citation, "guideline_reference": ESC_REFERENCE,
        "prediction_horizon_years": 5, "risk_5yr_probability": None,
        "risk_5yr_percent": None, "risk_category": None, "prognostic_index": None,
        "inputs_used": {}, "missing_fields": [], "validation_errors": [],
        "exclusion_reasons": [], "warnings": [],
        "clinical_note": "Risk prediction alone must not determine ICD implantation.",
    }


def _is_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, TypeError):
        return False


def _risk_from_pi(baseline_survival, prognostic_index):
    # expm1 improves numerical stability near very low predicted risk.
    return -math.expm1(math.log(baseline_survival) * math.exp(prognostic_index))


def _category(risk_percent):
    if risk_percent < 4.0:
        return "low_under_4pct"
    if risk_percent < 6.0:
        return "intermediate_4_to_under_6pct"
    return "high_at_least_6pct"


def calculate_hcm_scd_risk(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Return original model risk only after strict fact and eligibility checks.

    The tool never fills in absent predictors, and never incorporates imaging
    risk modifiers into the published risk score. No patient identifier needed.
    """
    result = _empty_result()
    if not isinstance(payload, Mapping):
        result["status"] = "invalid_input"
        result["validation_errors"].append("Input must be a JSON object / Python mapping.")
        return result

    unexpected = sorted(set(payload) - ALLOWED_FIELDS)
    if unexpected:
        result["validation_errors"].append(f"Unknown field(s): {', '.join(unexpected)}")

    for key in BOOLEAN_FIELDS:
        value = payload.get(key)
        if value is not None and type(value) is not bool:
            result["validation_errors"].append(f"{key} must be true, false, or null; do not use text or 0/1.")
    for key in NUMERIC_FIELDS:
        value = payload.get(key)
        if value is not None and not _is_number(value):
            result["validation_errors"].append(f"{key} must be a finite number (not a string/boolean).")
    reference = payload.get("z_score_reference")
    if reference is not None and (not isinstance(reference, str) or not reference.strip()):
        result["validation_errors"].append("z_score_reference must be a non-empty string if supplied.")
    if result["validation_errors"]:
        result["status"] = "invalid_input"
        return result

    age = payload.get("age_years")
    if age is None:
        result["status"] = "insufficient_data"
        result["missing_fields"].append("age_years")
        return result
    if age < 1 or age > 80:
        result["status"] = "not_applicable"
        result["exclusion_reasons"].append("Age outside the supported model-routing range: 1 through 80 years.")
        return result

    pediatric = age < 16
    result.update({
        "model": "HCM Risk-Kids" if pediatric else "HCM Risk-SCD",
        "model_year": 2019 if pediatric else 2014,
        "model_reference": PEDIATRIC_REFERENCE if pediatric else ADULT_REFERENCE,
    })
    if not pediatric and 16 <= age < 18:
        result["warnings"].append("Ages 16-18 were sparsely represented in the adult derivation cohort.")

    # Explicitly known exclusions take priority over missing predictor values.
    if payload.get("prior_cardiac_arrest_or_sustained_vt_vf") is True:
        result["exclusion_reasons"].append("Secondary-prevention history: risk score is not applicable; urgent specialist assessment is needed.")
    if payload.get("syndromic_or_metabolic_hcm") is True:
        result["exclusion_reasons"].append("Syndromic/metabolic hypertrophy is outside original model validation.")
    if payload.get("competitive_athlete") is True:
        result["exclusion_reasons"].append("ESC HCM risk models are not validated for elite/competitive athletes.")
    if payload.get("prior_septal_reduction") is True:
        result["exclusion_reasons"].append("Previous septal reduction: score withheld conservatively due to uncertain calibration after intervention.")
    if result["exclusion_reasons"]:
        result["status"] = "not_applicable"
        return result

    for field in ("prior_cardiac_arrest_or_sustained_vt_vf", "syndromic_or_metabolic_hcm"):
        if payload.get(field) is None:
            result["missing_fields"].append(field)
    if payload.get("competitive_athlete") is None:
        result["missing_fields"].append("competitive_athlete")
    if payload.get("prior_septal_reduction") is None:
        result["missing_fields"].append("prior_septal_reduction")

    predictors = (
        ["mwt_z_score", "la_diameter_z_score", "lvot_gradient_mmhg", "nsvt", "unexplained_syncope"]
        if pediatric else
        ["max_wall_thickness_mm", "la_diameter_mm", "lvot_gradient_mmhg",
         "family_history_scd", "nsvt", "unexplained_syncope"]
    )
    for field in predictors:
        if payload.get(field) is None:
            result["missing_fields"].append(field)

    # Adult numeric bounds match the publicly specified AHA adult calculator.
    adult_ranges = {
        "max_wall_thickness_mm": (10, 35),
        "la_diameter_mm": (28, 67),
        "lvot_gradient_mmhg": (2, 154),
    }
    for key, (lower, upper) in ({} if pediatric else adult_ranges).items():
        value = payload.get(key)
        if value is not None and not (lower <= value <= upper):
            result["validation_errors"].append(f"{key}: {value} outside adult reference range {lower}-{upper}; no extrapolation.")
    if pediatric:
        # Engineering sanity guards, NOT published pediatric validation bounds.
        # They prevent implausible units/values creating deceptive low risk.
        safety_ranges = {"mwt_z_score": (-10, 40), "la_diameter_z_score": (-10, 20),
                         "lvot_gradient_mmhg": (0, 300)}
        for key, (lower, upper) in safety_ranges.items():
            value = payload.get(key)
            if value is not None and not (lower <= value <= upper):
                result["validation_errors"].append(
                    f"{key}: {value} fails conservative engineering sanity bound "
                    f"{lower} to {upper}; manual review required (not a validated model range).")
        if payload.get("mwt_z_score") is not None and payload["mwt_z_score"] < 2:
            result["warnings"].append("MWT z-score <2: confirm familial-HCM diagnosis and z-score reference before interpretation.")
        if payload.get("mwt_z_score") is not None and payload["mwt_z_score"] > 22.83:
            result["warnings"].append("Extreme LV wall thickness: the published quadratic effect is non-monotonic; do not interpret low estimates without specialist review.")
        if payload.get("z_score_reference") is None:
            result["warnings"].append("Verify pediatric z-score normalization against a validated body-size reference.")
        if payload.get("family_history_scd") is True:
            result["warnings"].append("Family SCD history matters clinically but is not a coefficient in HCM Risk-Kids.")
    else:
        if payload.get("mwt_z_score") is not None or payload.get("la_diameter_z_score") is not None:
            result["warnings"].append("Pediatric z-scores were ignored by the adult model.")

    lvef = payload.get("lvef_percent")
    if lvef is not None and not 0 <= lvef <= 100:
        result["validation_errors"].append("lvef_percent must be between 0 and 100.")
    if result["validation_errors"]:
        result["status"] = "invalid_input"
        return result
    if result["missing_fields"]:
        result["status"] = "insufficient_data"
        return result

    # Coefficients reproduce the published equations; pediatric terms are CENTERED.
    if pediatric:
        w = payload["mwt_z_score"]
        la = payload["la_diameter_z_score"]
        gradient = payload["lvot_gradient_mmhg"]
        pi = (0.2171364 * (w - 11.09) - 0.0047562 * (w * w - 174.12)
              + 0.130365 * (la - 1.92) + 0.429624 * int(payload["unexplained_syncope"])
              + 0.1861694 * int(payload["nsvt"]) - 0.0065555 * (gradient - 21.8))
        survival = 0.949437808
    else:
        w = payload["max_wall_thickness_mm"]
        la = payload["la_diameter_mm"]
        gradient = payload["lvot_gradient_mmhg"]
        if w >= 35:
            result["warnings"].append("Maximum LV wall thickness >=35 mm: use the published nonlinear score very cautiously.")
        pi = (0.15939858 * w - 0.00294271 * w * w + 0.0259082 * la
              + 0.00446131 * gradient + 0.4583082 * int(payload["family_history_scd"])
              + 0.82639195 * int(payload["nsvt"]) + 0.71650361 * int(payload["unexplained_syncope"])
              - 0.01799934 * age)
        survival = 0.998
    try:
        probability = _risk_from_pi(survival, pi)
    except (OverflowError, ValueError):
        result["status"] = "invalid_input"
        result["validation_errors"].append("Numerically unstable result; check input values and units.")
        return result
    if not math.isfinite(pi) or not math.isfinite(probability) or not 0 <= probability <= 1:
        result["status"] = "invalid_input"
        result["validation_errors"].append("Invalid probability; check input values and units.")
        return result

    if lvef is not None and lvef < 50:
        result["warnings"].append("LVEF <50% is an important clinical risk modifier not included in this score.")
    if payload.get("lv_apical_aneurysm") is True:
        result["warnings"].append("LV apical aneurysm requires separate clinical assessment; it does not change the published score.")
    if payload.get("extensive_lge_gte15pct") is True:
        result["warnings"].append("Extensive CMR LGE (>=15%) requires separate assessment; it does not change the score.")

    result.update({
        "status": "ok", "prognostic_index": pi,
        "risk_5yr_probability": probability,
        "risk_5yr_percent": 100.0 * probability,
        "risk_category": _category(100.0 * probability),
        "inputs_used": {key: payload[key] for key in ["age_years"] + predictors},
        "clinical_note": (
            "Published 5-year risk estimate of SCD or the study's equivalent events. "
            "Risk category is descriptive, not a stand-alone indication for ICD. "
            "Review ESC/AHA guidance, model applicability, imaging modifiers, and patient preferences."
        ),
    })
    if pediatric and reference is not None:
        result["inputs_used"]["z_score_reference"] = reference
    return result


def hcm_scd_agent_tool(**kwargs):
    """Flat kwargs wrapper matching TOOL_SCHEMA for LLM function calling."""
    return calculate_hcm_scd_risk(kwargs)


def main():
    parser = argparse.ArgumentParser(description="HCM primary-prevention 5-year SCD risk tool")
    parser.add_argument("--json", metavar="PATH", help="Input JSON file (use '-' for stdin)")
    parser.add_argument("--schema", action="store_true", help="Print tool JSON schema")
    args = parser.parse_args()
    if args.schema:
        print(json.dumps(TOOL_SCHEMA, ensure_ascii=False, indent=2))
        return 0
    if not args.json:
        parser.error("Provide --json PATH, --json -, or --schema")
    try:
        if args.json == "-":
            payload = json.load(sys.stdin)
        else:
            with open(args.json, "r", encoding="utf-8") as stream:
                payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "invalid_json", "error": str(exc)}, ensure_ascii=False))
        return 2
    output = calculate_hcm_scd_risk(payload)
    print(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if output["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
