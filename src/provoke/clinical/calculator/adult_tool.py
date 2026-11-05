"""Adult registration boundary. The frozen original owns every risk coefficient."""
import copy
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_frozen_hcm_original", Path(__file__).resolve().parent / "original/hcm_scd_agent_tool.py")
_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_original)

TOOL_VERSION = "adult-acceptance-0.1.0-20261010"
AHA_REFERENCE = "https://professional.heart.org/en/guidelines-and-statements/hcm-risk-calculator"
PEDIATRIC_FIELDS = {"mwt_z_score", "la_diameter_z_score", "z_score_reference"}
TOOL_SCHEMA = copy.deepcopy(_original.TOOL_SCHEMA)
TOOL_SCHEMA["function"]["name"] = "calculate_adult"
TOOL_SCHEMA["function"]["description"] = (
    "Adult HCM Risk-SCD 5-year estimate, age >=16. Use only when this calculation is "
    "needed, with verified scalar facts and resolved provenance, units and conflicts. "
    "Unknown is null, never false. Engineering limits return engineering_stop. "
    "No pediatric routing and no automatic ICD recommendation.")
_properties = TOOL_SCHEMA["function"]["parameters"]["properties"]
TOOL_SCHEMA["function"]["parameters"]["required"] = []
_properties["age_years"]["type"] = ["number", "null"]
for _field in PEDIATRIC_FIELDS:
    del _properties[_field]
_properties["family_history_scd"]["description"] = (
    "HCM Risk-SCD reference-tool definition: sudden cardiac death in a first-degree "
    "relative <40 years (with or without known HCM), or sudden cardiac death in a "
    "first-degree relative at any age with confirmed HCM. "
    "Caller must verify; unknown is null.")
_properties["nsvt"]["description"] = (
    "At least 3 consecutive ventricular beats at >=120 bpm lasting <30 seconds "
    "on Holter monitoring (minimum 24 hours) at/prior to evaluation; caller confirms evidence.")
_properties["unexplained_syncope"]["description"] = (
    "History of unexplained syncope at/before evaluation, after excluding a "
    "neurocardiogenic or other established explanation; caller confirms definition.")

_RANGES = {"age_years": (16, 80), "max_wall_thickness_mm": (10, 35),
           "la_diameter_mm": (28, 67), "lvot_gradient_mmhg": (2, 154)}
_EXCLUSIONS = {
    "prior_cardiac_arrest_or_sustained_vt_vf": "Prior arrest or sustained ventricular arrhythmia is outside primary-prevention scoring.",
    "syndromic_or_metabolic_hcm": "Metabolic/infiltrative or syndromic HCM is outside model use; verify diagnosis at the caller.",
    "competitive_athlete": "Elite/competitive athletes are outside ESC model use.",
}


def calculate_adult(payload: dict) -> dict:
    """Validate adult scalar input; provenance and clinical confirmation are caller duties."""
    result = _original._empty_result("HCM Risk-SCD", 2014, _original.ADULT_REFERENCE)
    result.update(tool_version=TOOL_VERSION, stop_reasons=[])
    if not isinstance(payload, dict) or any(type(k) is not str for k in payload):
        result.update(status="invalid_input", validation_errors=["Input must be a JSON object with string keys."])
        return result
    unexpected = sorted(set(payload) - set(_properties))
    if unexpected:
        result["validation_errors"].append("Unknown/non-adult field(s): " + ", ".join(unexpected))
    for field in sorted(_original.BOOLEAN_FIELDS):
        value = payload.get(field)
        if value is not None and type(value) is not bool:
            result["validation_errors"].append(f"{field} must be true, false or null.")
    for field in sorted(_original.NUMERIC_FIELDS - PEDIATRIC_FIELDS):
        value = payload.get(field)
        if value is not None and not _original._is_number(value):
            result["validation_errors"].append(f"{field} must be a finite number, not text/boolean.")
    if result["validation_errors"]:
        result["status"] = "invalid_input"
        return result
    age = payload.get("age_years")
    lvef = payload.get("lvef_percent")
    if lvef is not None and not 0 <= lvef <= 100:
        result["validation_errors"].append("lvef_percent must be between 0 and 100.")
    if age is not None and age < 0:
        result["validation_errors"].append("age_years must not be negative.")
    if result["validation_errors"]:
        result["status"] = "invalid_input"
        return result

    if age is not None and age < 16:
        result["stop_reasons"].append(dict(code="adult_age_under_16", field="age_years", kind="model_scope",
            message="The adult model is not applicable below 16; pediatric tools are not registered.", source=_original.ESC_REFERENCE))
    for field, message in _EXCLUSIONS.items():
        if payload.get(field) is True:
            result["stop_reasons"].append(dict(code=field, field=field, kind="model_scope",
                message=message, source=AHA_REFERENCE))
    for field, (lower, upper) in _RANGES.items():
        value = payload.get(field)
        if value is not None and (value > upper or (field != "age_years" and value < lower)):
            result["stop_reasons"].append(dict(code="reference_input_range", field=field, kind="engineering_policy",
                message=f"Implementation withholds values outside AHA calculator input range {lower}-{upper}; this is not a universal clinical exclusion.", source=AHA_REFERENCE))
    if payload.get("prior_septal_reduction") is True:
        result["stop_reasons"].append(dict(code="post_septal_reduction_policy", field="prior_septal_reduction",
            kind="engineering_policy", source=_original.ESC_REFERENCE,
            message="This implementation conservatively withholds all post-reduction estimates. ESC 2023 notes myectomy validation is lacking, but reports an adult ASA validation study; not a blanket guideline exclusion."))
    if result["stop_reasons"]:
        clinical = [r for r in result["stop_reasons"] if r["kind"] == "model_scope"]
        result["status"] = "not_applicable" if clinical else "engineering_stop"
        result["exclusion_reasons"] = [r["message"] for r in clinical]
        return result

    result = _original.calculate_hcm_scd_risk(payload)
    result.update(tool_version=TOOL_VERSION, stop_reasons=[])
    # The adult endpoint reports its registered model even when age is unknown.
    result.update(model="HCM Risk-SCD", model_year=2014, model_reference=_original.ADULT_REFERENCE)
    return result
