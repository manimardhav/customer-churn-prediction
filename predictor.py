import json
import math
from pathlib import Path
import joblib
import pandas as pd

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
SCHEMA = json.loads((ARTIFACTS / "input_schema.json").read_text())
REPORT = json.loads((ARTIFACTS / "v2_metrics.json").read_text())
ARTIFACT = joblib.load(ARTIFACTS / "churn_v2.joblib")
assert set(ARTIFACT["features"]) == set(SCHEMA)
assert ARTIFACT["threshold"] == REPORT["threshold"]

def predict(customer):
    if set(customer) != set(SCHEMA):
        raise ValueError(f"Missing: {sorted(set(SCHEMA)-set(customer))}; extra: {sorted(set(customer)-set(SCHEMA))}")
    clean = {}
    for key, spec in SCHEMA.items():
        value = customer[key]
        if spec["type"] == "category":
            if not isinstance(value, str) or value not in spec["options"]:
                raise ValueError(f"Invalid category: {key}")
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid number: {key}")
            if not spec["min"] <= value <= spec["max"]:
                raise ValueError(f"Outside training range: {key}")
            if spec["integer"] and value != int(value):
                raise ValueError(f"Expected integer: {key}")
            value = int(value) if spec["integer"] else float(value)
        clean[key] = value
    frame = pd.DataFrame([clean], columns=ARTIFACT["features"])
    score = float(ARTIFACT["model"].predict_proba(frame)[0, 1])
    threshold = float(ARTIFACT["threshold"])
    return {"score": score, "threshold": threshold, "prediction": int(score >= threshold), "model": ARTIFACT["model_name"]}
