from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor import SerraPredictor


predictor = SerraPredictor(ROOT / "models")
defaults = {
    feature: predictor.metadata["feature_quantiles"][feature]["median"]
    for feature in predictor.features
}
single = predictor.predict_one(defaults)
assert single["Qp"].final >= 0
assert single["Bave"].final >= 0

frame = pd.DataFrame([defaults, defaults])
batch = predictor.predict_frame(frame)
assert len(batch) == 2
assert set(["Qp_efg_rxgb", "Bave_efg_rxgb", "applicability_status"]).issubset(batch.columns)

bad = frame.drop(columns=["Vw"])
try:
    predictor.predict_frame(bad)
except ValueError as exc:
    assert "Vw" in str(exc)
else:
    raise AssertionError("Missing-column validation did not run")

print("predictor smoke tests passed")
