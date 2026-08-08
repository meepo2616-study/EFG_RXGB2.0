from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


@dataclass(frozen=True)
class PredictionBundle:
    target: str
    empirical: float
    direct: float
    residual: float
    final: float
    unit: str


class SerraPredictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
        self.features = self.metadata["features"]
        self.models = {}
        for target, parts in self.metadata["models"].items():
            self.models[target] = {
                name: joblib.load(model_dir / info["file"])
                for name, info in parts.items()
            }

    def validate_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [name for name in self.features if name not in frame.columns]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")
        clean = frame[self.features].copy()
        for feature in self.features:
            clean[feature] = pd.to_numeric(clean[feature], errors="coerce")
        if clean.isna().any().any():
            bad = clean.columns[clean.isna().any()].tolist()
            raise ValueError(f"Non-numeric or missing values in: {', '.join(bad)}")
        if (clean <= 0).any().any():
            bad = clean.columns[(clean <= 0).any()].tolist()
            raise ValueError(f"Inputs must be positive for: {', '.join(bad)}")
        return clean.astype(float)

    @staticmethod
    def _empirical(frame: pd.DataFrame, target: str) -> np.ndarray:
        if target == "Qp":
            return (0.16 * frame["Vw"] ** 0.83 * frame["S"] ** -0.19).to_numpy(float)
        if target == "Bave":
            return (
                0.98
                * frame["hd"] ** -2.48
                * frame["hw"] ** 2.14
                * frame["hb"] ** 1.78
            ).to_numpy(float)
        raise ValueError(f"Unknown target: {target}")

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        clean = self.validate_frame(frame)
        X = clean[self.features].to_numpy(float)
        output = frame.copy().reset_index(drop=True)
        for target in ("Qp", "Bave"):
            empirical = self._empirical(clean, target)
            direct = np.maximum(0.0, self.models[target]["direct"].predict(X))
            residual = self.models[target]["residual"].predict(X)
            final = np.maximum(0.0, empirical + residual)
            output[f"{target}_empirical"] = empirical
            output[f"{target}_direct_xgb"] = direct
            output[f"{target}_residual_correction"] = residual
            output[f"{target}_efg_rxgb"] = final
        domain = self.assess_domain(clean)
        output["applicability_status"] = domain["overall_status"].to_numpy()
        output["outside_range_count"] = domain["outside_count"].to_numpy()
        output["model_version"] = self.metadata["model_version"]
        return output

    def predict_one(self, values: dict[str, float]) -> dict[str, PredictionBundle]:
        result = self.predict_frame(pd.DataFrame([values])).iloc[0]
        bundles = {}
        for target in ("Qp", "Bave"):
            bundles[target] = PredictionBundle(
                target=target,
                empirical=float(result[f"{target}_empirical"]),
                direct=float(result[f"{target}_direct_xgb"]),
                residual=float(result[f"{target}_residual_correction"]),
                final=float(result[f"{target}_efg_rxgb"]),
                unit=self.metadata["targets"][target],
            )
        return bundles

    def assess_domain(self, frame: pd.DataFrame) -> pd.DataFrame:
        clean = self.validate_frame(frame)
        rows = []
        for _, row in clean.iterrows():
            detail = {}
            outside_count = 0
            boundary_count = 0
            for feature in self.features:
                value = float(row[feature])
                bounds = self.metadata["feature_ranges"][feature]
                quantiles = self.metadata["feature_quantiles"][feature]
                if value < bounds["min"] or value > bounds["max"]:
                    status = "Outside range"
                    outside_count += 1
                elif value < quantiles["q05"] or value > quantiles["q95"]:
                    status = "Near boundary"
                    boundary_count += 1
                else:
                    status = "Within range"
                detail[feature] = status
            overall = "Outside range" if outside_count else ("Near boundary" if boundary_count else "Within range")
            rows.append({"overall_status": overall, "outside_count": outside_count, **detail})
        return pd.DataFrame(rows)
