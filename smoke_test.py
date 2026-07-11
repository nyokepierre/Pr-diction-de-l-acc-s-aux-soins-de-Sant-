
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np


BASE = Path(__file__).resolve().parent

with open(BASE / "app_config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

with open(BASE / "exemple_entree.json", "r", encoding="utf-8") as f:
    example = json.load(f)

model = joblib.load(BASE / "modeles" / "random_forest_optimise_pipeline.joblib")
row = np.asarray([[example[f] for f in config["feature_order"]]], dtype=object)

p_access = float(model.predict_proba(row)[0, 1])
p_non_access = 1.0 - p_access
prediction = int(p_access >= float(config["threshold"]))

print("Test du Pipeline Random Forest")
print(f"Probabilité d'accès      : {p_access:.4f}")
print(f"Probabilité de non-accès : {p_non_access:.4f}")
print("Classe prédite           :", "Accès" if prediction == 1 else "Non-accès")
