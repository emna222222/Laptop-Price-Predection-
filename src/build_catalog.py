"""Construit configs/catalogue.json à partir de la partition d'entraînement."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CPU_COLS = ["Score CPU", "Cœurs", "Threads", "TDP (W)", "Cache (MB)"]
GPU_COLS = ["Score GPU", "VRAM (GB)"]


def specs(data, key, columns):
    if (data.groupby(key)[columns].nunique() > 1).any().any():
        raise ValueError(f"Caractéristiques variables pour un même {key}")
    return data.groupby(key)[columns].first().to_dict(orient="index")


def build():
    data = pd.read_csv(ROOT / "data_prep_modele_cv_pipeline" / "X_train_raw.csv", encoding="utf-8")
    return {
        "cpu": specs(data, "CPU", CPU_COLS),
        "gpu": specs(data, "GPU", GPU_COLS),
        "couples": sorted(map(list, data[["CPU", "GPU"]].drop_duplicates().values.tolist())),
    }


if __name__ == "__main__":
    path = ROOT / "configs" / "catalogue.json"
    path.write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Catalogue écrit dans {path}")
