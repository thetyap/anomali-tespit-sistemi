"""Kayıtlı model ile eğitim yapmadan tahmin.

Kullanım:
  python predict.py '{"Temperature":50,"Vibration":0.8,"Pressure":3.5,"Motor_RPM":1400,"Current":10,"Working_Hours":12}'
"""
import json
import math
import sys
from pathlib import Path

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]


class InputError(ValueError):
    """Geçersiz sensör girişi."""


def validate(record):
    """Girişi denetler, model sırasıyla sayı listesi döndürür. Diğer alanlar yok sayılır."""
    if not isinstance(record, dict):
        raise InputError("Giriş bir JSON nesnesi olmalıdır.")
    values = []
    for name in FEATURES:
        v = record.get(name)
        if v is None:
            raise InputError(f"Eksik sensör bilgisi: {name}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise InputError(f"{name} sayısal olmalıdır, gelen değer: {v!r}")
        if not math.isfinite(v):
            raise InputError(f"{name} sonlu bir sayı olmalıdır.")
        if v < 0:
            raise InputError(f"{name} negatif olamaz: {v}")
        values.append(float(v))
    if all(v == 0 for v in values):
        raise InputError("Tüm sensörler sıfır: makine kapalı veya sensör bağlantısı kopuk olabilir.")
    if not 0 < values[-1] <= 24:
        raise InputError("Working_Hours 0'dan büyük ve en fazla 24 olmalıdır.")
    return values


class Detector:
    def __init__(self):
        from tensorflow import keras
        self.model = keras.models.load_model(BASE / "anomaly_model.keras")
        self.scaler = joblib.load(BASE / "scaler.joblib")
        self.config = json.loads((BASE / "config.json").read_text(encoding="utf-8"))

    def errors(self, rows):
        x = self.scaler.transform(np.asarray(rows, dtype=float))
        pred = self.model.predict(x.astype("float32"), verbose=0)
        return np.mean((x - pred) ** 2, axis=1)

    def predict(self, record):
        error = float(self.errors([validate(record)])[0])
        threshold = self.config["threshold"]
        return {"reconstruction_error": error, "threshold": threshold,
                "is_anomaly": bool(error > threshold)}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    try:
        record = json.loads(sys.argv[1])
        validate(record)
        print(json.dumps(Detector().predict(record), indent=2))
    except json.JSONDecodeError:
        print("HATA: Geçersiz JSON.")
        return 1
    except InputError as exc:
        print(f"HATA: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
