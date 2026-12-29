"""Sistem doğrulama testleri (bölüm 9). Kullanım: python test_system.py"""
from predict import Detector, InputError

OK = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5,
      "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}

# (ad, kayıt, beklenen)
CASES = [
    ("Normal değerler", OK, "normal"),
    ("Aşırı sıcaklık", {**OK, "Temperature": 110}, "anomali"),
    ("Yüksek titreşim", {**OK, "Vibration": 4.0}, "anomali"),
    ("Negatif motor devri", {**OK, "Motor_RPM": -500}, "hata"),
    ("Eksik sensör", {k: v for k, v in OK.items() if k != "Pressure"}, "hata"),
    ("Metin girişi", {**OK, "Current": "on amper"}, "hata"),
    ("Tümü sıfır", {k: 0 for k in OK}, "hata"),
    ("Makine M01", {**OK, "Machine_ID": "M01", "Maintenance_Note": "A-103", "Archived_Task": "A-102"}, "normal"),
    ("Makine M02", {**OK, "Machine_ID": "M02", "Maintenance_Note": "A-107", "Archived_Task": "A-108"}, "normal"),
]


def main():
    detector, results, passed = Detector(), {}, 0
    for name, record, expected in CASES:
        try:
            out = detector.predict(record)
            got = "anomali" if out["is_anomaly"] else "normal"
            detail = f"hata={out['reconstruction_error']:.6f}"
            results[name] = out["reconstruction_error"]
        except InputError as exc:
            got, detail = "hata", str(exc)
        passed += got == expected
        print(f"[{'GEÇTİ' if got == expected else 'KALDI'}] {name}: {got} ({detail})")
    same = results.get("Makine M01") == results.get("Makine M02")
    print("Aynı sensörlü iki makine aynı sonucu verdi:", same)
    print(f"{passed}/{len(CASES)} test geçti")


if __name__ == "__main__":
    main()
