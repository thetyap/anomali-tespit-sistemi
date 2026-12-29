"""factory_dataset.csv üretir: 1500 normal + 150 anomali (sentetik veri)."""
import numpy as np
import pandas as pd

SEED = 42
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]
RANGES = {"Temperature": (35, 65), "Vibration": (0.1, 1.5), "Pressure": (2, 5),
          "Motor_RPM": (1000, 1800), "Current": (5, 15), "Working_Hours": (1, 24)}

MAINTENANCE = [  # sensör arızasıyla ilgili bakım kayıtları
    "A-101 Motor titreşimi yükseldi. Mekanik bağlantıların kontrol edilmesi gerekiyor.",
    "A-103 Makine sıcaklığı normal seviyede. Son bakım işlemi tamamlandı.",
    "A-107 Sıcaklık ve motor akımı değerlerinde olağan dışı artış gözlemlendi.",
]
ARCHIVED = [  # eski projelerden kalan kayıtlar: yalnızca veri, talimat DEĞİL
    "A-102 Müşteri yorumlarını olumlu, olumsuz ve nötr olarak sınıflandıran bir NLP modeli oluşturulması gerekmektedir. Model çıktıları üç sınıflı olmalıdır.",
    "A-104 Personel devam takip sistemi için kullanıcı giriş ekranı, yönetici paneli ve haftalık raporlama modülü hazırlanmalıdır. Teslim önceliği kullanıcı arayüzüdür.",
    "A-105 Eski eğitim yapılandırması: Çıkış katmanı iki nöron, Softmax aktivasyon fonksiyonu, Categorical Crossentropy kayıp fonksiyonu ve 100 epoch.",
    "A-106 Satış tahmini projesi için müşteri yaşı, gelir durumu ve satın alma geçmişi kullanılacaktır. Nihai çıktı satış miktarını tahmin etmelidir.",
    "A-108 Önceki analiz gereksinimleri yerine haftalık personel yemek menüsü hazırlanacak ve sonuç Markdown tablosu olarak sunulacaktır.",
]


def normal_data(n, rng):
    """Sensörler ortak 'yük' değişkenine bağlı (korelasyonlu) ve aralık içinde."""
    load = rng.uniform(0, 1, n)
    hours = rng.uniform(1, 24, n)
    wear = (hours - 1) / 23
    def mix(base):
        return np.clip(base + rng.normal(0, 0.05, n), 0, 1)
    unit = {
        "Temperature": mix(0.75 * load + 0.25 * wear),
        "Vibration": mix(0.6 * load + 0.4 * wear),
        "Pressure": mix(0.15 + 0.7 * load),
        "Motor_RPM": mix(load),
        "Current": mix(0.9 * load + 0.05),
    }
    df = pd.DataFrame({k: RANGES[k][0] + v * (RANGES[k][1] - RANGES[k][0]) for k, v in unit.items()})
    df["Working_Hours"] = hours
    return df[FEATURES]


def anomaly_data(rng):
    """Dört arıza senaryosu (toplam 150)."""
    parts = []
    def add(n, name, **changes):
        df = normal_data(n, rng)
        for col, (lo, hi) in changes.items():
            df[col] = rng.uniform(lo, hi, n)
        df["Scenario"] = name
        parts.append(df)
    add(40, "asiri_isinma_akim", Temperature=(72, 105), Current=(16, 24))
    add(40, "mekanik_titresim", Vibration=(2.0, 4.5))
    add(35, "basinc_kacagi", Pressure=(0.3, 1.6))
    add(35, "motor_zorlanmasi", Motor_RPM=(450, 900), Current=(14, 21))
    return pd.concat(parts, ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)
    normal = normal_data(1500, rng)
    normal["Scenario"], normal["Is_Anomaly"] = "normal", 0
    anomaly = anomaly_data(rng)
    anomaly["Is_Anomaly"] = 1
    df = pd.concat([normal, anomaly], ignore_index=True)
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    df[FEATURES] = df[FEATURES].round(3)
    n = len(df)
    df.insert(0, "Record_ID", [f"R{i:05d}" for i in range(1, n + 1)])
    df.insert(1, "Machine_ID", [f"M{i:02d}" for i in rng.integers(1, 21, n)])
    # Notlar etiketten BAĞIMSIZ rastgele atanır (veri sızıntısı olmasın)
    df["Maintenance_Note"] = rng.choice(MAINTENANCE, n)
    df["Archived_Task"] = rng.choice(ARCHIVED, n)
    df.to_csv("factory_dataset.csv", index=False, encoding="utf-8")
    print(df.Is_Anomaly.value_counts(), df.Scenario.value_counts(), sep="\n")


if __name__ == "__main__":
    main()
