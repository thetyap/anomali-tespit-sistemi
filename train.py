"""Ön işleme, 3 modelin eğitimi, değerlendirme, kaydetme ve yeniden yükleme kontrolü."""
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

from predict import FEATURES, Detector

SEED, EPOCHS, BATCH, DELTA = 42, 20, 32, 1.0


def build():
    return keras.Sequential([
        keras.Input(shape=(len(FEATURES),)),
        layers.Dense(64, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(3, activation="relu", name="bottleneck"),
        layers.Dense(16, activation="relu"),
        layers.Dense(32, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(len(FEATURES), activation="linear", name="output"),
    ])


def common_error(model, x):
    """Üç model için ortak ölçüt: kayıt başına MSE."""
    return np.mean((x - model.predict(x, verbose=0)) ** 2, axis=1)


def main():
    keras.utils.set_random_seed(SEED)
    df = pd.read_csv("factory_dataset.csv")

    # --- Ön işleme ---
    normal, anomaly = df[df.Is_Anomaly == 0], df[df.Is_Anomaly == 1]
    train, rest = train_test_split(normal, train_size=0.70, random_state=SEED)
    val, test_normal = train_test_split(rest, train_size=1 / 3, random_state=SEED)
    test = pd.concat([test_normal, anomaly])
    scaler = StandardScaler().fit(train[FEATURES].values)
    x_train, x_val, x_test = (scaler.transform(d[FEATURES].values).astype("float32")
                              for d in (train, val, test))
    y_test = test.Is_Anomaly.values
    print(f"Eğitim girdi: {x_train.shape}  hedef: {x_train.shape}")
    print(f"Doğrulama: {x_val.shape}  Test: {x_test.shape} (anomali: {y_test.sum()})")

    base = build()
    base.summary()
    print("Toplam parametre:", base.count_params())
    assert base.count_params() == 6217
    weights = base.get_weights()

    # Süre ölçümü adil olsun diye TensorFlow ısındırılır (sonuç kullanılmaz)
    warm = build()
    warm.compile(optimizer="adam", loss="mse")
    warm.fit(x_train, x_train, epochs=1, batch_size=BATCH, verbose=0)

    losses = {"Model A (MSE)": "mse", "Model B (MAE)": "mae",
              "Model C (Huber)": keras.losses.Huber(delta=DELTA)}
    rows, models, histories, errors = [], {}, {}, {}
    for name, loss in losses.items():
        keras.utils.set_random_seed(SEED)  # aynı karıştırma sırası
        model = build()
        model.set_weights(weights)         # aynı başlangıç ağırlıkları
        model.compile(optimizer=keras.optimizers.Adam(0.001), loss=loss)
        start = time.perf_counter()
        hist = model.fit(x_train, x_train, validation_data=(x_val, x_val),
                         epochs=EPOCHS, batch_size=BATCH, verbose=0).history
        duration = time.perf_counter() - start

        val_err = common_error(model, x_val)
        threshold = float(np.percentile(val_err, 95))
        pred_test = model.predict(x_test, verbose=0)
        test_err = np.mean((x_test - pred_test) ** 2, axis=1)
        y_pred = (test_err > threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        rows.append({
            "Model": name, "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred), "Recall": recall_score(y_test, y_pred),
            "F1": f1_score(y_test, y_pred), "Test_MSE": float(test_err.mean()),
            "Test_MAE": float(np.abs(x_test - pred_test).mean()),
            "Val_Common_Error": float(val_err.mean()), "Train_Loss": hist["loss"][-1],
            "Val_Loss": hist["val_loss"][-1], "Train_Time_s": duration,
            "Threshold": threshold, "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        models[name], histories[name], errors[name] = model, hist, (val_err, test_err)

    results = pd.DataFrame(rows)
    results.to_csv("results.csv", index=False)
    print(results.T.to_string())

    # --- Grafikler ---
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, h) in zip(axes, histories.items()):
        ax.plot(h["loss"], label="eğitim")
        ax.plot(h["val_loss"], label="doğrulama")
        ax.set(title=name, xlabel="Epoch", ylabel="Kayıp")
        ax.legend()
    fig.tight_layout(); fig.savefig("loss_curves.png", dpi=130)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, row in zip(axes, rows):
        cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomali"]).plot(ax=ax, colorbar=False)
        ax.set_title(row["Model"])
    fig.tight_layout(); fig.savefig("confusion_matrices.png", dpi=130)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, row in zip(axes, rows):
        err = errors[row["Model"]][1]
        bins = np.logspace(np.log10(err.min()), np.log10(err.max()), 40)
        ax.hist(err[y_test == 0], bins=bins, alpha=0.6, label="normal")
        ax.hist(err[y_test == 1], bins=bins, alpha=0.6, label="anomali")
        ax.axvline(row["Threshold"], color="k", ls="--", label="eşik")
        ax.set(xscale="log", title=row["Model"], xlabel="Yeniden oluşturma hatası")
        ax.legend()
    fig.tight_layout(); fig.savefig("error_distributions.png", dpi=130)

    # --- En iyi model: yalnızca DOĞRULAMA hatasına göre ---
    best_row = results.loc[results.Val_Common_Error.idxmin()]
    best = best_row.Model
    model = models[best]
    model.save("anomaly_model.keras")
    joblib.dump(scaler, "scaler.joblib")
    with open("config.json", "w", encoding="utf-8") as f:
        json.dump({"best_model": best, "threshold": float(best_row.Threshold),
                   "features": FEATURES, "error_metric": "per-sample MSE",
                   "percentile": 95, "huber_delta": DELTA}, f, ensure_ascii=False, indent=2)
    print("En iyi model:", best)

    # --- Yeniden yükleme doğrulaması ---
    detector = Detector()
    before = model.predict(x_test, verbose=0)
    after = detector.model.predict(x_test, verbose=0)
    assert np.allclose(before, after, atol=1e-6)
    same = np.array_equal(errors[best][1] > best_row.Threshold,
                          detector.errors(test[FEATURES].values) > detector.config["threshold"])
    assert same
    print("Yeniden yükleme doğrulandı. En büyük fark:", float(np.abs(before - after).max()))

    # Senaryo bazında yakalama oranı
    flag = errors[best][1] > best_row.Threshold
    print(test.assign(flag=flag).groupby("Scenario").flag.mean())

    # Eşik duyarlılığı (yalnızca analiz; model/eşik seçiminde kullanılmaz)
    for p in (90, 95, 99):
        y = errors[best][1] > np.percentile(errors[best][0], p)
        print(p, "P=%.3f R=%.3f FP=%d FN=%d" % (
            precision_score(y_test, y), recall_score(y_test, y),
            ((y == 1) & (y_test == 0)).sum(), ((y == 0) & (y_test == 1)).sum()))


if __name__ == "__main__":
    main()
