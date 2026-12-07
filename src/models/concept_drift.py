"""Падение качества модели при дрейфе данных (этап 6.2)"""

from pathlib import Path
import sys

import numpy as np
import onnxruntime as rt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.models.evidently_report import SHIFT_FEATURES

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]


# Загрузка test-выборки (23 признака + target)
def load_test_data():
    try:
        df = pd.read_csv(f"{path}data/processed/test.csv")
    except FileNotFoundError:
        print("Файл data/processed/test.csv не найден, обучите сеть: make train-nn")
        return sys.exit(1)
    return df


# Симуляция дрифта: тот же сдвиг числовых признаков, что в отчёте Evidently (6.1)
def shift_features(df):
    shifted = df.copy()
    for col in SHIFT_FEATURES:
        shifted[col] = shifted[col] * 1.5 + shifted[col].std() * 0.5
    return shifted


# Вероятности квантованной ONNX-модели (INT8)
def predict_onnx(X):
    sess = rt.InferenceSession(
        f"{path}models/model_quantized.onnx", providers=["CPUExecutionProvider"]
    )
    proba = sess.run(None, {"features": X.astype(np.float32)})[0].ravel()
    return proba


# Метрики качества по вероятностям и решениям (порог 0.5)
def eval_metrics(y, proba):
    decisions = (proba > 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "f1": f1_score(y, decisions),
        "accuracy": accuracy_score(y, decisions),
        "precision": precision_score(y, decisions),
        "recall": recall_score(y, decisions),
    }


def main():
    df = load_test_data()
    y = df["target"].values
    X = df.drop("target", axis=1)

    # Метрики на исходных данных
    base = eval_metrics(y, predict_onnx(X.values))

    # Метрики на данных со сдвигом (модель та же, метки те же)
    X_shift = shift_features(X)
    drift = eval_metrics(y, predict_onnx(X_shift.values))

    # Таблица до/после
    print("=" * 56)
    print("Падение качества при дрейфе данных (этап 6.2)")
    print("=" * 56)
    print(f"{'Метрика':<12}{'До сдвига':>14}{'После сдвига':>16}{'Дельта':>12}")
    print("-" * 56)
    for name in ["roc_auc", "f1", "accuracy", "precision", "recall"]:
        delta = drift[name] - base[name]
        print(f"{name:<12}{base[name]:>14.4f}{drift[name]:>16.4f}{delta:>+12.4f}")
    print("=" * 56)

    # Вывод
    if drift["roc_auc"] < base["roc_auc"]:
        print(f"Качество падает: ROC-AUC {base['roc_auc']:.4f} -> {drift['roc_auc']:.4f}")
    else:
        print("Качество не упало (ожидался спад при дрейфе)")


if __name__ == "__main__":
    main()
