"""Валидация конвертации PyTorch -> ONNX (этап 1.3)"""

from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

from src.models.onnx_conversion import build_model

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

# Допуск расхождения выходов PyTorch и ONNX
RTOL = 1e-4
ATOL = 1e-5


# Загрузка сырого test (23 признака + target), сохранён в nn.py при обучении
def load_test_data():
    try:
        df = pd.read_csv(f"{path}data/processed/test.csv")
    except FileNotFoundError:
        print("Файл data/processed/test.csv не найден, обучите сеть: make train-nn")
        return sys.exit(1)
    y = df["target"].values
    X = df.drop("target", axis=1).values.astype(np.float32)
    return X, y


# Вероятности PyTorch-модели (ExportWrapper принимает сырые признаки)
def predict_torch(model, X):
    with torch.no_grad():
        proba = model(torch.from_numpy(X)).numpy().ravel()
    return proba


# Вероятности ONNX-модели через onnxruntime
def predict_onnx(X):
    sess = ort.InferenceSession(f"{path}models/model.onnx", providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    proba = sess.run(None, {name: X})[0].ravel()
    return proba


def main():
    # 1. Граф ONNX корректен
    onnx.checker.check_model(onnx.load(f"{path}models/model.onnx"))

    X, y = load_test_data()
    model = build_model()
    p_torch = predict_torch(model, X)
    p_onnx = predict_onnx(X)

    # 2. Максимальное расхождение выходов
    max_diff = np.max(np.abs(p_torch - p_onnx))
    print(f"Максимальное расхождение PyTorch vs ONNX: {max_diff:.2e}")

    # 3. ROC-AUC не изменился после конвертации
    auc_torch = roc_auc_score(y, p_torch)
    auc_onnx = roc_auc_score(y, p_onnx)
    print(f"ROC-AUC PyTorch: {auc_torch:.4f}")
    print(f"ROC-AUC ONNX:    {auc_onnx:.4f}")
    print(f"Разница ROC-AUC: {abs(auc_torch - auc_onnx):.2e}")

    # 4. Совпадение решений по порогу 0.5
    agree = ((p_torch > 0.5) == (p_onnx > 0.5)).mean()
    print(f"Доля совпадающих решений: {agree:.4f}")

    # Падаем, если выходы расходятся больше допуска
    np.testing.assert_allclose(p_torch, p_onnx, rtol=RTOL, atol=ATOL)
    assert abs(auc_torch - auc_onnx) < 1e-4
    assert agree > 0.999
    print("ONNX conversion OK")


if __name__ == "__main__":
    main()
