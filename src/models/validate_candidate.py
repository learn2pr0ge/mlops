"""Автотесты модели-кандидата перед деплоем (этап 7.3)

Проверяем кандидата из папки переобучения (MODEL_OUT_DIR, по умолчанию
models/candidate) по трём критериям:
  1. сверка выходов PyTorch и ONNX кандидата (конвертация не сломана);
  2. ROC-AUC кандидата не хуже champion (прод models/) минус допуск;
  3. latency инференса в разумных пределах (санити-проверка).
Скрипт падает (exit 1), если любой критерий не выполнен — тогда DAG краснеет.
"""

import os
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch

from src.models.nn import Net
from src.models.onnx_conversion import ExportWrapper

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

# Папка кандидата (куда переобучение положило модель) и прод-папка champion
CANDIDATE_DIR = os.environ.get("MODEL_OUT_DIR", "models/candidate")
CHAMPION_DIR = "models"

# Допуски
RTOL = 1e-4
ATOL = 1e-5
AUC_TOLERANCE = 0.005  # кандидат может быть не хуже champion минус 0.005
LATENCY_LIMIT_MS = 50  # средняя latency одного инференса, мс


# Сырой test (23 признака + target), сохранён в nn.py при обучении
def load_test_data():
    try:
        df = pd.read_csv(f"{path}data/processed/test.csv")
    except FileNotFoundError:
        print("Файл data/processed/test.csv не найден, обучите сеть: make train-nn")
        return sys.exit(1)
    y = df["target"].values
    X = df.drop("target", axis=1).values.astype(np.float32)
    return X, y


# Собираем PyTorch-модель (ExportWrapper) из весов и scaler в указанной папке
def build_torch_model(model_dir):
    net = Net()
    net.load_state_dict(torch.load(f"{path}{model_dir}/model.pt", map_location="cpu"))
    scaler = joblib.load(f"{path}{model_dir}/scaler.pkl")
    return ExportWrapper(net, scaler.mean_, scaler.scale_).eval()


# Вероятности PyTorch-модели
def predict_torch(model, X):
    with torch.no_grad():
        return model(torch.from_numpy(X)).numpy().ravel()


# Вероятности ONNX-модели из указанной папки
def predict_onnx(model_dir, X, model_file="model.onnx"):
    sess = ort.InferenceSession(
        f"{path}{model_dir}/{model_file}", providers=["CPUExecutionProvider"]
    )
    name = sess.get_inputs()[0].name
    return sess.run(None, {name: X})[0].ravel()


# Средняя latency одного инференса ONNX в мс
def measure_latency(model_dir, X, n=200, model_file="model.onnx"):
    sess = ort.InferenceSession(
        f"{path}{model_dir}/{model_file}", providers=["CPUExecutionProvider"]
    )
    name = sess.get_inputs()[0].name
    one = X[:1]
    # прогрев
    for _ in range(20):
        sess.run(None, {name: one})
    start = time.perf_counter()
    for _ in range(n):
        sess.run(None, {name: one})
    return (time.perf_counter() - start) / n * 1000


# Критерий качества: кандидат не хуже champion минус допуск
# Если champion ещё нет (None) — первый запуск, кандидат проходит
def quality_passed(auc_candidate, auc_champion, tolerance=AUC_TOLERANCE):
    if auc_champion is None:
        return True
    return auc_candidate >= auc_champion - tolerance


# Валидация кандидата: возвращает dict с результатами и флагом passed
def validate(candidate_dir=CANDIDATE_DIR, champion_dir=CHAMPION_DIR):
    X, y = load_test_data()

    # 1. Граф ONNX кандидата корректен + сверка с PyTorch
    onnx.checker.check_model(onnx.load(f"{path}{candidate_dir}/model.onnx"))
    p_torch = predict_torch(build_torch_model(candidate_dir), X)
    p_onnx = predict_onnx(candidate_dir, X)
    max_diff = float(np.max(np.abs(p_torch - p_onnx)))
    conversion_ok = np.allclose(p_torch, p_onnx, rtol=RTOL, atol=ATOL)

    # 2. ROC-AUC кандидата vs champion (на одном test)
    auc_candidate = roc_auc_score(y, p_onnx)
    try:
        p_champion = predict_onnx(champion_dir, X)
        auc_champion = roc_auc_score(y, p_champion)
    except Exception:
        # champion ещё не существует (первый запуск) — кандидат проходит по качеству
        auc_champion = None
    quality_ok = quality_passed(auc_candidate, auc_champion)

    # 3. latency санити
    latency_ms = measure_latency(candidate_dir, X)
    latency_ok = latency_ms < LATENCY_LIMIT_MS

    passed = bool(conversion_ok and quality_ok and latency_ok)
    return {
        "passed": passed,
        "max_diff": max_diff,
        "conversion_ok": conversion_ok,
        "auc_candidate": auc_candidate,
        "auc_champion": auc_champion,
        "quality_ok": quality_ok,
        "latency_ms": latency_ms,
        "latency_ok": latency_ok,
    }


def main():
    r = validate()
    print("=" * 50)
    print("Автотест модели-кандидата (этап 7.3)")
    print("=" * 50)
    print(f"Папка кандидата:        {CANDIDATE_DIR}")
    print(
        f"Расхождение Torch/ONNX: {r['max_diff']:.2e} ({'OK' if r['conversion_ok'] else 'FAIL'})"
    )
    champ = f"{r['auc_champion']:.4f}" if r["auc_champion"] is not None else "нет (первый запуск)"
    print(f"ROC-AUC champion:       {champ}")
    print(
        f"ROC-AUC кандидата:      {r['auc_candidate']:.4f} ({'OK' if r['quality_ok'] else 'FAIL'})"
    )
    print(
        f"Latency инференса:      {r['latency_ms']:.3f} мс ({'OK' if r['latency_ok'] else 'FAIL'})"
    )
    print("=" * 50)

    if not r["passed"]:
        print("Кандидат НЕ прошёл проверку — деплой отменён")
        return sys.exit(1)
    print("Кандидат прошёл проверку — можно деплоить")


if __name__ == "__main__":
    main()
