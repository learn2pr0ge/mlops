"""Сравнение оригинальной и квантованной ONNX-моделей (этап 1.4)"""

import os
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as rt
import pandas as pd
from sklearn.metrics import roc_auc_score

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"


# Загрузка test-выборки для сравнения
def load_test_data() -> pd.DataFrame:
    test_path = f"{path}data/processed/test.csv"
    try:
        df = pd.read_csv(test_path)
        return df
    except FileNotFoundError:
        print(f"Файл {test_path} не найден. Сначала запустите 'make train-nn'")
        return sys.exit(1)


# Получить метрики модели: размер файла, latency, ROC-AUC и решения
def get_model_metrics(model_path: str, X_test: np.ndarray, y_test: np.ndarray):
    if not Path(model_path).exists():
        return None

    # Размер файла в мегабайтах
    file_size = Path(model_path).stat().st_size / (1024 * 1024)

    # Создаём сессию ONNX Runtime на CPU
    sess = rt.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    # Инференс: 100 прогонов на test для замера latency
    n_samples = len(X_test)
    n_runs = 100

    # Измеряем время выполнения
    times = []
    predictions = None

    for _ in range(n_runs):
        start = time.perf_counter()
        output = sess.run(
            None,
            {"features": X_test.astype(np.float32)},
        )
        end = time.perf_counter()
        times.append(end - start)
        predictions = output[0]  # Последний запуск сохраняем для метрик

    # Latency в миллисекундах (среднее время на один батч)
    avg_time_ms = np.mean(times) * 1000

    # Throughput: примеров в секунду
    throughput = n_samples / np.mean(times)

    # ROC-AUC на test-выборке
    predictions_flat = predictions.flatten()
    roc_auc = roc_auc_score(y_test, predictions_flat)

    # Решения по порогу 0.5
    decisions = (predictions_flat > 0.5).astype(int)
    return {
        "size_mb": file_size,
        "latency_ms": avg_time_ms,
        "throughput": throughput,
        "roc_auc": roc_auc,
        "decisions": decisions,
    }


# Сравнение оригинальной и квантованой моделей
def compare_models():
    # Пути к моделям
    original_path = f"{path}models/model.onnx"
    quantized_path = f"{path}models/model_quantized.onnx"

    if not Path(original_path).exists():
        print(f"Файл {original_path} не найден. Сначала запустите 'make onnx'")
        return False

    if not Path(quantized_path).exists():
        print(f"Файл {quantized_path} не найден. Сначала запустите 'make quantize'")
        return False

    # Загрузим test-выборку
    df = load_test_data()
    X_test = df.drop("target", axis=1).values
    y_test = df["target"].values

    print("Измеряю метрики оригинальной модели...")
    original_metrics = get_model_metrics(original_path, X_test, y_test)

    print("Измеряю метрики квантованой модели...")
    quantized_metrics = get_model_metrics(quantized_path, X_test, y_test)

    if original_metrics is None or quantized_metrics is None:
        print("Ошибка при загрузке моделей")
        return False

    # Вычисляем улучшения
    size_improvement = (1 - quantized_metrics["size_mb"] / original_metrics["size_mb"]) * 100
    latency_improvement = (
        1 - quantized_metrics["latency_ms"] / original_metrics["latency_ms"]
    ) * 100
    auc_diff = quantized_metrics["roc_auc"] - original_metrics["roc_auc"]

    # Сравнение решений
    decisions_match = (
        np.sum(original_metrics["decisions"] == quantized_metrics["decisions"]) / len(y_test) * 100
    )

    # Выводим резултаты
    print("\n" + "=" * 60)
    print("Резултаты квантования:")
    print("=" * 60)
    print(f"Размер оригинала: {original_metrics['size_mb']:.4f} МБ")
    print(f"Размер квантованой: {quantized_metrics['size_mb']:.4f} МБ")
    print(f"Сжатие на {size_improvement:.1f}%")
    print()

    print(f"Latency оригинала: {original_metrics['latency_ms']:.2f} мс")
    print(f"Latency квантованой: {quantized_metrics['latency_ms']:.2f} мс")
    print(f"Улучшение на {latency_improvement:.1f}%")
    print()

    print(f"Throughput оригинала: {original_metrics['throughput']:.0f} выборок/сек")
    print(f"Throughput квантованой: {quantized_metrics['throughput']:.0f} выборок/сек")
    print()

    print(f"ROC-AUC оригинала: {original_metrics['roc_auc']:.4f}")
    print(f"ROC-AUC квантованой: {quantized_metrics['roc_auc']:.4f}")
    print(f"Разница: {auc_diff:.4f}")
    print()

    print(f"Решений совпало: {decisions_match:.2f}%")
    print("=" * 60)

    # Вывод заключения
    print("Итоги:")
    print("-" * 60)
    if size_improvement > 30:
        print(f"Размер хорошо сжат - {size_improvement:.1f}%")
    if latency_improvement > 10:
        print(f"Latency улучшен - {latency_improvement:.1f}%")
    if abs(auc_diff) < 0.01:
        print(f"Качество сохранено - потеря ROC-AUC {auc_diff:.4f}")
    if decisions_match > 90:
        print(f"Решения совпадают хорошо - {decisions_match:.2f}%")

    print("-" * 60)
    print()
    return True


if __name__ == "__main__":
    success = compare_models()
    if not success:
        exit(1)
