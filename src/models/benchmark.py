"""Бенчмарк latency и throughput для ONNX и INT8 моделей (этап 1.5)"""

import os
from pathlib import Path
import sys
import time

import numpy as np
import onnxruntime as rt
import pandas as pd

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"


# Загрузка test-выборки
def load_test_data() -> np.ndarray:
    test_path = f"{path}data/processed/test.csv"
    try:
        df = pd.read_csv(test_path)
        X_test = df.drop("target", axis=1).values.astype(np.float32)
        return X_test
    except FileNotFoundError:
        print(f"Файл {test_path} не найден. Сначала запустите 'make train-nn'")
        return sys.exit(1)


# Бенчмарк для одной модели: latency с разными батчами
def benchmark_model(model_path: str, X_test: np.ndarray, batch_sizes=[1, 32, 256]):
    if not Path(model_path).exists():
        print(f"Модель {model_path} не найдена")
        return None

    # Размер файла
    file_size_kb = Path(model_path).stat().st_size / 1024

    sess = rt.InferenceSession(model_path, providers=["CPUExecutionProvider"])

    results = {
        "size_kb": file_size_kb,
        "latency_p50": {},
        "latency_p95": {},
        "latency_p99": {},
        "throughput": {},
    }

    total_samples = len(X_test)

    for batch_size in batch_sizes:
        times = []

        # Генерируем батчи
        for i in range(0, total_samples, batch_size):
            batch = X_test[i : i + batch_size]  # noqa: E203

            # Прогрев (20 батчей для разминки)
            if i == 0:
                for _ in range(20):
                    sess.run(None, {"features": batch})

            # Измеряем 100 прогонов батча
            for _ in range(100):
                start = time.perf_counter()
                sess.run(None, {"features": batch})
                end = time.perf_counter()
                times.append((end - start) * 1000)  # в миллисекундах

        # Вычисляем перцентили
        times = np.array(times)
        results["latency_p50"][batch_size] = np.percentile(times, 50)
        results["latency_p95"][batch_size] = np.percentile(times, 95)
        results["latency_p99"][batch_size] = np.percentile(times, 99)

        # Throughput: примеры в секунду
        avg_time_sec = np.mean(times) / 1000
        throughput = batch_size / avg_time_sec
        results["throughput"][batch_size] = throughput

    return results


# Основной бенчмарк
def run_benchmark():
    # Пути к моделям
    original_path = f"{path}models/model.onnx"
    quantized_path = f"{path}models/model_quantized.onnx"

    if not Path(original_path).exists():
        print(f"Файл {original_path} не найден. Сначала запустите 'make onnx'")
        return False

    if not Path(quantized_path).exists():
        print(f"Файл {quantized_path} не найден. Сначала запустите 'make quantize'")
        return False

    # Загружаем test-выборку
    X_test = load_test_data()
    batch_sizes = [1, 32, 256]

    print("Бенчмарк оригинальной ONNX-модели (FP32)...")
    original_metrics = benchmark_model(original_path, X_test, batch_sizes)

    print("Бенчмарк квантованной ONNX-модели (INT8)...")
    quantized_metrics = benchmark_model(quantized_path, X_test, batch_sizes)

    if original_metrics is None or quantized_metrics is None:
        print("Ошибка при загрузке моделей")
        return False

    # Вывод результатов
    print("\n" + "=" * 80)
    print("БЕНЧМАРК: Оригинальная (FP32) vs Квантованная (INT8)")
    print("=" * 80)

    # Размер файла
    print("\nРазмер файла:")
    print(f"  FP32: {original_metrics['size_kb']:.2f} КБ")
    print(f"  INT8: {quantized_metrics['size_kb']:.2f} КБ")
    size_improvement = (1 - quantized_metrics["size_kb"] / original_metrics["size_kb"]) * 100
    print(f"  Улучшение: {size_improvement:.1f}%")

    # Latency для разных батчей
    print("\nLatency (миллисекунды):")
    print(f"{'Батч':<10} {'FP32 p50':<12} {'INT8 p50':<12} {'FP32 p95':<12} {'INT8 p95':<12}")
    print("-" * 60)

    for batch_size in batch_sizes:
        fp32_p50 = original_metrics["latency_p50"][batch_size]
        int8_p50 = quantized_metrics["latency_p50"][batch_size]
        fp32_p95 = original_metrics["latency_p95"][batch_size]
        int8_p95 = quantized_metrics["latency_p95"][batch_size]

        print(
            f"{batch_size:<10} {fp32_p50:<12.3f} {int8_p50:<12.3f} {fp32_p95:<12.3f} {int8_p95:<12.3f}"
        )

    # Throughput для разных батчей
    print("\nThroughput (примеры/сек):")
    print(f"{'Батч':<10} {'FP32':<20} {'INT8':<20} {'Улучшение %':<15}")
    print("-" * 65)

    for batch_size in batch_sizes:
        fp32_tp = original_metrics["throughput"][batch_size]
        int8_tp = quantized_metrics["throughput"][batch_size]
        tp_improvement = (int8_tp / fp32_tp - 1) * 100

        print(f"{batch_size:<10} {fp32_tp:<20.0f} {int8_tp:<20.0f} {tp_improvement:<15.1f}%")

    print("=" * 80)

    # Вывод рекомендаций
    print("\nРекомендации по конфигурации:")
    print("-" * 80)
    avg_latency_int8 = np.mean([quantized_metrics["latency_p95"][bs] for bs in batch_sizes])
    avg_latency_fp32 = np.mean([original_metrics["latency_p95"][bs] for bs in batch_sizes])

    print(f"1. INT8-квантование даёт сжатие на {size_improvement:.1f}%")
    latency_improvement = (1 - avg_latency_int8 / avg_latency_fp32) * 100
    print(f"2. Latency улучшен примерно на {latency_improvement:.1f}%")
    print("3. Рекомендуется использовать INT8-модель для продакшена")
    print("4. Оптимальный размер батча для интерактивного скоринга: batch=1")
    print("5. Оптимальный размер батша для пакетного скоринга: batch=256")

    print("=" * 80)
    return True


if __name__ == "__main__":
    success = run_benchmark()
    if not success:
        exit(1)
