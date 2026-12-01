"""Тесты для квантования ONNX-модели (этап 1.4)"""

import io
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from sklearn.preprocessing import StandardScaler
import torch

from src.models.nn import Net


## Собираем модель для экспорта на лету: рандомные веса сети + scaler на случайных данных
@pytest.fixture
def export_model():
    np.random.seed(42)
    X = np.random.randn(100, 23).astype(np.float32)
    scaler = StandardScaler().fit(X)
    net = Net()
    # Обёртка с нормализацией
    from onnx_conversion import ExportWrapper

    model = ExportWrapper(net, scaler.mean_, scaler.scale_).eval()
    return model


## Экспортируем модель в ONNX в память (BytesIO), не трогая диск
def export_to_buffer(model):
    dummy = torch.randn(1, 23)
    buf = io.BytesIO()
    torch.onnx.export(
        model,
        dummy,
        buf,
        input_names=["features"],
        output_names=["probability"],
        dynamic_axes={"features": {0: "batch"}, "probability": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    return buf.getvalue()


class TestQuantization:
    ## Тесты для проверки квантования INT8 модели

    def test_quantized_model_created(self):
        ## Тест проверяет что файл квантованой модели существует
        quantized_path = Path(__file__).resolve().parent.parent / "models" / "model_quantized.onnx"
        assert quantized_path.exists(), f"Квантованная модель не найдена: {quantized_path}"

    def test_quantized_model_smaller_than_original(self):
        ## Тест проверяет что квантованная модель меньше оригинальной
        original_path = Path(__file__).resolve().parent.parent / "models" / "model.onnx"
        quantized_path = Path(__file__).resolve().parent.parent / "models" / "model_quantized.onnx"

        if not original_path.exists() or not quantized_path.exists():
            pytest.skip("Модели не найдены на диске")

        orig_size = original_path.stat().st_size
        quant_size = quantized_path.stat().st_size

        # Квантованная модель должна быть меньше оригинальной на 20-50%
        ratio = quant_size / orig_size
        assert ratio < 0.95, f"Квантованная модель не сжата: {ratio:.2%}"

    def test_quantized_model_onnx_valid(self):
        ## Тест проверяет что ONNX граф квантованной модели коректен
        quantized_path = Path(__file__).resolve().parent.parent / "models" / "model_quantized.onnx"

        if not quantized_path.exists():
            pytest.skip("Квантованная модель не найдена на диске")

        # Загружаем и проверяем граф
        model_onnx = onnx.load(str(quantized_path))
        onnx.checker.check_model(model_onnx)

    def test_quantized_model_inference_works(self):
        ## Тест проверяет что квантованная модель дает вывод на CPU
        quantized_path = Path(__file__).resolve().parent.parent / "models" / "model_quantized.onnx"

        if not quantized_path.exists():
            pytest.skip("Квантованная модель не найдена на диске")

        sess = ort.InferenceSession(str(quantized_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name

        # Инференс на батче
        x = np.random.randn(8, 23).astype(np.float32)
        output = sess.run(None, {input_name: x})

        # Проверяем форму и диапазон
        assert len(output) > 0
        pred = output[0]
        assert pred.shape == (8, 1)
        assert pred.min() >= 0.0
        assert pred.max() <= 1.0

    def test_quantized_model_produces_probabilities(self):
        ## Тест проверяет что квантованная модель дает вероятности в диапазоне [0, 1]
        quantized_path = Path(__file__).resolve().parent.parent / "models" / "model_quantized.onnx"
        if not quantized_path.exists():
            pytest.skip("Квантованная модель не найдена на диске")

        sess = ort.InferenceSession(str(quantized_path), providers=["CPUExecutionProvider"])
        input_name = sess.get_inputs()[0].name

        # Прогоняем несколько батчей
        for _ in range(3):
            x = np.random.randn(8, 23).astype(np.float32)
            output = sess.run(None, {input_name: x})[0]

            # Все значения должны быть в диапазоне [0, 1]
            assert output.min() >= 0.0, f"Минимум {output.min()} < 0"
            assert output.max() <= 1.0, f"Максимум {output.max()} > 1"
