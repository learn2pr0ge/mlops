import io

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from sklearn.preprocessing import StandardScaler
import torch

from src.models.nn import Net
from src.models.onnx_conversion import ExportWrapper


## Собираем модель для экспорта на лету: рандомные веса сети + scaler на случайных данных
@pytest.fixture
def export_model():
    np.random.seed(42)
    X = np.random.randn(100, 23).astype(np.float32)
    scaler = StandardScaler().fit(X)
    net = Net()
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


class TestOnnx:
    ## Тесты для проверки экспорта нейросети в ONNX

    def test_wrapper_output_shape(self, export_model):
        ## Тест проверяет что обертка на входе (4, 23) дает выход (4, 1)
        x = torch.randn(4, 23)
        with torch.no_grad():
            out = export_model(x)
        assert out.shape == (4, 1)

    def test_wrapper_output_is_probability(self, export_model):
        ## Тест проверяет что выход обертки это вероятность в диапазоне [0, 1]
        x = torch.randn(8, 23)
        with torch.no_grad():
            out = export_model(x).numpy()
        assert out.min() >= 0.0
        assert out.max() <= 1.0

    def test_export_to_onnx_runs(self, export_model):
        ## Тест проверяет что экспорт проходит и граф ONNX корректен
        onnx_bytes = export_to_buffer(export_model)
        model_onnx = onnx.load_from_string(onnx_bytes)
        onnx.checker.check_model(model_onnx)

    def test_onnx_dynamic_batch(self, export_model):
        ## Тест проверяет что ONNX принимает разный размер батча
        onnx_bytes = export_to_buffer(export_model)
        sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        for bs in (1, 8):
            x = np.random.randn(bs, 23).astype(np.float32)
            out = sess.run(None, {name: x})[0]
            assert out.shape == (bs, 1)
            assert out.min() >= 0.0
            assert out.max() <= 1.0

    def test_onnx_matches_pytorch(self, export_model):
        ## Тест проверяет что выходы PyTorch и ONNX совпадают
        onnx_bytes = export_to_buffer(export_model)
        sess = ort.InferenceSession(onnx_bytes, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name

        x = np.random.randn(16, 23).astype(np.float32)
        with torch.no_grad():
            p_torch = export_model(torch.from_numpy(x)).numpy().ravel()
        p_onnx = sess.run(None, {name: x})[0].ravel()

        np.testing.assert_allclose(p_torch, p_onnx, rtol=1e-4, atol=1e-5)
