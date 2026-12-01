import io

import numpy as np
import onnxruntime as ort
from sklearn.preprocessing import StandardScaler
import torch

from src.models.nn import Net
from src.models.onnx_conversion import ExportWrapper
from src.models.validate_onnx import predict_torch


## Собираем модель для экспорта на лету: рандомные веса сети + scaler на случайных данных
def build_export_model():
    np.random.seed(42)
    X = np.random.randn(100, 23).astype(np.float32)
    scaler = StandardScaler().fit(X)
    net = Net()
    model = ExportWrapper(net, scaler.mean_, scaler.scale_).eval()
    return model


## Экспортируем модель в ONNX в память и возвращаем onnxruntime-сессию
def build_session(model):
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
    return ort.InferenceSession(buf.getvalue(), providers=["CPUExecutionProvider"])


class TestValidateOnnx:
    ## Тесты для проверки валидации конвертации PyTorch -> ONNX

    def test_predict_torch_shape_and_range(self):
        ## Тест проверяет что predict_torch дает плоский массив вероятностей [0, 1]
        model = build_export_model()
        X = np.random.randn(16, 23).astype(np.float32)
        proba = predict_torch(model, X)
        assert proba.shape == (16,)
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_torch_and_onnx_outputs_match(self):
        ## Тест проверяет что выходы PyTorch и ONNX совпадают в допуске
        model = build_export_model()
        sess = build_session(model)
        name = sess.get_inputs()[0].name

        X = np.random.randn(32, 23).astype(np.float32)
        p_torch = predict_torch(model, X)
        p_onnx = sess.run(None, {name: X})[0].ravel()

        np.testing.assert_allclose(p_torch, p_onnx, rtol=1e-4, atol=1e-5)

    def test_decisions_agree(self):
        ## Тест проверяет что решения по порогу 0.5 у PyTorch и ONNX совпадают
        model = build_export_model()
        sess = build_session(model)
        name = sess.get_inputs()[0].name

        X = np.random.randn(64, 23).astype(np.float32)
        p_torch = predict_torch(model, X)
        p_onnx = sess.run(None, {name: X})[0].ravel()

        agree = ((p_torch > 0.5) == (p_onnx > 0.5)).mean()
        assert agree > 0.999
