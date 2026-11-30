"""Экспорт нейросети PyTorch в ONNX (этап 1.2)"""

from pathlib import Path
import sys

import joblib
import onnx
import torch
from torch import nn

# Добавляем src в path, чтобы импортировать архитектуру сети из nn.py
src_path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(src_path))

from models.nn import Net

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]


# Обёртка для экспорта: нормализация + сеть + sigmoid
# ONNX принимает сырые 23 признака и отдаёт вероятность
class ExportWrapper(nn.Module):
    def __init__(self, net, mean, scale):
        super(ExportWrapper, self).__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def forward(self, x):
        x = (x - self.mean) / self.scale
        return torch.sigmoid(self.net(x))


# Загрузка весов сети и scaler, сборка модели для экспорта
def build_model():
    net = Net()
    net.load_state_dict(torch.load(f"{path}models/model.pt", map_location="cpu"))
    scaler = joblib.load(f"{path}models/scaler.pkl")
    # eval() обязателен: иначе BatchNorm/Dropout дадут неверный выход
    model = ExportWrapper(net, scaler.mean_, scaler.scale_).eval()
    return model


# Экспорт в ONNX с динамическим батчем
def export_onnx(model):
    dummy = torch.randn(1, 23)
    torch.onnx.export(
        model,
        dummy,
        f"{path}models/model.onnx",
        input_names=["features"],
        output_names=["probability"],
        dynamic_axes={"features": {0: "batch"}, "probability": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print("Модель сохранена в models/model.onnx")


def main():
    model = build_model()
    export_onnx(model)
    # Проверяем корректность графа ONNX
    onnx.checker.check_model(onnx.load(f"{path}models/model.onnx"))
    print("ONNX export OK")


if __name__ == "__main__":
    main()
