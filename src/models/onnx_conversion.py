"""Экспорт нейросети PyTorch в ONNX (этап 1.2)"""

import os
from pathlib import Path

import joblib
import onnx
import torch
from torch import nn

from src.models.nn import Net

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

# Папка моделей: по умолчанию models/, для кандидата — через MODEL_OUT_DIR
MODEL_OUT_DIR = os.environ.get("MODEL_OUT_DIR", "models")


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
    net.load_state_dict(torch.load(f"{path}{MODEL_OUT_DIR}/model.pt", map_location="cpu"))
    scaler = joblib.load(f"{path}{MODEL_OUT_DIR}/scaler.pkl")
    # eval() обязателен: иначе BatchNorm/Dropout дадут неверный выход
    model = ExportWrapper(net, scaler.mean_, scaler.scale_).eval()
    return model


# Экспорт в ONNX с динамическим батчем
def export_onnx(model):
    out_dir = Path(f"{path}{MODEL_OUT_DIR}")
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 23)
    torch.onnx.export(
        model,
        dummy,
        str(out_dir / "model.onnx"),
        input_names=["features"],
        output_names=["probability"],
        dynamic_axes={"features": {0: "batch"}, "probability": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(f"Модель сохранена в {MODEL_OUT_DIR}/model.onnx")


def main():
    model = build_model()
    export_onnx(model)
    # Проверяем корректность графа ONNX
    onnx.checker.check_model(onnx.load(f"{path}{MODEL_OUT_DIR}/model.onnx"))
    print("ONNX export OK")


if __name__ == "__main__":
    main()
