"""Квантование ONNX-модели в INT8 (этап 1.4)"""

import os
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

# Папка моделей: по умолчанию models/, для кандидата — через MODEL_OUT_DIR
MODEL_OUT_DIR = os.environ.get("MODEL_OUT_DIR", "models")


# Квантование ONNX-модели с quantize_dynamic (INT8)
def quantize_model():
    model_path = f"{path}{MODEL_OUT_DIR}/model.onnx"
    quantized_path = f"{path}{MODEL_OUT_DIR}/model_quantized.onnx"

    if not Path(model_path).exists():
        print(f"Файл {model_path} не найден. Сначала запустите 'make onnx'")
        return False

    print(f"Квантование {model_path} в INT8...")
    quantize_dynamic(
        model_path,
        quantized_path,
        weight_type=QuantType.QInt8,
    )

    print(f"Квантованая модель сохранена в {quantized_path}")
    return True


if __name__ == "__main__":
    success = quantize_model()
    if not success:
        exit(1)
