"""Регистрация двух версий модели в MLflow Registry для A/B (этап 6.3)"""

import os
from pathlib import Path

import mlflow
from mlflow import MlflowClient
import onnx

# MLflow 3.x переводит file store в maintenance mode, разрешаем его явно
os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

REGISTERED_NAME = "credit-scoring-nn"

# Две версии модели: champion (FP32, точнее) и challenger (INT8, дешевле)
MODELS = [
    {
        "file": "models/model.onnx",
        "alias": "champion",
        "roc_auc": 0.7678,
        "quantization": "fp32",
    },
    {
        "file": "models/model_quantized.onnx",
        "alias": "challenger",
        "roc_auc": 0.7626,
        "quantization": "int8",
    },
]


# Логируем ONNX-модель в run и регистрируем версию в Registry
def register_one(model_info):
    onnx_model = onnx.load(f"{path}{model_info['file']}")
    size_mb = Path(f"{path}{model_info['file']}").stat().st_size / (1024 * 1024)
    with mlflow.start_run(run_name=model_info["quantization"]):
        mlflow.log_metric("roc_auc", model_info["roc_auc"])
        mlflow.log_metric("size_mb", size_mb)
        mlflow.log_param("quantization", model_info["quantization"])
        mlflow.onnx.log_model(onnx_model, name="model", registered_model_name=REGISTERED_NAME)


def main():
    project_root = Path(__file__).resolve().parent.parent.parent
    mlflow.set_tracking_uri(str(project_root / "mlruns"))
    mlflow.set_experiment("credit-scoring-nn")

    client = MlflowClient()

    # Регистрируем обе модели, запоминаем номера версий по порядку
    for model_info in MODELS:
        register_one(model_info)

    # Свежие версии идут в начале списка; сопоставляем alias по порядку регистрации
    versions = client.search_model_versions(f"name='{REGISTERED_NAME}'")
    versions = sorted(versions, key=lambda v: int(v.version))

    # Последние len(MODELS) версий — только что зарегистрированные
    new_versions = versions[-len(MODELS) :]
    for model_info, version in zip(MODELS, new_versions):
        client.set_registered_model_alias(REGISTERED_NAME, model_info["alias"], version.version)
        print(
            f"{model_info['alias']:<12} -> версия {version.version} ({model_info['quantization']})"
        )


if __name__ == "__main__":
    main()
