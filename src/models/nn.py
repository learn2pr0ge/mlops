"""Нейросеть на PyTorch для кредитного скоринга (этап 1.1)"""

import os
from pathlib import Path
import sys

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn, optim

torch.manual_seed(42)

os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

# Папка для весов и scaler: по умолчанию models/, для кандидата — через MODEL_OUT_DIR
MODEL_OUT_DIR = os.environ.get("MODEL_OUT_DIR", "models")


# Загрузка данных (23 признака + target, без фичеринга)
def load_data() -> pd.DataFrame:
    try:
        df = pd.read_csv(f"{path}data/raw/credit-scoring-model-cleaned.csv")
        return df
    except FileNotFoundError:
        print("Файл датасета не найден")
        return sys.exit(1)


# Архитектура сети 23 -> 64 -> 32 -> 16 -> 1
class Net(nn.Module):
    def __init__(self, n_in=23):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.norm1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64, 32)
        self.norm2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(32, 16)
        self.norm3 = nn.BatchNorm1d(16)
        self.act3 = nn.ReLU()
        self.drop3 = nn.Dropout(0.3)
        self.fc4 = nn.Linear(16, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.norm2(x)
        x = self.act2(x)
        x = self.drop2(x)
        x = self.fc3(x)
        x = self.norm3(x)
        x = self.act3(x)
        x = self.drop3(x)
        x = self.fc4(x)
        return x


# Разбивка train/test и скейлинг, возвращаем тензоры и обученный scaler
def prepare_tensors(df: pd.DataFrame, device):
    y = df["target"]
    X = df.drop("target", axis=1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    # Сохраняем сырой test (23 признака + target) для валидации ONNX (этап 1.3)
    test_df = X_test.copy()
    test_df["target"] = y_test.values
    Path(f"{path}data/processed").mkdir(parents=True, exist_ok=True)
    test_df.to_csv(f"{path}data/processed/test.csv", index=False)
    # Скейлинг признаков, scaler обучаем только на train
    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_test = scaler.transform(X_test)
    # Перевод в тензоры
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)
    return X_train, X_test, y_train, y_test, scaler


# Обучение модели
def train_model(model, X_train, y_train, device):
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-5)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X_train, y_train),
        batch_size=256,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    for epoch in range(50):
        model.train()
        epoch_loss = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch + 1} loss: {epoch_loss / len(loader):.4f}")
    return model


# Считаем метрики на test по вероятности (ROC-AUC именно по proba, не по меткам)
def eval_model(model, X_test, y_test):
    model.eval()
    with torch.no_grad():
        proba = torch.sigmoid(model(X_test)).squeeze().cpu().numpy()
    pred = (proba > 0.5).astype(int)
    metrics = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    return metrics


# Сохраняем веса сети (state_dict) и scaler рядом
def save_model(model, scaler):
    out_dir = Path(f"{path}{MODEL_OUT_DIR}")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(out_dir / "model.pt"))
    joblib.dump(scaler, str(out_dir / "scaler.pkl"))
    print(f"Модель сохранена в {MODEL_OUT_DIR}/model.pt, scaler в {MODEL_OUT_DIR}/scaler.pkl")


def main():
    # MLflow в отдельный эксперимент, чтобы не мешать sklearn-моделям
    project_root = Path(__file__).resolve().parent.parent.parent
    mlflow.set_tracking_uri(str(project_root / "mlruns"))
    mlflow.set_experiment("credit-scoring-nn")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    df = load_data()
    X_train, X_test, y_train, y_test, scaler = prepare_tensors(df, device)
    model = Net().to(device)

    with mlflow.start_run(run_name="credit-scoring-nn"):
        mlflow.log_param("model_type", "PyTorch MLP")
        mlflow.log_param("epochs", 50)
        mlflow.log_param("batch_size", 256)
        mlflow.log_param("lr", 1e-2)
        mlflow.log_param("weight_decay", 1e-5)

        model = train_model(model, X_train, y_train, device)
        metrics = eval_model(model, X_test, y_test)

        for name, value in metrics.items():
            print(f"Метрика {name} нейросети: {value}")
            mlflow.log_metric(name, value)

        save_model(model, scaler)

    print(f"ROC-AUC нейросети на test: {metrics['roc_auc']}")


if __name__ == "__main__":
    main()
