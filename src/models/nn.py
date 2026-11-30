""" Реализация Нейронной сети на PyTorch"""

import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

import pandas as pd
import sys
from pathlib import Path

from torch import optim

import joblib

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

# Загрузка данных

def load_data() -> pd.DataFrame:
    try:
        df = pd.read_csv(f"{path}data/raw/credit-scoring-model-cleaned.csv")
        return df
    except FileNotFoundError:
        print("Файл датасета не найден")
        return sys.exit(1)

df = load_data()

# Разбивка данных на train/test

y = df['target']
X = df.drop('target', axis=1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# скейлинг параметров

standardize = StandardScaler().fit(X_train)
X_train = standardize.transform(X_train)
X_test = standardize.transform(X_test)

# Перевод в тензоры

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
X_test = torch.tensor(X_test, dtype=torch.float32).to(device)
y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(device)



class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(23,64)
        self.norm1 = nn.BatchNorm1d(64)
        self.act1 = nn.ReLU()
        self.drop1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(64,32)
        self.norm2 = nn.BatchNorm1d(32)
        self.act2 = nn.ReLU()
        self.drop2 = nn.Dropout(0.3)
        self.fc3 = nn.Linear(32,16)
        self.norm3 = nn.BatchNorm1d(16)
        self.act3 = nn.ReLU()
        self.drop3 = nn.Dropout(0.3)
        self.fc4 = nn.Linear(16,1)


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

model = Net().to(device)



pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-5)

loader = torch.utils.data.DataLoader(
    torch.utils.data.TensorDataset(X_train, y_train),batch_size=256, shuffle=True, num_workers=0, drop_last=True
)

# Обучение модели

for epoch in range(50):
    model.train()
    epoch_loss = 0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        loss = loss_fn(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    print(f'Epoch {epoch+1} loss: {epoch_loss / len(loader):.4f}')

model.eval()
with torch.no_grad():
    proba = torch.sigmoid(model(X_test)).squeeze().cpu().numpy()
pred = (proba > 0.5).astype(int)

print("Accuracy:", round(accuracy_score(y_test, pred), 4))
print("Precision:", round(precision_score(y_test, pred), 4))
print("Recall:", round(recall_score(y_test, pred), 4))
print("F1:", round(f1_score(y_test, pred), 4 ))
print("ROC:", round(roc_auc_score(y_test, pred), 4))


# Сохранение модели в pkl формат

joblib.dump(model, f"{path}models/model_nn.pkl")






