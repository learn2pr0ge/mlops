"""Отчёт о дрейфе данных через Evidently (этап 6.1)"""

import json
from pathlib import Path
import sys

from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
import pandas as pd

path = Path(__file__).resolve().parent
path = str(path)
path = path[:-10]

# Категориальные и числовые признаки (как в детекции дрифта API)
CAT_FEATURES = [
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "PAY_1",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
]

# Числовые признаки, которые сдвигаем для симуляции дрифта
SHIFT_FEATURES = [
    "LIMIT_BAL",
    "AGE",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]


# Эталон (reference): сырой test (23 признака, без target)
def load_reference():
    try:
        df = pd.read_csv(f"{path}data/processed/test.csv")
    except FileNotFoundError:
        print("Файл data/processed/test.csv не найден, обучите сеть: make train-nn")
        return sys.exit(1)
    return df.drop(columns="target")


# Симуляция дрифта: сдвигаем числовые признаки множителем и сдвигом на часть std
def make_current(ref):
    cur = ref.copy()
    for col in SHIFT_FEATURES:
        cur[col] = cur[col] * 1.5 + cur[col].std() * 0.5
    return cur


# Строим отчёт Evidently по дрифту данных
def build_report(ref, cur):
    num_features = [c for c in ref.columns if c not in CAT_FEATURES]
    definition = DataDefinition(numerical_columns=num_features, categorical_columns=CAT_FEATURES)
    ref_ds = Dataset.from_pandas(ref, data_definition=definition)
    cur_ds = Dataset.from_pandas(cur, data_definition=definition)
    report = Report([DataDriftPreset()])
    # порядок: сначала current, потом reference
    return report.run(cur_ds, ref_ds)


# Доля и число дрейфующих признаков из результата отчёта
def drift_summary(snapshot):
    result = snapshot.dict()
    value = result["metrics"][0]["value"]
    return value["count"], value["share"]


def main():
    ref = load_reference()
    cur = make_current(ref)
    snapshot = build_report(ref, cur)

    # Папка для отчётов
    reports_dir = Path(f"{path}monitoring/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Сохраняем HTML и JSON
    snapshot.save_html(str(reports_dir / "drift_report.html"))
    with open(reports_dir / "drift.json", "w") as f:
        json.dump(snapshot.dict(), f, default=str, ensure_ascii=False, indent=2)

    count, share = drift_summary(snapshot)
    print(f"Дрейфующих признаков: {int(count)} из {len(ref.columns)}")
    print(f"Доля дрейфа: {share:.2f}")
    print(f"Отчёт сохранён: {reports_dir / 'drift_report.html'}")


if __name__ == "__main__":
    main()
