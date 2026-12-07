import numpy as np
import pandas as pd

from src.models.evidently_report import build_report, drift_summary


# Небольшой датафрейм из нужных признаков для быстрого теста
def make_df(n=500, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "SEX": rng.integers(1, 3, n),
            "EDUCATION": rng.integers(1, 5, n),
            "MARRIAGE": rng.integers(1, 4, n),
            "PAY_1": rng.integers(-1, 3, n),
            "PAY_2": rng.integers(-1, 3, n),
            "PAY_3": rng.integers(-1, 3, n),
            "PAY_4": rng.integers(-1, 3, n),
            "PAY_5": rng.integers(-1, 3, n),
            "PAY_6": rng.integers(-1, 3, n),
            "LIMIT_BAL": rng.normal(100000, 20000, n),
            "AGE": rng.integers(20, 60, n),
            "BILL_AMT1": rng.normal(10000, 3000, n),
        }
    )


class TestEvidently:
    ## Тесты для отчёта о дрейфе (этап 6.1)

    def test_no_drift_on_same_data(self):
        ## Тест: одинаковые выборки дают нулевой дрифт
        ref = make_df()
        snapshot = build_report(ref, ref.copy())
        count, share = drift_summary(snapshot)
        assert count == 0
        assert share == 0.0

    def test_drift_detected_on_shift(self):
        ## Тест: сдвиг числовых признаков обнаруживается как дрифт
        ref = make_df()
        cur = ref.copy()
        for col in ["LIMIT_BAL", "AGE", "BILL_AMT1"]:
            cur[col] = cur[col] * 2 + 50000
        snapshot = build_report(ref, cur)
        count, share = drift_summary(snapshot)
        assert count > 0
        assert share > 0
