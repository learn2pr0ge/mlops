import numpy as np

from src.models.concept_drift import eval_metrics


class TestConceptDrift:
    ## Тесты для падения качества при дрейфе (этап 6.2)

    def test_eval_metrics_keys_and_range(self):
        ## Тест: eval_metrics возвращает нужные метрики в диапазоне [0, 1]
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        proba = rng.random(200)
        metrics = eval_metrics(y, proba)
        for key in ["roc_auc", "f1", "accuracy", "precision", "recall"]:
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0

    def test_quality_drops_on_worse_proba(self):
        ## Тест: при ухудшении вероятностей ROC-AUC падает
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, 500)
        # хорошие вероятности: коррелируют с таргетом
        good = np.where(y == 1, rng.uniform(0.6, 1.0, 500), rng.uniform(0.0, 0.4, 500))
        # плохие вероятности: почти случайные
        bad = rng.random(500)
        base = eval_metrics(y, good)
        drift = eval_metrics(y, bad)
        assert drift["roc_auc"] < base["roc_auc"]
