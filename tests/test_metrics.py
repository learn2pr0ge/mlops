from fastapi.testclient import TestClient

from src.api.api_model import app


class TestMetrics:
    ## Тесты для метрик приложения (этап 5.1)

    def test_metrics_endpoint_available(self):
        ## Тест проверяет что /metrics отвечает и отдаёт наши метрики
        client = TestClient(app)
        response = client.get("/metrics/")
        assert response.status_code == 200
        assert "scoring_requests_total" in response.text

    def test_predict_increments_metrics(self, valid_client):
        ## Тест проверяет что после /predict счётчики метрик растут
        client = TestClient(app)
        client.post("/predict", json=valid_client)
        response = client.get("/metrics/")
        assert "scoring_predictions_total" in response.text
        assert 'scoring_requests_total{endpoint="/predict"' in response.text
