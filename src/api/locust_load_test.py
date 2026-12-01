"""Нагрузочный тест для API (этап 1.5)

Запуск:
  locust -f src/api/locust_load_test.py --headless -u 100 -r 10 -t 2m --host http://localhost:8000
"""

import random

from locust import HttpUser, task


class APIUser(HttpUser):
    """Симуляция пользователя для нагрузочного тестирования API"""

    # Пример запроса с типичными значениями клиента
    example_request = {
        "LIMIT_BAL": random.uniform(10000, 500000),
        "SEX": random.choice([1, 2]),
        "EDUCATION": random.choice([1, 2, 3, 4]),
        "MARRIAGE": random.choice([1, 2, 3]),
        "AGE": random.randint(21, 79),
        "PAY_0": random.choice([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        "PAY_2": random.choice([-1, 0, 1, 2, 3]),
        "PAY_3": random.choice([-1, 0, 1, 2, 3]),
        "PAY_4": random.choice([-1, 0, 1, 2, 3]),
        "PAY_5": random.choice([-1, 0, 1, 2, 3]),
        "PAY_6": random.choice([-1, 0, 1, 2, 3]),
        "BILL_AMT1": random.uniform(0, 300000),
        "BILL_AMT2": random.uniform(0, 300000),
        "BILL_AMT3": random.uniform(0, 300000),
        "BILL_AMT4": random.uniform(0, 300000),
        "BILL_AMT5": random.uniform(0, 300000),
        "BILL_AMT6": random.uniform(0, 300000),
        "PAY_AMT1": random.uniform(0, 50000),
        "PAY_AMT2": random.uniform(0, 50000),
        "PAY_AMT3": random.uniform(0, 50000),
        "PAY_AMT4": random.uniform(0, 50000),
        "PAY_AMT5": random.uniform(0, 50000),
        "PAY_AMT6": random.uniform(0, 50000),
    }

    @task(1)
    def predict(self):
        """Отправить запрос на предсказание"""
        # Генерируем случайный запрос для каждого пользователя
        request_data = {
            "LIMIT_BAL": random.uniform(10000, 500000),
            "SEX": random.choice([1, 2]),
            "EDUCATION": random.choice([1, 2, 3, 4]),
            "MARRIAGE": random.choice([1, 2, 3]),
            "AGE": random.randint(21, 79),
            "PAY_0": random.choice([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            "PAY_2": random.choice([-1, 0, 1, 2, 3]),
            "PAY_3": random.choice([-1, 0, 1, 2, 3]),
            "PAY_4": random.choice([-1, 0, 1, 2, 3]),
            "PAY_5": random.choice([-1, 0, 1, 2, 3]),
            "PAY_6": random.choice([-1, 0, 1, 2, 3]),
            "BILL_AMT1": random.uniform(0, 300000),
            "BILL_AMT2": random.uniform(0, 300000),
            "BILL_AMT3": random.uniform(0, 300000),
            "BILL_AMT4": random.uniform(0, 300000),
            "BILL_AMT5": random.uniform(0, 300000),
            "BILL_AMT6": random.uniform(0, 300000),
            "PAY_AMT1": random.uniform(0, 50000),
            "PAY_AMT2": random.uniform(0, 50000),
            "PAY_AMT3": random.uniform(0, 50000),
            "PAY_AMT4": random.uniform(0, 50000),
            "PAY_AMT5": random.uniform(0, 50000),
            "PAY_AMT6": random.uniform(0, 50000),
        }

        self.client.post(
            "/predict",
            json=request_data,
            name="/predict",
        )

    @task(1)
    def predict_nn(self):
        """Отправить запрос на ONNX предсказание"""
        # Генерируем случайный запрос для каждого пользователя
        request_data = {
            "LIMIT_BAL": random.uniform(10000, 500000),
            "SEX": random.choice([1, 2]),
            "EDUCATION": random.choice([1, 2, 3, 4]),
            "MARRIAGE": random.choice([1, 2, 3]),
            "AGE": random.randint(21, 79),
            "PAY_0": random.choice([-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
            "PAY_2": random.choice([-1, 0, 1, 2, 3]),
            "PAY_3": random.choice([-1, 0, 1, 2, 3]),
            "PAY_4": random.choice([-1, 0, 1, 2, 3]),
            "PAY_5": random.choice([-1, 0, 1, 2, 3]),
            "PAY_6": random.choice([-1, 0, 1, 2, 3]),
            "BILL_AMT1": random.uniform(0, 300000),
            "BILL_AMT2": random.uniform(0, 300000),
            "BILL_AMT3": random.uniform(0, 300000),
            "BILL_AMT4": random.uniform(0, 300000),
            "BILL_AMT5": random.uniform(0, 300000),
            "BILL_AMT6": random.uniform(0, 300000),
            "PAY_AMT1": random.uniform(0, 50000),
            "PAY_AMT2": random.uniform(0, 50000),
            "PAY_AMT3": random.uniform(0, 50000),
            "PAY_AMT4": random.uniform(0, 50000),
            "PAY_AMT5": random.uniform(0, 50000),
            "PAY_AMT6": random.uniform(0, 50000),
        }

        self.client.post(
            "/predict-nn",
            json=request_data,
            name="/predict-nn",
        )

    @task(1)
    def healthcheck(self):
        """Проверка здоровья API"""
        self.client.get("/healthcheck", name="/healthcheck")
