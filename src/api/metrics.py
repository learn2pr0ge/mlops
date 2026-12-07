"""Метрики приложения для Prometheus (этап 5.1)"""

from prometheus_client import Counter, Histogram

# Счётчик всех запросов по эндпоинту и коду ответа
REQUESTS = Counter("scoring_requests_total", "Запросы к API", ["endpoint", "status"])

# Счётчик ошибок по эндпоинту
ERRORS = Counter("scoring_errors_total", "Ошибки API", ["endpoint"])

# Время ответа по эндпоинту
LATENCY = Histogram("scoring_latency_seconds", "Время ответа", ["endpoint"])

# Решения модели: default / non_default, с версией модели (A/B, этап 6.3)
PREDICTIONS = Counter("scoring_predictions_total", "Решения модели", ["decision", "model_version"])

# Распределение предсказанной вероятности дефолта (бины от 0 до 1), с версией модели
SCORE = Histogram(
    "scoring_probability",
    "Вероятность дефолта",
    ["model_version"],
    buckets=[i / 10 for i in range(11)],
)

# Попадания в Redis-кеш по эндпоинту (этап 7.3)
CACHE_HITS = Counter("scoring_cache_hits_total", "Попадания в кеш", ["endpoint"])
