"""Redis-кеш предсказаний (этап 7.3)

Кешируем ответы по хешу признаков. Ключ включает версию модели, поэтому
смена модели автоматически сбрасывает старые значения. Если Redis недоступен,
кеш просто отключается — API продолжает работать.
"""

import hashlib
import json
import logging
import os

logger = logging.getLogger(__name__)

# TTL записи в кеше (секунды)
CACHE_TTL = 3600

# Подключаемся к Redis один раз при импорте; при ошибке кеш отключён
_redis = None
try:
    import redis

    redis_url = os.environ.get("REDIS_URL")
    if redis_url:
        _redis = redis.Redis.from_url(redis_url, socket_connect_timeout=1)
        _redis.ping()
        logger.info("Redis-кеш подключён")
    else:
        logger.info("REDIS_URL не задан, кеш отключён")
except Exception as exc:
    logger.warning(f"Redis недоступен, кеш отключён: {exc}")
    _redis = None


# Ключ кеша: эндпоинт + версия модели + хеш признаков клиента
def make_key(endpoint, model_version, payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True).encode()
    digest = hashlib.sha256(raw).hexdigest()
    return f"score:{endpoint}:{model_version}:{digest}"


# Читаем ответ из кеша (None, если нет или Redis выключен)
def get(key: str):
    if _redis is None:
        return None
    try:
        hit = _redis.get(key)
        return json.loads(hit) if hit is not None else None
    except Exception as exc:
        logger.warning(f"Ошибка чтения кеша: {exc}")
        return None


# Пишем ответ в кеш с TTL
def set(key: str, value: dict):
    if _redis is None:
        return
    try:
        _redis.setex(key, CACHE_TTL, json.dumps(value))
    except Exception as exc:
        logger.warning(f"Ошибка записи в кеш: {exc}")
