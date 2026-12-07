from src.api import cache


# Простая заглушка Redis в памяти для тестов
class FakeRedis:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def setex(self, key, ttl, value):
        self.store[key] = value.encode() if isinstance(value, str) else value


class TestCache:
    ## Тесты Redis-кеша предсказаний (этап 7.3)

    def test_make_key_deterministic(self, valid_client):
        ## Тест: одинаковый вход даёт одинаковый ключ
        k1 = cache.make_key("predict", "v1", valid_client)
        k2 = cache.make_key("predict", "v1", valid_client)
        assert k1 == k2

    def test_make_key_depends_on_version(self, valid_client):
        ## Тест: разные версии модели дают разные ключи
        k1 = cache.make_key("predict", "v1", valid_client)
        k2 = cache.make_key("predict", "v2", valid_client)
        assert k1 != k2

    def test_make_key_depends_on_payload(self, valid_client):
        ## Тест: разный вход даёт разные ключи
        other = dict(valid_client, AGE=99)
        k1 = cache.make_key("predict", "v1", valid_client)
        k2 = cache.make_key("predict", "v1", other)
        assert k1 != k2

    def test_get_set_roundtrip(self, monkeypatch, valid_client):
        ## Тест: записанное в кеш значение читается обратно
        monkeypatch.setattr(cache, "_redis", FakeRedis())
        key = cache.make_key("predict", "v1", valid_client)
        value = {"default": 0, "probability": 0.12, "model_version": "v1"}
        cache.set(key, value)
        assert cache.get(key) == value

    def test_get_miss_returns_none(self, monkeypatch, valid_client):
        ## Тест: при промахе возвращается None
        monkeypatch.setattr(cache, "_redis", FakeRedis())
        key = cache.make_key("predict", "v1", valid_client)
        assert cache.get(key) is None

    def test_disabled_cache_is_noop(self, monkeypatch, valid_client):
        ## Тест: при отключённом Redis get возвращает None, set не падает
        monkeypatch.setattr(cache, "_redis", None)
        key = cache.make_key("predict", "v1", valid_client)
        cache.set(key, {"default": 1})
        assert cache.get(key) is None
