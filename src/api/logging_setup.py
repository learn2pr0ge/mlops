"""JSON-логи в stdout для централизованного сбора в Loki (этап 5.3)"""

import json
import logging
import sys


# Формат одной строки лога как JSON: его парсит Loki (| json)
class JsonFormatter(logging.Formatter):
    def format(self, record):
        log = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        # необязательные поля, если их положили через extra
        for field in ["endpoint", "latency_ms", "decision"]:
            if hasattr(record, field):
                log[field] = getattr(record, field)
        return json.dumps(log, ensure_ascii=False)


# Настраивает корневой логгер на вывод JSON в stdout
def setup_logging():
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
