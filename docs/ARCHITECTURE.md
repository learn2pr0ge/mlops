# Архитектура

## Схема системы

```mermaid
flowchart LR
    U[Клиент] --> ING[Ingress nginx]
    ING --> FE[Frontend]
    ING --> API[FastAPI + ONNX Runtime]
    API --> M[Модель ONNX<br/>champion / challenger]
    API --> R[(Redis кеш)]
    API -->|/metrics| PROM[Prometheus]
    API -->|JSON-логи| LOKI[Loki]
    PROM --> GRAF[Grafana]
    LOKI --> GRAF
    PROM --> AM[Alertmanager]

    AF[Airflow DAG] -->|дрифт?| EV[Evidently]
    AF -->|переобучение| M
    AF -->|версии| REG[MLflow Registry]
```

Запрос клиента идёт через Ingress в API, тот прогоняет 23 признака через ONNX-модель
и возвращает `{default, probability, model_version}`. Каждый запрос пишет метрики в
Prometheus и JSON-лог в Loki. Переобучение запускает Airflow: проверяет дрейф через
Evidently, переобучает нейросеть, регистрирует новую версию в MLflow Registry.

## Почему так

- **minikube вместо облака.** Проект учебный, облако платное. Terraform под Yandex Cloud
  написан и проверяется (`fmt`, `validate`), но `apply` не выполняется — весь стенд
  поднимается локально в minikube.
- **ONNX для инференса.** Модель обучается в PyTorch, а в проде запускается через ONNX
  Runtime без тяжёлого torch. Нормализация вшита в граф ONNX, поэтому API принимает сырые
  23 признака и не тащит scaler отдельно.
- **INT8 на CPU.** Квантование сжимает модель на ~35% почти без потери качества. GPU для
  MLP на 23 признака не нужен — узкое место не вычисления, а обработка HTTP, поэтому
  масштабируемся репликами и HPA.
- **DVC для данных и моделей.** Большие файлы данных и моделей не хранятся в git, а
  версионируются через DVC — в git лежат только `.dvc`-файлы и pipeline `dvc.yaml`.
- **Loki для логов.** Приложение пишет структурированные JSON-логи в stdout, Promtail
  собирает их в Loki, смотрятся в Grafana рядом с метриками. Проще, чем ELK.
- **Airflow для переобучения.** Переобучение — это пайплайн из зависимых шагов
  (дрифт → обучение → валидация → деплой). Airflow даёт расписание, запуск по дрифту,
  граф задач и повторные попытки из коробки.
