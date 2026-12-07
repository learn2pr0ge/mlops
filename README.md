# Система кредитного скоринга — промышленное развёртывание (MLOps)

Модель предсказывает дефолт клиента по датасету UCI Credit Card (23 признака, ~22% дефолтов).
Учебный скоринг превращён в промышленную систему с полным MLOps-циклом: нейросеть → ONNX и
квантование → Terraform → Docker/Kubernetes → CI/CD → мониторинг → дрифт и версии моделей →
автопереобучение через Airflow.

Схема архитектуры и обоснование решений — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Стек и версии

| Инструмент | Версия | Для чего |
|------------|--------|----------|
| Python | 3.13 | основной язык |
| PyTorch | 2.15 | нейросеть (MLP) |
| ONNX / onnxruntime | 1.23 / 1.32 | конвертация и инференс |
| scikit-learn | 1.9 | классические модели, препроцессинг |
| MLflow | 3.17 | трекинг экспериментов и Registry |
| DVC | 3.67 | версионирование данных и моделей |
| FastAPI / uvicorn | 0.143 / 0.54 | API предсказаний |
| Evidently | 0.7 | отчёты о дрейфе данных |
| Airflow | 3.0 | оркестрация переобучения |
| Docker, minikube, Terraform | — | контейнеры, k8s, инфраструктура |

Полный список зависимостей — в `requirements.txt`.

## Структура проекта

```
credit-card-clients/
├── src/
│   ├── run_pipeline.py              # полный пайплайн (данные + обучение)
│   ├── data/                        # загрузка, очистка, валидация данных
│   ├── features/build_features.py   # фичеринг
│   ├── models/                      # обучение, ONNX, квантование, дрифт, Registry
│   │   ├── nn.py                    # нейросеть PyTorch
│   │   ├── onnx_conversion.py       # экспорт в ONNX
│   │   ├── validate_onnx.py         # валидация конвертации
│   │   ├── quantize_model.py        # квантование INT8
│   │   ├── evidently_report.py      # отчёт о дрейфе данных
│   │   ├── concept_drift.py         # падение качества при дрейфе
│   │   ├── register_models.py       # регистрация версий в MLflow Registry
│   │   └── validate_candidate.py    # автотест модели-кандидата
│   ├── api/                         # FastAPI
│   │   ├── api_model.py             # эндпоинты /predict, /predict-nn
│   │   ├── metrics.py               # метрики Prometheus
│   │   ├── cache.py                 # Redis-кеш предсказаний
│   │   ├── logging_setup.py         # JSON-логи для Loki
│   │   └── detect_drift.py          # детекция дрифта (KS, хи-квадрат)
│   └── airflow/dags/                # DAG переобучения
├── frontend/                        # HTML-форма за nginx
├── k8s/                             # манифесты Kubernetes (API, frontend, HPA, redis, мониторинг)
├── infrastructure/                  # Terraform для Yandex Cloud (на бумаге)
├── monitoring/                      # дашборды Grafana, helm-values Prometheus/Loki
├── deployment/airflow/              # образ и docker-compose для Airflow
├── docs/                            # ARCHITECTURE.md, RUNBOOK.md, BENCHMARK в корне
├── Dockerfile                       # образ API (multi-stage: builder + dvc + runtime)
├── docker-compose.yml               # локальный стек: API + Frontend + Redis
├── dvc.yaml                         # DVC pipeline
└── Makefile                         # команды проекта
```

## Быстрый старт

Клонирование и установка зависимостей:

```bash
git clone https://github.com/learn2pr0ge/mlops
cd credit-card-clients
python -m venv csm_venv
source csm_venv/bin/activate
pip install -r requirements.txt
```

Полный пайплайн подготовки данных и обучения, затем запуск API:

```bash
make prepare                 # make_dataset -> build_features -> validation -> train
make serve                   # API на http://localhost:8000
```

Локальный стек в Docker (API + Frontend + Redis):

```bash
make docker-compose-up       # API :8000, Frontend :8080
make docker-compose-down
```

Запуск одной командой (Linux, скрипт сам ставит зависимости и тянет готовую модель):

```bash
./start.sh                   # API на http://localhost
```

## Запуск компонентов

### Данные и модели

```bash
make data            # скачать датасет в data/raw
make prepare         # подготовка данных + обучение sklearn-моделей
make train-nn        # обучение нейросети PyTorch
make onnx            # экспорт нейросети в ONNX
make validate-onnx   # сверка выходов PyTorch и ONNX
make quantize        # квантование INT8
make benchmark       # бенчмарк latency / throughput
dvc repro            # прогнать весь DVC pipeline
```

### API

```bash
make serve           # локально через uvicorn
make docker-build    # собрать образ
make docker-run      # запустить контейнер
```

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict-nn \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
    "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
    "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
    "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
  }'
```

Ответ:

```json
{
  "default": 0,
  "probability": 0.3086,
  "model_version": "nn-int8-challenger"
}
```

Эндпоинты:

| Эндпоинт | Метод | Описание |
|----------|-------|----------|
| `/predict` | POST | классическая sklearn-модель (с фичерингом) |
| `/predict-nn` | POST | ONNX-нейросеть, A/B двух версий (champion FP32 / challenger INT8) |
| `/healthcheck` | GET | проверка здоровья |
| `/metrics` | GET | метрики Prometheus |
| `/docs` | GET | Swagger UI |

Ответы кешируются в Redis (`REDIS_URL`); без Redis кеш отключается, API работает.

### Kubernetes (minikube)

```bash
minikube addons enable ingress
minikube addons enable metrics-server
make docker-build && make docker-build-frontend
minikube image load credit-scoring-api:latest
minikube image load credit-scoring-frontend:latest
kubectl apply -f k8s/
kubectl get pods,svc,ingress,hpa -n credit-scoring
```

HPA масштабирует API с 2 до 5 реплик по CPU (порог 70%). Доступ через Ingress —
`minikube tunnel` в отдельном терминале, затем запрос с basic-auth к `credit-scoring.local`.

### Terraform (проверка без облака)

`terraform apply` не выполняется — проект разворачивается в minikube. Код проверяется
`fmt` и `validate` без облака. Команды для реального развёртывания — в `infrastructure/README.md`.

```bash
make tf-check
```

### Мониторинг

Prometheus + Grafana (`kube-prometheus-stack`), Loki для логов, PrometheusRule с алертами.
Метрики приложения отдаются на `/metrics`, дашборд — в `monitoring/dashboards/`,
реакция на алерты — в `docs/RUNBOOK.md`.

```bash
make loki-up         # Loki + Promtail
# установка kube-prometheus-stack и дашборда — см. docs/ARCHITECTURE.md
```

### Переобучение (Airflow)

DAG `credit_scoring_retraining` (`src/airflow/dags/`) выполняет цепочку
`check_drift → retrain → validate → deploy`:

- `check_drift` — продолжает только при дрейфе данных (или `conf={"force": true}`);
- `retrain` — переобучение NN → ONNX → INT8 в папку `models/candidate`;
- `validate` — автотест кандидата (`make validate-candidate`): сверка ONNX, ROC-AUC не хуже
  champion, latency;
- `deploy` — регистрация версии в MLflow Registry.

```bash
make airflow-up      # UI на http://localhost:8081, логин admin
make airflow-logs | grep "Password for user 'admin'"   # пароль
make airflow-down
```

![Граф DAG переобучения в Airflow](./screen_airflow-dag.png)

## Результаты моделей

ROC-AUC на тестовой выборке (детали и бенчмарки latency — в `BENCHMARK.md`):

| Модель | ROC-AUC |
|--------|---------|
| Gradient Boosting (sklearn, прод `/predict`) | 0.7814 |
| Нейросеть FP32 (ONNX, champion) | 0.7678 |
| Нейросеть INT8 (ONNX, challenger) | 0.7626 |

Квантование INT8 сжимает модель на ~35% при потере ROC-AUC 0.005 — рекомендуется для продакшена.
Нейросеть ловит больше реальных дефолтов (выше recall), что важно для скоринга.

## Разработка и тесты

```bash
make test            # pytest
make test-cov        # с покрытием
make lint            # flake8, isort, black
make format          # isort + black
make security        # bandit, pip-audit, checkov
```

## MLflow и DVC

```bash
mlflow ui            # UI на http://localhost:5000
dvc repro            # прогнать пайплайн
dvc status           # статус данных и моделей
```

## Требования

- Python 3.13, зависимости из `requirements.txt` (`make requirements`)
- Docker — для контейнеров и локального стека
- minikube — для Kubernetes

## Лицензия

MIT, см. [LICENSE](LICENSE).
