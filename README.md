# Система кредитного скоринга - промышленное развёртывание (MLOps)

Итоговый проект трека «Автоматизация процессов доставки и развёртывания ML-моделей».
Модель предсказывает дефолт клиента (вернёт кредит или нет) по датасету UCI Credit Card
(23 признака, ~22% дефолтов). Учебный скоринг из прошлого курса превращён в промышленную
систему с полным MLOps-циклом:

```
нейросеть -- ONNX и квантование -- Terraform -- Docker/Kubernetes -- CI/CD --
мониторинг -- дрифт и версии моделей -- автопереобучение (Airflow)
```

Схема архитектуры и обоснование решений - в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md),
реакция на алерты - в [docs/RUNBOOK.md](docs/RUNBOOK.md), бенчмарки - в [BENCHMARK.md](BENCHMARK.md).

## Содержание

- [Стек и версии](#стек-и-версии)
- [Структура проекта](#структура-проекта)
- [Быстрый старт](#быстрый-старт)
- [Общая проверка](#общая-проверка)
- [Этап 1. Подготовка модели](#этап-1-подготовка-модели)
- [Этап 2. Terraform (Yandex Cloud, на бумаге)](#этап-2-terraform-yandex-cloud-на-бумаге)
- [Этап 3. Контейнеризация и Kubernetes](#этап-3-контейнеризация-и-kubernetes)
- [Этап 4. CI/CD](#этап-4-cicd)
- [Этап 5. Мониторинг](#этап-5-мониторинг)
- [Этап 6. Дрифт и версии моделей](#этап-6-дрифт-и-версии-моделей)
- [Этап 7. Переобучение (Airflow)](#этап-7-переобучение-airflow)
- [Этап 8. Документация](#этап-8-документация)
- [API (FastAPI)](#api-fastapi)
- [Результаты моделей](#результаты-моделей)
- [Разработка и тесты](#разработка-и-тесты)

## Стек и версии

| Инструмент | Версия | Для чего |
|------------|--------|----------|
| Python | 3.13 | основной язык |
| PyTorch | 2.15 | нейросеть (MLP) |
| ONNX / onnxruntime | 1.23 / 1.32 | конвертация и инференс |
| scikit-learn | 1.9 | классические модели, препроцессинг |
| CatBoost / XGBoost | 1.2 / 3.4 | бустинги в сравнении моделей |
| MLflow | 3.17 | трекинг экспериментов и Registry |
| DVC | 3.67 | версионирование данных и моделей |
| Great Expectations | 1.24 | валидация данных |
| FastAPI / uvicorn | 0.143 / 0.54 | API предсказаний |
| Evidently | 0.7 | отчёты о дрейфе данных |
| Redis | 7 | кеш предсказаний |
| Airflow | 3.0 | оркестрация переобучения |
| Docker, minikube, Terraform | — | контейнеры, k8s, инфраструктура (YC) |

Полный список зависимостей с версиями — в `requirements.txt` (и урезанные
`requirements-api.txt`, `requirements-data.txt`, `requirements-dev.txt` для разных задач).

## Структура проекта

```
credit-card-clients/
├── src/
│   ├── run_pipeline.py              # полный пайплайн (данные + обучение)
│   ├── data/
│   │   ├── make_dataset.py          # загрузка и очистка данных
│   │   └── validation.py            # валидация через Great Expectations
│   ├── features/build_features.py   # фичеринг (новые признаки)
│   ├── models/
│   │   ├── pipeline.py              # sklearn pipeline (препроцессинг + модель)
│   │   ├── train.py                 # обучение sklearn-моделей, MLflow, выбор лучшей
│   │   ├── nn.py                    # нейросеть PyTorch (этап 1.1)
│   │   ├── onnx_conversion.py       # экспорт в ONNX (этап 1.2)
│   │   ├── validate_onnx.py         # валидация конвертации (этап 1.3)
│   │   ├── quantize_model.py        # квантование INT8 (этап 1.4)
│   │   ├── compare_quantization.py  # сравнение FP32 vs INT8
│   │   ├── benchmark.py             # бенчмарк latency/throughput (этап 1.5)
│   │   ├── evidently_report.py      # data drift через Evidently (этап 6.1)
│   │   ├── concept_drift.py         # падение качества при сдвиге (этап 6.2)
│   │   ├── register_models.py       # регистрация версий в MLflow Registry (этап 6.3)
│   │   └── validate_candidate.py    # автотест модели-кандидата (этап 7.3)
│   ├── api/
│   │   ├── api_model.py             # FastAPI: /predict, /predict-nn, /metrics
│   │   ├── metrics.py               # метрики Prometheus (этап 5.1)
│   │   ├── cache.py                 # Redis-кеш предсказаний (этап 7.3)
│   │   ├── logging_setup.py         # JSON-логи для Loki (этап 5.3)
│   │   ├── detect_drift.py          # детекция дрифта (KS, хи-квадрат)
│   │   ├── locust_load_test.py      # Locust-сценарий нагрузки
│   │   └── run_cpu_benchmark.sh     # прогон API в Docker с лимитами CPU
│   └── airflow/dags/
│       └── credit_scoring_dag.py    # DAG переобучения (этап 7)
├── frontend/                        # HTML-форма за nginx (этап 3.2)
├── k8s/                             # манифесты Kubernetes (API, frontend, HPA, redis, мониторинг)
├── infrastructure/                  # Terraform для Yandex Cloud (на бумаге, этап 2)
├── monitoring/                      # дашборды Grafana, helm-values Prometheus/Loki, отчёты дрифта
├── deployment/airflow/              # образ и docker-compose для Airflow
├── docs/                            # ARCHITECTURE.md, RUNBOOK.md
├── .github/workflows/               # ci-cd.yml, deploy-staging.yml, canary-release.yml
├── Dockerfile                       # образ API (multi-stage: builder + dvc + runtime)
├── docker-compose.yml               # локальный стек: API + Redis + Frontend
├── dvc.yaml                         # DVC pipeline (prepare, train, train_nn, export_onnx, validate_onnx, quantize)
├── Makefile                         # команды проекта
├── BENCHMARK.md                     # отчёт этапа 1 (latency, throughput, --cpus)
└── requirements*.txt                # зависимости (полные + урезанные для CI)
```

## Быстрый старт

Три способа поднять проект.

### A. Одной командой (Linux)

Скрипт сам ставит зависимости, тянет готовую модель с GitHub Releases и запускает контейнер.

```bash
git clone https://github.com/learn2pr0ge/mlops
cd mlops
chmod +x start.sh
./start.sh
# API на http://localhost (порт 80 проброшен на 8000 контейнера)


```

Пример запроса:

```
curl -X POST http://localhost:80/predict-nn -H "Content-Type: application/json" -d '{ 
  "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
  "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
  "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
  "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
  "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
}'
 
```


### B. Локально в venv

```bash
git clone https://github.com/learn2pr0ge/mlops
cd mlops
python -m venv csm_venv
source csm_venv/bin/activate
pip install -r requirements.txt

make prepare                 # make_dataset -> build_features -> validation -> train
make serve                   # API на http://localhost:8000 (Swagger: /docs)
```

Пример запроса:

```
curl -X POST http://localhost:8000/predict-nn -H "Content-Type: application/json" -d '{ 
  "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
  "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
  "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
  "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
  "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
}'
```

### C. Локальный стек в Docker (API + Redis + Frontend)

```bash
make docker-build && make docker-build-frontend
make docker-compose-up       # API :8000, Frontend :8080, Redis :6379
curl http://localhost:8000/healthcheck
make docker-compose-down
```

## Общая проверка

Команды, которые проверяют, что проект не сломан:

```bash
make test        # pytest (юнит- и интеграционные тесты)
make test-cov    # pytest с покрытием (отчёт в htmlcov/)
make lint        # flake8, isort, black
dvc repro        # весь пайплайн данных + обучения по стадиям dvc.yaml
dvc status       # статус данных и моделей
```

---

## Этап 1. Подготовка модели

Цель — подготовить нейросеть и оптимизировать её для продакшена: обучить PyTorch MLP,
конвертировать в ONNX, проверить корректность конвертации, квантовать в INT8 и замерить
latency/throughput на разных конфигурациях CPU.

### 1.1 Нейросеть

`src/models/nn.py` — MLP 23-64-32-16-1 (Linear + BatchNorm + ReLU + Dropout 0.3 в каждом
блоке). Учится на сырых 23 признаках из `data/raw/credit-scoring-model-cleaned.csv`
(без фичеринга), лосс `BCEWithLogitsLoss(pos_weight)` учитывает дисбаланс классов.
Разбивка train/test (test_size=0.2, stratify), `StandardScaler` обучается только на train.
Метрики логируются в MLflow (эксперимент `credit-scoring-nn`), веса в `models/model.pt`,
scaler в `models/scaler.pkl` (оба под DVC).


### 1.2 Экспорт в ONNX

`src/models/onnx_conversion.py`: обёртка `ExportWrapper` вшивает нормализацию
`(x - mean) / scale` и `sigmoid` прямо в граф, поэтому ONNX-модель принимает **сырые
23 признака** и сразу отдаёт вероятность scaler не нужно тащить отдельно в API.
Экспорт с динамическим батчем (`dynamic_axes` по оси 0), `opset_version=17`, проверка
через `onnx.checker.check_model`.

### 1.3 Валидация конвертации

`src/models/validate_onnx.py` сверяет выходы PyTorch и ONNX на одной test-выборке:
граф корректен, выходы совпадают (`assert_allclose`, rtol=1e-4, atol=1e-5), ROC-AUC
совпадает (разница < 1e-4), решения по порогу 0.5 совпадают (> 0.999). Падает при
расхождении больше допуска.

### 1.4 Квантование INT8

`src/models/quantize_model.py` - `quantize_dynamic(QInt8)` в `models/model_quantized.onnx`.
Сравнение FP32 vs INT8 (размер/latency/ROC-AUC/совпадение решений) - в
`src/models/compare_quantization.py`. Размер сжимается на ~34.8% при потере ROC-AUC ~0.005.

### 1.5 Бенчмарк и нагрузочный тест

`src/models/benchmark.py` - замер latency/throughput для батчей; `src/api/locust_load_test.py`
+ `src/api/run_cpu_benchmark.sh` - Locust против API в Docker с лимитами `--cpus 1/2/4`.

Реальные замеры в Docker (100 пользователей, 60 сек на конфигурацию):

| CPU limit | RPS | p50 (мс) | p95 (мс) | Ошибок |
|-----------|-----|----------|----------|--------|
| 1 | 38.3 | 2500 | 3200 | 0% |
| 2 | 31.1 | 3200 | 4200 | 0% |
| 4 | 30.4 | 3100 | 4100 | 0% |

RPS не растёт с числом ядер: uvicorn работает с одним воркером, лишние ядра не используются.
Вывод — масштабируемся горизонтально репликами и HPA по CPU (этап 3.4), а не ядрами одному
поду; GPU для MLP на 23 признака не нужен (узкое место - обработка HTTP, а не вычисления).
Отдельный микробенч чистого инференса (`make benchmark`) носит ориентировочный характер —
полные цифры и методика в `BENCHMARK.md`.

### Запуск и проверка

```bash
make train-nn              # обучить NN, ROC-AUC в stdout + MLflow
make onnx                  # экспорт в ONNX (печатает ONNX export OK)
make validate-onnx         # сверка PyTorch vs ONNX (падает при расхождении)
make quantize              # INT8 -> models/model_quantized.onnx
make compare-quantization  # таблица FP32 vs INT8 (размер/latency/ROC-AUC)
make benchmark             # ориентировочный бенчмарк инференса
make bench-cpu             # Locust в Docker с --cpus 1/2/4 (реальные RPS, см. таблицу)
make test                  # в т.ч. tests/test_onnx.py, test_validate_onnx.py, test_quantization.py
```

---

## Этап 2. Terraform (Yandex Cloud)

Инфраструктура описана кодом в `infrastructure/`, но **`terraform apply` не выполнялся** —
проект разворачивается локально в minikube, облако не поднимаем. Код проверяется без облака:
`terraform fmt -check` и `terraform validate` во всех модулях и окружениях.

Структура — 4 модуля и 2 окружения:

```text
infrastructure/
├── modules/
│   ├── network/      # VPC, подсети по зонам, security groups
│   ├── kubernetes/   # Managed k8s, CPU и GPU node groups, SA, KMS
│   ├── storage/      # бакеты dvc/mlflow, Container Registry
│   └── monitoring/   # kube-prometheus-stack через helm
├── environments/
│   ├── staging/      # 1 зона, зональный мастер, прерываемые ноды
│   └── production/   # 3 зоны, региональный мастер
└── scripts/          # bootstrap (бакет для tfstate) + check (fmt + validate)
```

Что сделано: модульная структура; Managed Kubernetes с `network_policy_provider = CALICO`;
региональный мастер для production (3 зоны) через `dynamic master_location`; node groups CPU
и GPU одним ресурсом; security groups (доступ к API мастера только с белых IP, NodePort, SSH);
KMS-шифрование секретов k8s; отдельные сервисные аккаунты с узкими ролями; remote state в
Object Storage (backend `s3`, разный ключ для staging/production). Бакет под tfstate создаётся
отдельно скриптом `scripts/bootstrap.sh` (иначе «курица и яйцо»: state негде хранить до apply).

Как это запускалось бы на реальном облаке (bootstrap, ключи, `init/plan/apply`) — в
`infrastructure/README.md`.

### Запуск и проверка

```bash
make tf-check          # terraform fmt -check + validate во всех модулях и окружениях
# apply не выполняется — см. infrastructure/README.md
```

---

## Этап 3. Контейнеризация и Kubernetes

### 3.1 Docker-образ API (multi-stage)

`Dockerfile` из 3 стадий:

1. `builder` - ставит зависимости API из `requirements-api.txt` в venv `/opt/venv`;
2. `dvc` - тянет модели и `X_train.csv` через `dvc pull` (версии из `dvc.lock`);
3. `runtime` - финальный образ: venv, модели и `src/`, запуск от non-root `app` (uid 10001),
   `HEALTHCHECK` на `/healthcheck` через urllib (без curl).

Разделение зависимостей (API-набор вместо полного с torch) сильно уменьшает образ.

### 3.2 Frontend

`frontend/`: HTML-форма на 23 признака (`index.html`, работает через `fetch`), nginx
(`nginx:1.27-alpine`). nginx отдаёт статику по `/` и проксирует `/api/` на сервис API
(`frontend/nginx.conf` → `proxy_pass http://credit-scoring-api:8000/`).

### 3.3 Манифесты Kubernetes

| Файл | Что делает |
|------|-----------|
| `namespace.yaml` | namespace `credit-scoring` |
| `api-deployment.yaml` | Deployment API (2 реплики, RollingUpdate, readiness/liveness на `/healthcheck`) |
| `api-service.yaml` | ClusterIP Service API (порт 8000) |
| `api-configmap.yaml` | переменные окружения для uvicorn |
| `frontend.yaml` | Deployment и Service frontend (порт 80) |
| `redis.yaml` | Deployment и Service Redis (кеш предсказаний) |
| `ingress.yaml` | Ingress с basic-auth, маршрут `/` на frontend |
| `api-hpa.yaml` | HorizontalPodAutoscaler (2–5 реплик, 70% CPU) |
| `monitoring-*.yaml` | ServiceMonitor, blackbox-проба, алерты (этап 5) |

Про маршрутизацию: Ingress публикует один путь `/` на frontend-сервис с basic-auth.
Запросы к API идут **через nginx внутри frontend-пода** — он проксирует `/api/` на
`credit-scoring-api:8000` (см. `frontend/nginx.conf`). Отдельного пути `/api` на самом
Ingress нет. Secret `basic-auth` в git не хранится — создаётся вручную командой ниже.

### 3.4 Масштабирование (HPA)

HPA масштабирует API с 2 до 5 реплик по CPU (порог 70%). Требует `metrics-server`.
Под нагрузкой от Locust число реплик растёт.

### Запуск и проверка

Локально (Docker Compose):

```bash
make docker-build && make docker-build-frontend
make docker-compose-up
curl http://localhost:8000/healthcheck      # {"status":"ok"}
# Frontend: http://localhost:8080
make docker-compose-down
```

В minikube:

```bash
# 1. addons
minikube start
minikube addons enable ingress
minikube addons enable metrics-server

# 2. образы в кластер
make docker-build && make docker-build-frontend
minikube image load credit-scoring-api:latest
minikube image load credit-scoring-frontend:latest

# 3. basic-auth secret (логин admin, пароль задаёте сами)
htpasswd -c auth admin
kubectl create namespace credit-scoring --dry-run=client -o yaml | kubectl apply -f -
kubectl create secret generic basic-auth --from-file=auth -n credit-scoring

# 4. манифесты
kubectl apply -f k8s/
kubectl get pods,svc,ingress,hpa -n credit-scoring

# 5. доступ через Ingress (minikube tunnel в отдельном терминале)
echo "$(minikube ip) credit-scoring.local" | sudo tee -a /etc/hosts
minikube tunnel
curl -u admin:<пароль> http://credit-scoring.local/            # форма
curl -u admin:<пароль> http://credit-scoring.local/api/healthcheck

# 6. HPA под нагрузкой — в одном терминале следим, в другом грузим
watch -n 2 kubectl get hpa,pods -n credit-scoring
make bench-cpu
```

---

## Этап 4. CI/CD

GitHub Actions, три workflow в `.github/workflows/`:

| Файл | Когда | Что делает |
|------|-------|-----------|
| `ci-cd.yml` | push/PR в main | code-quality (flake8/black/isort) → data-validation (Great Expectations) + security → model-build → test (pytest) → build-docker (+ Trivy, push в GHCR) → deploy-integration (kind + smoke-тест) |
| `deploy-staging.yml` | вручную (`workflow_dispatch`) | kind-кластер, `kubectl apply -f k8s/`, smoke-тест, `kubectl rollout undo` при провале, environment `staging` |
| `canary-release.yml` | по тегам `v*` | демонстрация canary-стратегии (10% → 50% → 100% + авто-rollback) |

Зависимости в CI разделены, чтобы не тянуть torch туда, где он не нужен: `code-quality`
и `security` ставят `requirements-dev.txt`, `data-validation` - `requirements-data.txt`,
полный `requirements.txt` ставят только `model-build` и `test`.

Уточнения по честности:

- **Security-сканы отчётные.** `bandit`, `pip-audit`, `checkov`, Trivy запускаются и дают
  отчёт (Trivy — в GitHub Security через SARIF), но собранный пайплайн не блокируют
  (жёсткого гейта по уязвимостям нет).
- **Canary - демонстрация стратегии.** `canary-release.yml` использует Istio
  (VirtualService/DestinationRule) и боевой кластер по `KUBECONFIG`. В локальном
  minikube/kind проекта Istio не ставится, поэтому workflow показывает схему постепенного
  раскатывания и авто-rollback, но не запускается на этом стенде как есть.

### Запуск и проверка

Локально (то же, что делает CI):

```bash
make security                                # bandit, pip-audit, checkov (отчёт)
make docker-build
make scan-image IMAGE=credit-scoring:latest  # Trivy по образу

make kind-up                                 # локальный kind-кластер
make k8s-deploy                              # собрать образ и развернуть в kind
kubectl port-forward -n credit-scoring svc/credit-scoring-api 8000:8000 &
make smoke-test                              # smoke: /healthcheck + /predict
make kind-down
```

Прогон в GitHub Actions (скриншот зелёного пайплайна):

![CI/CD успешный прогон](./screen_ci-cd.png)

---

## Этап 5. Мониторинг

```mermaid
flowchart LR
    APP["API: /metrics (prometheus_client)"] --> P[Prometheus]
    BB[blackbox: /healthcheck] --> P
    IN[ingress-nginx: RPS, коды, задержка] --> P
    KS[kube-state-metrics, cAdvisor, node-exporter] --> P
    P --> G[Grafana: дашборд Credit Scoring API]
    P --> AM[Alertmanager]
    APP -->|JSON-логи stdout| PT[Promtail] --> L[Loki] --> G
```

| Файл | Что делает |
|---|---|
| `src/api/metrics.py` | метрики приложения: запросы, ошибки, latency, решения модели, вероятности |
| `src/api/logging_setup.py` | JSON-логи в stdout для Loki |
| `k8s/monitoring-servicemonitor.yaml` | ServiceMonitor: Prometheus скрейпит `/metrics` API |
| `k8s/monitoring-probe.yaml` | blackbox-проба `/healthcheck` каждые 30 с |
| `k8s/monitoring-ingress.yaml` | Service и ServiceMonitor метрик ingress-nginx |
| `k8s/monitoring-alerts.yaml` | PrometheusRule: ApiDown, HighErrorRate, HighLatencyP95, PredictionShift, ApiPodRestarting, ApiHighMemory |
| `monitoring/dashboards/credit-scoring-api.json` | дашборд Grafana (инфра + панели модели) |
| `monitoring/values-local.yaml` | helm-values kube-prometheus-stack для minikube |
| `monitoring/values-loki.yaml` | helm-values Loki + Promtail |
| `docs/RUNBOOK.md` | что делать при каждом алерте |

Метрики приложения (`scoring_requests_total`, `scoring_errors_total`,
`scoring_latency_seconds`, `scoring_predictions_total`, `scoring_probability`) отдаются на
`/metrics` через `prometheus_client`. На дашборде есть панели модели: доля решений «дефолт»
и распределение вероятностей. Логи - JSON в stdout (без персональных данных клиента),
Promtail собирает их в Loki, смотрятся в Grafana рядом с метриками.

Метрики считаются в рамках одного процесса uvicorn (один воркер на под) — при масштабировании
агрегация идёт на уровне Prometheus по всем подам.

### Запуск и проверка

Метрики приложения локально:

```bash
make serve
curl http://localhost:8000/metrics      # строки scoring_*
```

Стек мониторинга в minikube:

```bash
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm repo update
helm upgrade --install monitoring prometheus-community/kube-prometheus-stack \
  --version 94.5.0 \
  -n monitoring --create-namespace \
  -f infrastructure/modules/monitoring/values.yaml \
  -f monitoring/values-local.yaml \
  --set grafana.adminPassword=admin123

kubectl apply -f k8s/monitoring-probe.yaml -f k8s/monitoring-ingress.yaml \
  -f k8s/monitoring-servicemonitor.yaml -f k8s/monitoring-alerts.yaml

make loki-up                            # Loki + Promtail (datasource Loki: http://loki:3100)

kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80
```

Заходим на http://localhost:3000/

Проверка алерта (роняем API — `ApiDown` переходит в firing, затем resolved):

```bash
kubectl scale deploy/credit-scoring-api -n credit-scoring --replicas=0
# через ~1.5 минуты алерт ApiDown в состоянии firing (Prometheus/Alertmanager)
kubectl scale deploy/credit-scoring-api -n credit-scoring --replicas=2
# probe_success вернулся в 1, алерт resolved
```

---

## Этап 6. Дрифт и версии моделей

### 6.1 Data drift через Evidently

`src/models/evidently_report.py` (Evidently 0.7+, `from evidently import Report`).
Эталон - сырой `data/processed/test.csv` (23 признака); current - тот же test с
синтетическим сдвигом 14 числовых признаков (×1.5 + часть std), категориальные не трогаем.
Строится `Report([DataDriftPreset()])`, сохраняются `monitoring/reports/drift_report.html`
и `drift.json`, печатается доля дрейфующих признаков. На сдвиге стабильно 14/23.

### 6.2 Падение качества при сдвиге

`src/models/concept_drift.py` показывает деградацию качества: ONNX INT8-модель гоняется на
исходных признаках, затем на тех же данных со сдвигом (метки `target` не меняем), метрики
пересчитываются через sklearn:

```
Метрика          До сдвига    После сдвига      Дельта
roc_auc             0.7692          0.7341     -0.0351
recall              0.6172          0.4702     -0.1469
```

ROC-AUC падает (хуже ранжирование), recall падает на 0.15 (модель ловит меньше реальных
дефолтов). Это симуляция сдвига входных данных (covariate shift), демонстрирующая, что
модель устаревает и нужна переобучение (этап 7).

### 6.3 Версии моделей и A/B

Две версии нейросети в MLflow Registry (`src/models/register_models.py`), обслуживаются
одним API:

| Алиас | Модель | Файл | ROC-AUC | Размер |
|-------|--------|------|---------|--------|
| **champion** | FP32 | `models/model.onnx` | 0.7678 | 20.6 КБ |
| **challenger** | INT8 | `models/model_quantized.onnx` | 0.7626 | 13.4 КБ |

В эндпоинте `/predict-nn` загружены обе ONNX-сессии, трафик делится детерминированно по
хешу (`md5`) вектора 23 признаков: один и тот же клиент всегда попадает в одну версию —
так сравнение честное. В ответе есть `model_version` (`nn-fp32-champion` / `nn-int8-challenger`),
метрики размечены лейблом `model_version`. При включённом Redis повторный запрос того же
клиента отдаётся из кеша (с тем же `model_version`).

### Запуск и проверка

```bash
make drift-report      # Evidently: HTML+JSON в monitoring/reports/, печать доли дрифта (14/23)
make concept-drift     # падение ROC-AUC 0.7692 -> 0.7341
make register-models   # champion/challenger в MLflow Registry

# A/B на живом API: версия видна в поле model_version
make serve &
curl -X POST http://localhost:8000/predict-nn -H "Content-Type: application/json" -d '{
  "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
  "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
  "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
  "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
  "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
  "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
}'
make test              # tests/test_evidently.py, test_concept_drift.py, test_api.py
```

---

## Этап 7. Переобучение (Airflow)

DAG `credit_scoring_retraining` (`src/airflow/dags/credit_scoring_dag.py`, синтаксис Airflow 3:
`@dag(schedule=...)`, без `provide_context`). Цепочка:

```
check_drift >> retrain >> validate >> deploy
```

- **check_drift** (`ShortCircuitOperator`) - продолжает, только если доля дрейфующих
  признаков выше порога 0.3 (Evidently из этапа 6.1) или запуск форсирован
  (`conf={"force": true}`). Без дрифта ветка останавливается - переобучение не запускается.
- **retrain** - NN → ONNX → INT8 в отдельную папку `models/candidate` (прод `models/` не трогаем).
- **validate** - автотест кандидата (`validate_candidate.py`): сверка ONNX, ROC-AUC не хуже
  champion, latency.
- **deploy** - регистрация новой версии в MLflow Registry.

Триггеры: по расписанию (`schedule="@weekly"`), по дрифту (ShortCircuit), ручной/webhook
через `conf={"force": true}`.

### Запуск и проверка

```bash
make airflow-up      # поднять Airflow (UI http://localhost:8081, логин admin)
make airflow-logs    # пароль admin виден в логах (grep "Password for user 'admin'")
# в UI включить DAG credit_scoring_retraining и запустить (Trigger DAG)
# форс-запуск без проверки дрифта: Trigger DAG w/ config {"force": true}
make airflow-down
```

![Граф DAG переобучения в Airflow](./screen_airflow-dag.png)

---

## Этап 8. Документация

- `README.md` — этот файл: обзор, запуск и проверка по каждому этапу.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) - схема системы (mermaid) и короткие
  обоснования ключевых решений (почему minikube, ONNX, INT8/CPU, DVC, Loki, Airflow).
- [docs/RUNBOOK.md](docs/RUNBOOK.md) - что делать при каждом алерте мониторинга.
- [BENCHMARK.md](BENCHMARK.md) - полный отчёт этапа 1.5.

### Проверка

```bash

less docs/ARCHITECTURE.md
less docs/RUNBOOK.md
less BENCHMARK.md
```

---

## API (FastAPI)

Приложение в `src/api/api_model.py`. Запуск через `make serve` или в Docker.

| Эндпоинт | Метод | Описание |
|----------|-------|----------|
| `/predict` | POST | классическая sklearn-модель (с фичерингом), `model_version: gb-sklearn` |
| `/predict-nn` | POST | ONNX-нейросеть, A/B champion (FP32) / challenger (INT8) |
| `/healthcheck` | GET | проверка здоровья |
| `/metrics` | GET | метрики Prometheus |
| `/docs` | GET | Swagger UI |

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

Пример ответа (конкретная версия в `model_version` зависит от A/B-хеша входа):

```json
{
  "default": 0,
  "probability": 0.3086,
  "model_version": "nn-int8-challenger"
}
```

Ответы кешируются в Redis (`REDIS_URL`); без Redis кеш отключается, API работает.

## Результаты моделей

ROC-AUC на тестовой выборке (детали и бенчмарки latency — в `BENCHMARK.md`):

| Модель | ROC-AUC |
|--------|---------|
| Gradient Boosting (sklearn, прод `/predict`) | 0.7814 |
| Нейросеть FP32 (ONNX, champion) | 0.7678 |
| Нейросеть INT8 (ONNX, challenger) | 0.7626 |

Квантование INT8 сжимает модель на ~35% при потере ROC-AUC ~0.005 — рекомендуется для
продакшена. Нейросеть ловит больше реальных дефолтов (выше recall), что важно для скоринга.

## Разработка и тесты

```bash
make test            # pytest
make test-cov        # с покрытием (htmlcov/)
make lint            # flake8, isort, black
make format          # isort + black
make security        # bandit, pip-audit, checkov
mlflow ui            # UI экспериментов на http://localhost:5000
dvc repro            # прогнать весь пайплайн
```

## Требования

- Python 3.13, зависимости из `requirements.txt` (`make requirements`)
- Docker — для контейнеров и локального стека
- minikube — для Kubernetes

## Лицензия

MIT, см. [LICENSE](LICENSE).
