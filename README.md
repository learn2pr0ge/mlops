# Система кредитного скоринга — промышленное развёртывание (MLOps)

Итоговый проект трека «Автоматизация процессов доставки и развёртывания ML-моделей».
Модель предсказывает дефолт клиента (вернёт кредит или нет) по датасету UCI Credit Card.
Учебный скоринг из прошлого курса превращаем в промышленную систему с полным MLOps-циклом:
нейросеть → ONNX и оптимизация → Terraform → Docker/Kubernetes → CI/CD → мониторинг →
дрифт и версии моделей → автопереобучение.

## Статус проекта

Делаем по этапам, строго по порядку. Галочка — этап сдан (критерий готовности подтвёрждён).

| Этап | Что | Баллы | Статус |
|------|-----|-------|--------|
| 1 | Подготовка модели (NN, ONNX, квантование, бенчмарки) | 5 | готово |
| 2 | Terraform на бумаге (Yandex Cloud) | 7 | готово |
| 3 | Контейнеризация и Kubernetes | 8 | готово |
| 4 | CI/CD | 5 | готово |
| 5 | Мониторинг | 8 | готово |
| 6 | Дрифт и версии моделей | 7 | готово |
| 7 | Переобучение (Airflow) | 5 | запланировано |
| 8 | Документация | 5 | в работе |

Разделы по новым этапам добавляются в README по мере выполнения.

## Стек и версии

| Инструмент | Версия | Для чего |
|------------|--------|----------|
| Python | 3.13 | основной язык |
| PyTorch | 2.15 | нейросеть (MLP) |
| ONNX / onnxruntime | 1.23 / 1.32 | конвертация и инференс |
| scikit-learn | 1.9 | классические модели, препроцессинг |
| CatBoost / XGBoost | 1.2 / 3.4 | бустинги в сравнении моделей |
| MLflow | 3.17 | трекинг экспериментов |
| DVC | 3.67 | версионирование данных и моделей |
| Great Expectations | 1.24 | валидация данных |
| FastAPI / uvicorn | 0.143 / 0.54 | API предсказаний |
| Docker | — | контейнеризация |

Полный список зависимостей с версиями — в `requirements.txt`.

## Архитектура проекта

```
credit-card-clients/
├── .github/
│   └── workflows/
│       └── ci-cd.yml                # CI/CD пайплайн (линтеры, валидация данных, тесты)
├── data/                            # Данные (версионируются DVC, в git не лежат)
│   ├── raw/                         # Сырые данные + очищенный датасет (23 признака + target)
│   ├── expectations/                # Датасет с фичами для проверки Great Expectations
│   └── processed/                   # Финальный датасет + X_train/X_test.csv (дрифт) + test.csv
├── metrics/
│   └── metrics.json                 # Метрики лучшей модели для DVC
├── models/                          # Модели (версионируются DVC, в git только .dvc)
│   ├── model.pkl                    # Лучшая sklearn-модель
│   ├── model.pt                     # Веса нейросети (этап 1.1)
│   ├── scaler.pkl                   # StandardScaler нейросети
│   ├── model.onnx                   # Нейросеть в ONNX (этап 1.2)
│   └── model_quantized.onnx         # Квантованная ONNX (INT8, этап 1.4)
├── notebooks/
│   └── eda.ipynb                    # Разведочный анализ данных (EDA)
├── src/                             # Весь исходный код
│   ├── run_pipeline.py              # Прогоняет полный пайплайн (данные + обучение)
│   ├── data/
│   │   ├── make_dataset.py          # Загрузка и очистка данных
│   │   └── validation.py            # Валидация через Great Expectations
│   ├── features/
│   │   └── build_features.py        # Фичеринг (новые признаки)
│   ├── models/
│   │   ├── pipeline.py              # Sklearn pipeline (препроцессинг + модель)
│   │   ├── train.py                 # Обучение sklearn-моделей, MLflow, выбор лучшей
│   │   ├── nn.py                    # Нейросеть PyTorch (этап 1.1)
│   │   ├── onnx_conversion.py       # Экспорт в ONNX (этап 1.2)
│   │   ├── validate_onnx.py         # Валидация конвертации (этап 1.3)
│   │   ├── quantize_model.py        # Квантование INT8 (этап 1.4)
│   │   ├── compare_quantization.py  # Сравнение FP32 и INT8
│   │   └── benchmark.py             # Бенчмарк latency (этап 1.5)
│   └── api/
│       ├── api_model.py             # FastAPI приложение (endpoints: /predict, /predict-nn)
│       ├── detect_drift.py          # Детекция дрифта (KS-тест, хи-квадрат)
│       ├── locust_load_test.py      # Locust для нагрузочного тестирования
│       └── run_cpu_benchmark.sh     # Docker с лимитами CPU
├── tests/                           # Pytest тесты
│   ├── conftest.py                  # Общие фикстуры
│   ├── test_data.py                 # Тесты обработки данных
│   ├── test_features.py             # Тесты фичеринга
│   ├── test_models.py               # Тесты моделей
│   ├── test_onnx.py                 # Тесты ONNX (экспорт, граф)
│   ├── test_validate_onnx.py        # Тесты валидации конвертации
│   ├── test_quantization.py         # Тесты квантования
│   └── test_api.py                  # Тесты FastAPI эндпоинтов
├── k8s/                             # Kubernetes манифесты
│   ├── namespace.yaml               # Namespace credit-scoring
│   ├── api-deployment.yaml          # Deployment API (2 реплики, RollingUpdate)
│   ├── api-service.yaml             # ClusterIP Service (port 8000)
│   ├── api-configmap.yaml           # ConfigMap для uvicorn
│   ├── frontend.yaml                # Deployment и Service frontend (port 80)
│   ├── ingress.yaml                 # Ingress с basic-auth к frontend и API
│   └── api-hpa.yaml                 # HorizontalPodAutoscaler (2-5 реплик, 70% CPU)
├── frontend/                        # Frontend (HTML + nginx)
│   ├── Dockerfile                   # nginx:1.27-alpine, минималистичный
│   ├── index.html                   # Интерактивная форма (23 признака, fetch)
│   └── nginx.conf                   # Проксирование /api/ к API
├── infrastructure/                  # Terraform для Yandex Cloud
│   ├── modules/
│   │   ├── network/                 # VPC, подсети, security groups
│   │   ├── kubernetes/              # Managed k8s, node groups CPU/GPU, SA, KMS
│   │   ├── storage/                 # Бакеты (DVC, MLflow), Container Registry
│   │   └── monitoring/              # kube-prometheus-stack (helm)
│   ├── environments/
│   │   ├── staging/                 # 1 зона, зональный мастер, прерываемые ноды
│   │   └── production/              # 3 зоны, региональный мастер
│   ├── scripts/
│   │   ├── bootstrap.sh             # Создание бакета для state
│   │   └── check.sh                 # fmt + validate без облака
│   └── README.md                    # Инструкция по запуску (apply на реальном облаке)
├── docs/                            # Документация проекта
│
├── docker-compose.yml               # Полный стек локально (API + Frontend)
├── Dockerfile                       # Образ API (multi-stage: builder + dvc + runtime)
├── Makefile                         # Команды (25+ целей: data, train, serve, docker, k8s, tf)
├── dvc.yaml                         # DVC pipeline (стадии: prepare, train)
├── requirements.txt                 # Полные зависимости (train/test): torch, onnx, mlflow
├── requirements-api.txt             # Зависимости API (Docker runtime)
├── requirements-dev.txt             # Линтеры и security (code-quality, security job)
├── requirements-data.txt            # Валидация данных (data-validation job)
├── pyproject.toml                   # Конфиг проекта (black, isort)
├── setup.cfg                        # Конфиг flake8
├── start.sh                         # Скрипт полного запуска (Linux)
├── BENCHMARK.md                     # Отчёт этапа 1.5 (latency, throughput)
├── LICENSE                          # Лицензия MIT
└── README.md
```

## Как запустить каждый компонент

### Пайплайн данных и обучения

```bash
# Полный пайплайн (подготовка + фичеринг + валидация + обучение)
make prepare

# Или по отдельности
make data        # Загрузка и подготовка
make train       # Обучение sklearn-моделей
```

### Нейросеть и ONNX

```bash
make train-nn              # Обучение PyTorch MLP
make onnx                  # Экспорт в ONNX
make validate-onnx        # Валидация конвертации
make quantize              # Квантование INT8
make compare-quantization  # Сравнение FP32 vs INT8
make benchmark             # Бенчмарк latency/throughput
```

### API сервер

```bash
# Локально (Python)
make serve

# Через Docker
make docker-build
make docker-run

# Полный стек (API + Frontend) через docker-compose
make docker-compose-up
```

### Kubernetes (minikube)

```bash
# Включить необходимые addons
minikube addons enable ingress
minikube addons enable metrics-server

# Собрать образы
make docker-build
make docker-build-frontend

# Загрузить в minikube
minikube image load credit-scoring-api:latest
minikube image load credit-scoring-frontend:latest

# Развернуть все манифесты
kubectl apply -f k8s/

# Проверить статус
kubectl get pods,svc,ingress,hpa -n credit-scoring

# Запустить миникубе туннель (отдельный терминал)
minikube tunnel

# Тестировать через Ingress
curl -u admin:(пароль из письма) http://credit-scoring.local/
```

### Terraform (проверка без облака)

```bash
# Проверить форматирование и валидность
make tf-check

# Развернуть на реальном облаке (bootstrap, init, apply, destroy)
# см. infrastructure/README.md для полных инструкций
```

### Тестирование

```bash
# Все тесты
make test

# С подсчётом покрытия
make test-cov

# Только линтеры
make lint
```

### Разработка

```bash
make format    # Форматирование (isort + black)
make lint      # Проверка линтерами (flake8, isort, black)
make clean     # Очистка кэша и артефактов
```

## Быстрый старт

### Вариант A: Docker через start.sh (Linux, одной командой)

Скрипт сам поставит wget и docker если их нет, скачает датасет и готовую модель `model.pkl`
с GitHub Releases, соберёт и запустит контейнер.

```bash
git clone https://github.com/learn2pr0ge/mlops
cd credit-card-clients
chmod +x start.sh
./start.sh
```

После запуска API доступно на http://localhost (порт 80 проброшен на 8000 контейнера).

### Вариант B: локальное обучение

```bash
git clone https://github.com/learn2pr0ge/mlops
cd credit-card-clients
python -m venv csm_venv
source csm_venv/bin/activate
pip install -r requirements.txt
```

Полный пайплайн подготовки данных и обучения:

```bash
python src/run_pipeline.py
```

Запуск API (из корня проекта):

```bash
python -m uvicorn src.api.api_model:app --port 8000 --reload
```

### Вариант C: через Makefile

```bash
make requirements   # Ставим зависимости
make data           # Скачиваем датасет в data/raw
make prepare        # Полный пайплайн: make_dataset -> build_features -> validation -> train
make train          # Обучение sklearn-моделей отдельно (если данные готовы)
make serve          # Запуск FastAPI локально
```

Docker вручную:

```bash
make docker-build   # Сборка образа
make docker-run     # Запуск контейнера на 8000 порту
```

### Вариант D: DVC pipeline

Прогоняет весь пайплайн (подготовка данных + обучение) по стадиям из `dvc.yaml`.

```bash
dvc repro
dvc status
```

## Пайплайн данных и обучения

Полный пайплайн собран в `src/run_pipeline.py` и идёт по шагам:

1. `src/data/make_dataset.py` — загрузка сырого датасета, очистка (дроп ID, фикс MARRIAGE
   и EDUCATION, переименование PAY_0 в PAY_1 и таргета, нормализация PAY_*).
2. `src/features/build_features.py` — фичеринг: SE_MA, AgeBin, SE_AG, Client_1..6, Avg_exp_1..5.
3. `src/data/validation.py` — валидация через Great Expectations (диапазоны, типы, отсутствие null).
4. `src/models/train.py` — обучение моделей, логирование в MLflow, выбор лучшей.

Обучение в `src/models/train.py`: разбивка train/test (test_size=0.2), sklearn pipeline с
препроцессингом, обучение 5 моделей, GridSearch для Random Forest, логирование в MLflow,
выбор лучшей по ROC-AUC и сохранение `model.pkl` + `metrics.json`.

### Результаты sklearn-моделей

Обучаются и сравниваются 5 моделей. Лучшая по ROC-AUC сохраняется в `models/model.pkl`.

| Модель | ROC-AUC |
|--------|---------|
| Gradient Boosting | **0.7814** |
| Random Forest | 0.7806 |
| CatBoost | 0.7790 |
| XGBoost | 0.7647 |
| Logistic Regression | 0.7500 |

Итоговая лучшая модель — **Gradient Boosting**: accuracy 0.8193, precision 0.6606,
recall 0.3587, f1 0.4650, ROC-AUC 0.7814. ROC-кривая логируется в MLflow как артефакт.

## Этап 1. Подготовка модели

Цель этапа — подготовить нейросеть и оптимизировать её для продакшена: обучить PyTorch MLP,
конвертировать в ONNX, проверить корректность конвертации, квантовать в INT8 и замерить
бенчмарки latency/throughput на разных конфигурациях CPU.

### 1.1 Нейросеть (сделано)

Нейросеть на PyTorch в `src/models/nn.py` — MLP 23→64→32→16→1
(Linear + BatchNorm + ReLU + Dropout 0.3 в каждом блоке). Учится на сырых 23 признаках
из `data/raw/credit-scoring-model-cleaned.csv` (без фичеринга), лосс
`BCEWithLogitsLoss(pos_weight)` учитвает дисбаланс классов (~22% дефолтов).

Запуск:

```bash
make train-nn
# или напрямую
python src/models/nn.py
```

Что делает скрипт:

- разбивка train/test (test_size=0.2, stratify), `StandardScaler` обучается только на train;
- обучение 50 эпох (Adam, lr=1e-2), метрики на test логируются в MLflow
  в отдельный эксперимент `credit-scoring-nn`;
- веса сети сохраняются в `models/model.pt` (state_dict), scaler — в `models/scaler.pkl`;
  оба файла под DVC (в git лежат только `.dvc`-файлы).

Результат на test:

| Метрика | Значение |
|---------|----------|
| accuracy | 0.7475 |
| precision | 0.4490 |
| recall | 0.6240 |
| f1-score | 0.5222 |
| ROC-AUC | **0.7718** |

ROC-AUC нейросети (~0.77) сопоставим с классическими моделями (~0.78). У нейросети выше
recall — она ловит больше реальных дефолтов, что важно для скоринга. Точные числа
метрик меняются от прогона к прогону (обучение NN недетерминировано).

### 1.2 Экспорт в ONNX (сделано)

Экспорт нейросети в ONNX в `src/models/onnx_conversion.py`. Архитектура `Net`
импортируется из `nn.py`, чтобы не дублировать её в двух местах.

Нормализация вшита внутрь ONNX: обёртка `ExportWrapper` делает `(x - mean) / scale`,
прогоняет сеть и применяет `sigmoid`. Поэтому ONNX-модель принимает **сырые 23 признака**
и сразу отдаёт вероятность дефолта — scaler не нужно тащить отдельно в API приложение.

Запуск:

```bash
make onnx
# или напрямую
python src/models/onnx_conversion.py
```

Что делает скрипт:

- загружает веса `models/model.pt` и `models/scaler.pkl`, собирает `ExportWrapper` в `eval()`
  (важно для BatchNorm/Dropout, иначе выход неверный);
- экспортирует в `models/model.onnx` через `torch.onnx.export` с динамическим батчем
  (`dynamic_axes` по оси 0), `opset_version=17`;
- проверяет граф через `onnx.checker.check_model` и печатает `ONNX export OK`.

Используется старый TorchScript-экспортёр (`dynamo=False`): новый (dynamo) в torch 2.15
требует отдельный пакет `onnxscript`, а для простого MLP старый экспортёр надёжнее и не
тянет лишнюю зависимость. Модель `models/model.onnx` под DVC (в git — только `.dvc`-файлы).

Тесты в `tests/test_onnx.py` (запуск `make test` или `pytest tests/test_onnx.py`): модель
строится на лету (рандомные веса `Net` + scaler), экспорт идёт в память. Проверяют
`ExportWrapper` (форма выхода, диапазон `[0, 1]`), корректность графа (`onnx.checker`),
динамический батч и совпадение выходов PyTorch и ONNX.

### 1.3 Валидация конвертации (сделано)

Валидация корректности конвертации в `src/models/validate_onnx.py`: сверяет выходы
PyTorch и ONNX на одной и той же test-выборке. Чтобы сравнение было честным, `nn.py`
при обучении сохраняет сырой test (23 признака + target) в `data/processed/test.csv` —
валидация читает этот же файл.

Запуск:

```bash
make validate-onnx
# или напрямую
python src/models/validate_onnx.py
```

Что проверяет скрипт (падает при любом расхождении больше допуска):

1. граф ONNX корректен (`onnx.checker.check_model`);
2. выходы PyTorch и ONNX совпадают (`np.testing.assert_allclose`, `rtol=1e-4, atol=1e-5`);
3. ROC-AUC до и после конвертации совпадает (разница < 1e-4);
4. решения по порогу 0.5 совпадают (доля совпадений > 0.999).

Пример вывода:

```
Максимальное расхождение PyTorch vs ONNX: 1.19e-07
ROC-AUC PyTorch: 0.7678
ROC-AUC ONNX:    0.7678
Разница ROC-AUC: 0.00e+00
Доля совпадающих решений: 1.0000
ONNX conversion OK
```

Расхождение порядка 1e-7 — это обычная погрешность float32, модель не сломалась.
Тесты в `tests/test_validate_onnx.py` проверяют ту же логику на лету (рандомные веса,
экспорт в памяти): форму выхода `predict_torch`, совпадение выходов и решений PyTorch и ONNX.

### 1.4 Квантование (INT8) (сделано)

Квантование INT8 через `onnxruntime.quantization.quantize_dynamic` сжимает модель и ускоряет инференс.

Запуск:

```bash
make quantize              # Квантование модели -> models/model_quantized.onnx
make compare-quantization  # Сравнение оригинала и квантованной версии
```

Результаты замеров на CPU (батч из 2998 примеров test-выборки, 100 прогонов):

| Метрика | Оригинал | Квантованный | Улучшение |
|---------|----------|--------------|-----------|
| Размер файла (МБ) | 0.0201 | 0.0131 | уменьшен на 34.8% |
| Latency батча (мс) | 2.21 | 1.97 | улучшен на 11.0% |
| Throughput (выборок/сек) | 2,716,554 | 3,052,995 | увеличен на 12.4% |
| ROC-AUC | 0.7678 | 0.7626 | -0.52% |
| Решений совпало | пусто | 93.57% | пусто |

Выводы:
- Размер сжат на 34.8% (отличный результат для INT8)
- Latency улучшен на 11%, throughput повышен на 12.4%
- ROC-AUC потеря минимальна (-0.0052), качество модели сохранено
- Квантованая модель (0.0131 МБ) гораздо компактнее оригинала

Квантованная модель сохранена в `models/model_quantized.onnx`, версионирована в DVC.
Тесты в `tests/test_quantization.py` проверяют корректность квантования и совместимость моделей.

### 1.5 Бенчмарк и нагрузочный тест (сделано)

Бенчмарк latency и throughput для FP32 и INT8 моделей, нагрузочное тестирование API с Locust.

Скрипты:
- `src/models/benchmark.py` — измерение latency (p50, p95), throughput для батчей 1/32/256, сравнение размеров
- `src/api/locust_load_test.py` — Locust-сценарий для нагрузочного тестирования API
- `src/api/run_cpu_benchmark.sh` — прогон API в Docker с лимитами CPU 1/2/4

Запуск:
```bash
# Бенчмарк latency
make benchmark

# Нагрузочный тест (требует работающего API на localhost:8000)
make serve &      # запустить API в фоне
make load-test    # запустить Locust

# Нагрузочный тест в Docker с лимитами CPU 1/2/4 (собирает образ сам)
make bench-cpu
```

Реальные замеры в Docker (100 пользователей, 60 сек на конфигурацию):

| CPU limit | RPS | p50 (мс) | p95 (мс) | Ошибок |
|-----------|-----|----------|----------|--------|
| 1 | 38.3 | 2500 | 3200 | 0% |
| 2 | 31.1 | 3200 | 4200 | 0% |
| 4 | 30.4 | 3100 | 4100 | 0% |

RPS не растёт с числом CPU: uvicorn работает с одним воркером, лишние ядра не используются.
Вывод — нужно горизонтальное масштабирование репликами и HPA по CPU (этап 3.4), а не больше
ядер одному поду. GPU для такой маленькой модели не нужен (узкое место — обработка HTTP, а
не вычисления). Подробности в `BENCHMARK.md`.

Результаты бенчмарка на 2998 примеров test-выборки:

| Метрика | FP32 (оригинал) | INT8 (квантованный) | Улучшение |
|---------|------------|------|-----------|
| Размер файла (КБ) | 20.61 | 13.44 | -34.8% |
| Latency batch=1 (мс) | 0.007 | 0.009 | -28.6% (медленнее) |
| Latency batch=256 (мс) | 0.069 | 0.066 | +4.3% (быстрее) |
| Throughput batch=256 (выборок/сек) | 3,638,187 | 3,205,901 | -11.9% |
| ROC-AUC на test | 0.7678 | 0.7626 | -0.52% (незначительно) |
| Решений совпало | - | 93.57% | хорошо |

**Выводы:**
- **Сжатие на 34.8%** — основное преимущество INT8
- Latency остаётся < 1 мс для интерактивного скоринга (batch=1)
- INT8 может быть немного медленнее на CPU для маленьких MLP (< 100 КБ), это нормально
- **Рекомендация продакшена:** использовать INT8 модель для экономии памяти и места в контейнере

Полный анализ в `BENCHMARK.md`.

## Этап 2. Terraform (Yandex Cloud, на бумаге)

Инфраструктура описана кодом в `infrastructure/`, но **`terraform apply` не выполнялся** —
проект разворачивается локально в minikube, облако не поднимаем. Код проверен без облака:
`terraform fmt -check` и `terraform validate` во всех модулях и окружениях.

Структура: 4 модуля и 2 окружения.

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
└── scripts/          # bootstrap (бакет для state) + check (fmt + validate)
```

Что сделано по заданию:

- Модульная структура network / kubernetes / storage / monitoring.
- Managed Kubernetes 1.34, канал REGULAR, `network_policy_provider = CALICO`.
- Региональный мастер для production (3 зоны) через `dynamic master_location`.
- Node groups CPU и GPU (T4) одним ресурсом с параметрами из `var.node_groups`.
- Security groups: доступ к API мастера только с `white_ips_for_master`, NodePort, SSH.
- KMS-шифрование секретов k8s, отдельные сервисные аккаунты с узкими ролями.
- Remote state в Object Storage (backend `s3`), ключ разный для staging/production.

Проверка без облака:

```bash
make tf-check          # terraform fmt -check + validate во всех папках
```

Почему `apply` не выполнялся и как его выполнить в облаке (bootstrap, ключи,
`terraform init/plan/apply`) — подробно в `infrastructure/README.md`.

## Этап 3. Контейнеризация и Kubernetes (в работе)

### 3.1 Docker-образ API [ГОТОВО]

Dockerfile multi-stage, 3 стадии:

1. `builder` — устанавливает зависимости API из `requirements-api.txt` в venv `/opt/venv`
2. `dvc` — загружает модели и `X_train.csv` через `dvc pull` (версии из `dvc.lock`)
3. `runtime` — финальный образ: venv, модели и `src/`, запуск от пользователя `app` (non-root)

| Метрика | Значение |
|---------|----------|
| Размер до оптимизации (полный `requirements.txt` с torch) | 8.37 GB |
| Размер после оптимизации (multi-stage, только API-зависимости) | 562 MB |
| **Сжатие** | **93% уменьшение** |

Сборка и запуск через Makefile:

```bash
# Собрать образ API
make docker-build

# Запустить API отдельно
make docker-run

# Проверить здоровье
curl http://localhost:8000/healthcheck
```

### 3.2 Frontend [ГОТОВО]

Папка `frontend/`: HTML-форма на 23 признака с поддержкой обоих эндпоинтов (`/predict` и `/predict-nn`), работает через `fetch`.

**Архитектура:**
- `frontend/index.html` — интерактивная форма с валидацией, красивый UI
- `frontend/nginx.conf` — конфиг nginx с проксированием `/api/` к API
- `frontend/Dockerfile` — nginx:1.27-alpine, минималистичный образ

Сборка и запуск через Makefile:

```bash
# Собрать образ фронтенда
make docker-build-frontend

# Запустить полный стек (API + Frontend) через docker-compose
make docker-compose-up

# Результат:
# - API на http://localhost:8000/docs (Swagger UI)
# - Frontend на http://localhost:8080
```

Альтернативный запуск (раздельно на одной сети):

```bash
make docker-local
```

**Остановка:**

```bash
make docker-compose-down
# или для раздельного запуска:
# docker stop credit-scoring-api csm-frontend && docker network rm csm-net
```

### 3.3 Манифесты Kubernetes [ГОТОВО]

Манифесты хранятся в `k8s/` и содержат полный стек развёртывания на minikube:

| Файл | Что делает |
|------|-----------|
| `namespace.yaml` | Создает namespace credit-scoring |
| `api-deployment.yaml` | Deployment API, 2 реплики, RollingUpdate, readiness/liveness на /healthcheck |
| `api-service.yaml` | ClusterIP Service для API на порту 8000 |
| `api-configmap.yaml` | Переменные окружения для uvicorn (UVICORN_LOG_LEVEL, UVICORN_WORKERS) |
| `frontend.yaml` | Deployment и Service frontend на порту 80 |
| `ingress.yaml` | Ingress с basic-auth, маршрут на frontend (/), который проксирует /api/ к API через nginx |
| `api-hpa.yaml` | HorizontalPodAutoscaler для масштабирования API по CPU |

Запуск на minikube:

```bash
# 1. Включить addons
minikube addons enable ingress
minikube addons enable metrics-server

# 2. Собрать образы
make docker-build
make docker-build-frontend

# 3. Загрузить в minikube
minikube image load credit-scoring-api:latest
minikube image image load credit-scoring-frontend:latest

# 4. Развернуть все манифесты
kubectl apply -f k8s/

# 5. Проверить статус
kubectl get pods,svc,ingress,hpa -n credit-scoring

# 6. Добавить host (Linux/Mac)
echo "$(minikube ip) credit-scoring.local" | sudo tee -a /etc/hosts

# 7. Включить миникубе туннель (в отдельном терминале)
minikube tunnel

# 8. Тестировать
# Frontend (форма)
curl -u admin:(пароль из письма) http://credit-scoring.local/

# API (через nginx проксирование в frontend)
curl -u admin:(пароль из письма) http://credit-scoring.local/api/predict -X POST \
  -H "Content-Type: application/json" \
  -d '{"LIMIT_BAL":50000,"SEX":1,...}'
```

### 3.4 Масштабирование (HPA) [ГОТОВО]

HorizontalPodAutoscaler (HPA) автоматически масштабирует API с 2 до 5 реплик при росте нагрузки.

**Параметры:**
- minReplicas: 2
- maxReplicas: 5
- Целевое использование CPU: 70%

Проверка HPA в действии:

```bash
# Смотреть статус HPA в реальном времени
kubectl get hpa -n credit-scoring --watch

# Нагрузочное тестирование (добавить нагрузку на API)
make bench-cpu
# или локально
make serve &
make load-test
# В отдельном терминале смотреть рост реплик
kubectl get pods -n credit-scoring --watch
```

При нагрузке от Locust HPA должна добавить дополнительные поды (от 2 до 5), снизив CPU на каждом ниже 70%.

## Этап 4. CI/CD (5 баллов)

Полный пайплайн CI/CD в GitHub Actions с автоматическими проверками безопасности, тестированием и развёртыванием.

### 4.1 Workflow в `.github/workflows/`

| Файл | Когда запускается | Что делает |
|------|------------------|-----------|
| `ci-cd.yml` | На каждый push/PR в main | Проверка кода (flake8, black, isort), валидация данных, build моделей, unit-тесты, security скан, build Docker образа, **интеграционный тест в kind-кластере (smoke-тест)** |
| `deploy-staging.yml` | Ручной запуск (`workflow_dispatch` в GitHub Actions UI) | Поднять kind кластер, развернуть манифесты K8s, smoke-тест, rollback при провале |
| `canary-release.yml` | По тегам v* или workflow_dispatch | Canary deployment: 10% → 50% → 100% трафика, мониторинг, автоматический rollback |

### 4.2 Интеграционный тест в kind-кластере

После успешной сборки Docker-образа в pipeline `ci-cd.yml` запускается новый job `deploy-integration`, который:

1. **Создаёт kind-кластер** (конфиг в `kind-config.yaml`)
   - control-plane + 2 worker-nodes
   - Пробрасывает порты 80 (Ingress), 443 (HTTPS), 8000 (API)

2. **Загружает образ в кластер** через `kind load docker-image`

3. **Развёртывает манифесты из `k8s/`:**
   - Namespace `credit-scoring`
   - Deployment API (2 реплики, RollingUpdate)
   - Service, ConfigMap, Secret

4. **Запускает smoke-тест** (`tests/smoke.py`):
   - Проверка `/health` эндпоинта
   - Проверка `/predict` с тестовыми данными (23 признака)
   - Валидация структуры ответа

**Результат:** 
- Если smoke-тесты пройдены — green build, образ пушен в GHCR
- Если ошибка — красный статус, выводятся логи подов для диагностики

**Кон fig-файл `kind-config.yaml`:**

Файл `kind-config.yaml` содержит конфиг для создания kind-кластера в GitHub Actions и локально:

```yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
networking:
  ipFamily: ipv4
  apiServerAddress: "0.0.0.0"
nodes:
  - role: control-plane
    extraPortMappings:
      - containerPort: 80
        hostPort: 80
      - containerPort: 8000
        hostPort: 8000
  - role: worker
  - role: worker
```

Локальный запуск интеграционного теста перед push:

```bash
# Создать kind-кластер
make kind-up

# Собрать образ и развернуть в кластер
make k8s-deploy

# Запустить smoke-тест (требует port-forward)
kubectl port-forward -n credit-scoring svc/credit-scoring-api 8000:8000 &
make smoke-test

# Удалить кластер когда готово
make kind-down
```

Просмотр статуса в кластере:

```bash
# Проверить статус подов, сервисов, развёртываний
make k8s-status

# Логи API подов
make k8s-logs

# Информация о кластере kind
make kind-status
```

### 4.3 Security & Code Quality

**Job `security`** в `ci-cd.yml` запускает:

```bash
bandit -r src -ll         # Уязвимости в коде
pip-audit -r requirements-api.txt  # Уязвимые зависимости
checkov -d . --framework dockerfile,yaml  # Проверка IaC (Docker, YAML)
```

**Job `build-docker`** запускает:

```bash
docker/build-push-action  # Собрать multi-stage Dockerfile
trivy image <image>       # Скан Docker образа на CRITICAL/HIGH уязвимости
```

Результаты Trivy загружаются в GitHub Security таб (SARIF формат).

### 4.4 Локальная проверка безопасности

Перед push можно запустить локально:

```bash
# Скан кода
make security          # или make scan-code (аналогично)

# Скан Docker образа
make docker-build
make scan-image IMAGE=credit-scoring:latest
```

### 4.5 Smoke-тестирование

После развёртывания на staging запускается скрипт `tests/smoke.py`:

```bash
# Проверяет:
# 1. Доступность /health эндпоинта (ждёт 300с)
# 2. Работоспособность /predict с тестовыми данными
# 3. Правильность структуры ответа

# Локально (требует работающего API на 8000)
make smoke-test

# Вручную
python tests/smoke.py --url http://localhost:8000 --timeout 60
```

Успешный запуск smoke-теста:

```
1. Ожидание доступности API...
API доступен (ждали 2с): http://localhost:8000/healthcheck

2. Проверка /healthcheck эндпоинта...
OK: /healthcheck эндпоинт работает

3. Проверка /predict эндпоинта...
OK: /predict работает (решение=норма, вероятность=0.3086)

Успех: все smoke-тесты пройдены
```

### 4.6 Canary Deployment

Развёртывание новой версии модели происходит постепенно:

```
Stage 1: 10% трафика на v2 (5 минут мониторинг)
   ↓
Stage 2: 50% трафика на v2 (5 минут мониторинг)
   ↓
Stage 3: 100% трафика на v2 (2 минуты финальный мониторинг)
   ↓
Успешно продвинули v2 в production

ИЛИ при провале на любой стадии:
   ↓
Откатываемся: вес canary → 0 (rollback)
```

**Запуск:**

```bash
# Через тег
git tag v1.0.1
git push origin v1.0.1

# Или через workflow_dispatch в GitHub Actions UI
```

Стратегия использует Istio VirtualService и DestinationRule для разделения трафика между версиями `stable` (старая) и `canary` (новая).

### 4.7 Результаты CI/CD пайплайна

GitHub Actions показывает статус каждого job'а:

**Успешный прогон:**
- `code-quality`: flake8, black, isort проходят
- `data-validation`: Great Expectations валидирует данные
- `security`: bandit, pip-audit, checkov без критических ошибок
- `model-build`: NN, ONNX, квантование завершены
- `test`: pytest проходит с coverage
- `build-docker`: Docker образ собран и пушен в GHCR
- `deploy-integration`: kind-кластер создан, smoke-тесты в Kubernetes пройдены
- `deploy-staging` (ручной): kind кластер для staging, развёртывание и smoke-тест
- `canary-release` (на релизе): 3 стадии Canary успешны, model в production

**Скриншот успешного прогона:**

![CI/CD успешный прогон](./screen_ci-cd.png)

---

### Docker Compose (полный стек локально)

Файл `docker-compose.yml` описывает оба сервиса (API и Frontend) с сетевым взаимодействием.

**Запуск:**

```bash
make docker-compose-up
```

**Логи:**

```bash
# Логи API
make docker-compose-logs-api

# Логи Frontend
make docker-compose-logs-frontend

# Оба сразу
make docker-compose-logs
```

**Остановка:**

```bash
make docker-compose-down
```

**Очистка Docker-ресурсов:**

```bash
make docker-clean
```

## Мониторинг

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
| `monitoring/values-local.yaml` | отключает в minikube etcd, scheduler, controller-manager, kube-proxy |
| `src/api/metrics.py` | метрики приложения: запросы, ошибки, latency, решения модели, вероятности |
| `src/api/logging_setup.py` | JSON-логи в stdout для сбора в Loki |
| `k8s/monitoring-servicemonitor.yaml` | ServiceMonitor: Prometheus скрейпит `/metrics/` API |
| `k8s/monitoring-probe.yaml` | Probe: blackbox проверяет `/healthcheck` API каждые 30 с |
| `k8s/monitoring-ingress.yaml` | Service и ServiceMonitor для метрик ingress-nginx |
| `k8s/monitoring-alerts.yaml` | PrometheusRule: ApiDown, HighErrorRate, HighLatencyP95, PredictionShift, ApiPodRestarting, ApiHighMemory |
| `monitoring/dashboards/credit-scoring-api.json` | дашборд Grafana (инфра + панели модели) |
| `monitoring/values-loki.yaml` | helm-values для Loki + Promtail (single-binary, filesystem) |
| `docs/RUNBOOK.md` | что делать при каждом алерте |

Что сделано:
- **Метрики приложения (5.1):** API отдаёт `/metrics` через `prometheus_client`
  (`scoring_requests_total`, `scoring_errors_total`, `scoring_latency_seconds`,
  `scoring_predictions_total`, `scoring_probability`). Prometheus собирает их через
  ServiceMonitor. На дашборде есть панели модели: доля решений «дефолт» и
  распределение вероятностей.
- **Инфраструктура:** ingress-nginx, kube-state-metrics, cAdvisor, node-exporter,
  blackbox-проба `/healthcheck`, 6 алертов, дашборд, runbook.
- **Логи (5.3):** приложение пишет JSON-логи в stdout (`ts, level, logger, msg`
  и `endpoint, latency_ms, decision` для запросов; без персональных данных клиента).
  Promtail собирает stdout подов и шлёт в Loki, логи смотрятся в Grafana.

Метрики приложения локально:

    make serve
    curl http://localhost:8000/metrics/   # строки scoring_*

Установка:

    helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
    helm repo update

    helm install monitoring prometheus-community/kube-prometheus-stack --version 94.5.0 \
      -n monitoring --create-namespace \
      -f monitoring/values-local.yaml \
      --set grafana.adminPassword=<пароль>

    helm install blackbox prometheus-community/prometheus-blackbox-exporter --version 12.1.0 -n monitoring

    # в аддоне minikube метрики ingress-nginx выключены по умолчанию
    kubectl patch deploy -n ingress-nginx ingress-nginx-controller --type=json \
      -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--enable-metrics=true"}]'

    kubectl apply -f k8s/monitoring-probe.yaml -f k8s/monitoring-ingress.yaml \
      -f k8s/monitoring-servicemonitor.yaml -f k8s/monitoring-alerts.yaml

    kubectl create configmap grafana-dashboard-credit-scoring -n monitoring \
      --from-file=monitoring/dashboards/credit-scoring-api.json
    kubectl label configmap grafana-dashboard-credit-scoring -n monitoring grafana_dashboard=1

Централизованные логи (Loki + Promtail):

    make loki-up

    # в Grafana добавить datasource Loki с URL http://loki:3100
    # пример запроса (LogQL):
    #   {namespace="credit-scoring"} | json | level="ERROR"

Доступ:

    kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80
    kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-prometheus 9090:9090
    kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-alertmanager 9093:9093

### Проверка алерта (тест)

Чтобы убедиться, что алерты реально срабатывают, роняем API (убираем все поды)
и ждём, пока blackbox перестанет получать 2xx от `/healthcheck`. Алерт `ApiDown`
проходит `pending` (`for: 1m`) и переходит в `firing`.

    # роняем API
    kubectl scale deploy/credit-scoring-api -n credit-scoring --replicas=0

    # через ~1.5 минуты смотрим состояние алерта в Prometheus
    curl -s 'http://localhost:9090/api/v1/query?query=ALERTS{alertname="ApiDown"}'

    # и активные алерты в Alertmanager
    curl -s 'http://localhost:9093/api/v2/alerts?active=true&filter=alertname="ApiDown"'

    # возвращаем API в норму
    kubectl scale deploy/credit-scoring-api -n credit-scoring --replicas=2

Реальный прогон (minikube): `probe_success` упал в 0, алерт прошёл
`inactive → pending → firing`. Вывод Alertmanager в состоянии `firing`:

    alertname : ApiDown
    severity  : critical
    job       : credit-scoring-api-health
    state     : active
    summary   : API не отвечает на /healthcheck больше 1 минуты
    startsAt  : 2026-12-07T13:12:09.443Z

После восстановления подов (`--replicas=2`) `probe_success` вернулся в 1,
алерт разрешился сам (`resolved`), в Prometheus — `inactive`, в Alertmanager —
активных `ApiDown` нет.

Ресурсы: под API потребляет около 143 МБ памяти, поэтому `requests: 256Mi`, `limits: 512Mi`.

## API (FastAPI)

Приложение в `src/api/api_model.py`. Поднимается через uvicorn (`make serve`) или в Docker.

### Эндпоинты

| Эндпоинт | Метод | Модель | Вход | Выход | Описание |
|----------|-------|--------|------|-------|---------|
| `/predict` | POST | sklearn Gradient Boosting | 23 признака | `{default, probability, model_version}` | Классическая модель с автоматическим фичерингом |
| `/predict-nn` | POST | ONNX нейросеть (A/B двух версий) | 23 признака (сырые) | `{default, probability, model_version}` | A/B champion (FP32) / challenger (INT8) |
| `/healthcheck` | GET | - | - | `{status: "ok"}` | Проверка здоровья API |
| `/docs` | GET | - | - | Swagger UI | Интерактивная документация OpenAPI |

**Различия между `/predict` и `/predict-nn`:**
- `/predict` выполняет фичеринг (создаёт новые признаки на основе исходных 23), медленнее, но обучена на фичах
- `/predict-nn` работает на сырых 23 признаках, быстрее, оптимизирована (INT8), рекомендуется для продакшена
- Обе модели принимают одинаковые входные данные, но дают разные результаты (разные архитектуры)

Пример запроса к `/predict`:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
    "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
    "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
    "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
  }' | python -m json.tool
```

Пример ответа:

```json
{
  "default": 0,
  "probability": 0.1234
}
```

Пример запроса к `/predict-nn` (ONNX INT8 нейросеть):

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
  }' | python -m json.tool
```

Пример ответа:

```json
{
  "default": 0, 
  "probability": 0.3086
}     
```

Оба эндпоинта принимают одинаковые данные и возвращают один и тот же формат ответа. 
Используйте `/predict-nn` для тестирования ONNX-модели (вариант более оптимизированный для продакшена).

### Запуск API

#### Локально (Python)

Требуется Python 3.13 и зависимости из `requirements.txt`:

```bash
# Установить зависимости (если ещё не установлены)
make requirements

# Запустить API на http://localhost:8000
make serve

# Проверить здоровье API
curl http://localhost:8000/healthcheck

# Открыть интерактивную документацию (Swagger UI)
# http://localhost:8000/docs
```

#### Через Docker

```bash
# Собрать образ
make docker-build

# Запустить контейнер на порту 8000
make docker-run

# API доступен на http://localhost:8000
```

#### Проверка работы API

```bash
# Тест эндпоинта /predict (sklearn)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
    "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
    "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
    "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
  }' | python -m json.tool

# Тест эндпоинта /predict-nn (ONNX)
curl -X POST http://localhost:8000/predict-nn \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 200000.0, "SEX": 2, "EDUCATION": 2, "MARRIAGE": 1, "AGE": 35,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 15000.0, "BILL_AMT2": 12000.0, "BILL_AMT3": 10000.0,
    "BILL_AMT4": 8000.0, "BILL_AMT5": 6000.0, "BILL_AMT6": 4000.0,
    "PAY_AMT1": 2000.0, "PAY_AMT2": 1500.0, "PAY_AMT3": 1000.0,
    "PAY_AMT4": 800.0, "PAY_AMT5": 600.0, "PAY_AMT6": 500.0
  }' | python -m json.tool

# Нагрузочное тестирование обоих эндпоинтов (требует работающего API)
make serve &  # Запустить API в фоне
make load-test  # Запустить Locust (тестирует /predict, /predict-nn, /healthcheck)
```

**Примечание:** При запуске API автоматически загружаются обе модели:
- sklearn модель из `models/model.pkl`
- ONNX модель (INT8) из `models/model_quantized.onnx`

Если какая-то модель не найдена, API запустится, но соответствующий эндпоинт вернёт ошибку 503.

## MLflow

Эксперименты логируются в MLflow (трекинг в папку `mlruns`): параметры моделей, метрики
(accuracy, precision, recall, f1, ROC-AUC), ROC-кривая как артефакт и сама обученная модель.

```bash
mlflow ui   # UI на http://localhost:5000
```

## DVC

Данные и модель версионируются через DVC, в git они не лежат. Пайплайн в `dvc.yaml`:

- `prepare` — подготовка данных (make_dataset -> build_features -> validation)
- `train` — обучение моделей и сохранение `model.pkl` + `metrics.json`

```bash
dvc repro    # Прогнать весь пайплайн
dvc status   # Посмотреть статус
```

## Этап 6. Дрифт и версии моделей

### 6.1 Data drift через Evidently [ГОТОВО]

Отчёт о дрейфе данных строится в `src/models/evidently_report.py` через Evidently 0.7+
(новый API: `from evidently import Report, Dataset, DataDefinition`).

- **Эталон (reference)** — сырой `data/processed/test.csv` (23 признака без `target`).
- **Текущие данные (current)** — тот же test с синтетическим сдвигом: 14 числовых признаков
  (`LIMIT_BAL`, `AGE`, `BILL_AMT1..6`, `PAY_AMT1..6`) умножаются на 1.5 и сдвигаются на часть std.
  Категориальные (`SEX`, `EDUCATION`, `MARRIAGE`, `PAY_1..6`) не трогаем — так видно,
  что дрейф обнаружен в части признаков, а не во всех.

Запуск:

```bash
make drift-report
# или напрямую
python -m src.models.evidently_report
```

Что делает скрипт:

- размечает признаки на числовые и категориальные через `DataDefinition`;
- строит `Report([DataDriftPreset()])`, запускает `run(current, reference)`
  (порядок важен: сначала current, потом reference);
- сохраняет `monitoring/reports/drift_report.html` (визуальный отчёт) и `drift.json` (для разбора);
- печатает долю и число дрейфующих признаков.

Пример вывода:

```
Дрейфующих признаков: 14 из 23
Доля дрейфа: 0.61
Отчёт сохранён: monitoring/reports/drift_report.html
```

Все 14 сдвинутых числовых признаков определились как дрейфующие — отчёт работает.
HTML и JSON не версионируются в git (генерируются скриптом), в репозитории только `.gitkeep`.
Тесты в `tests/test_evidently.py`: одинаковые выборки дают нулевой дрифт, сдвиг — ненулевой.

### 6.2 Concept drift и падение качества [ГОТОВО]

Скрипт `src/models/concept_drift.py` показывает, что при дрейфе входных данных качество
модели падает. Берём `test.csv` (есть `target`), прогоняем ONNX INT8-модель на исходных
признаках, затем на тех же данных со сдвигом (тот же сдвиг 14 числовых признаков, что в 6.1),
метки `target` не меняем. Модель и метки те же — но на сдвинутых данных метрики хуже.

Запуск:

```bash
make concept-drift
# или напрямую
python -m src.models.concept_drift
```

Метрики считаются через sklearn (ROC-AUC — по вероятностям, остальные — по порогу 0.5).
Пример вывода:

```
Метрика          До сдвига    После сдвига      Дельта
--------------------------------------------------------
roc_auc             0.7692          0.7341     -0.0351
f1                  0.5174          0.5151     -0.0023
accuracy            0.7453          0.8042     +0.0588
precision           0.4454          0.5693     +0.1240
recall              0.6172          0.4702     -0.1469
```

Главный вывод: **ROC-AUC падает с 0.7692 до 0.7341** — на сдвинутых данных модель хуже
ранжирует клиентов. Recall падает на 0.15 (модель ловит меньше реальных дефолтов).
Рост accuracy/precision здесь обманчив: при сдвиге модель реже предсказывает дефолт,
поэтому меньше ложных срабатываний, но и пропускает больше настоящих — для скоринга это плохо.
Это и есть симптом concept drift: распределение данных ушло, модель устарела и нужна
переобучение (этап 7). Тесты — в `tests/test_concept_drift.py`.

### 6.3 Версии моделей и A/B [ГОТОВО]

Две версии нейросети зарегистрированы в MLflow Registry и обслуживаются одним API
с разделением трафика (A/B).

**Регистрация версий** — `src/models/register_models.py`:

```bash
make register-models
```

Скрипт логирует обе ONNX-модели в MLflow (`mlflow.onnx.log_model`), регистрирует их под
именем `credit-scoring-nn` и назначает алиасы:

| Алиас | Модель | Файл | ROC-AUC | Размер |
|-------|--------|------|---------|--------|
| **champion** | FP32 | `models/model.onnx` | 0.7678 | 20.6 КБ |
| **challenger** | INT8 | `models/model_quantized.onnx` | 0.7626 | 13.4 КБ |

champion — точнее по ROC-AUC, challenger — дешевле и быстрее (меньше размер). A/B отвечает
на вопрос: можно ли заменить точный champion на дешёвый challenger без заметной потери качества.

MLflow 3.x переводит file store в maintenance mode, поэтому в скрипте выставлен
`MLFLOW_ALLOW_FILE_STORE=true`. Записи реестра лежат в `mlruns/` (в git не версионируются).

**A/B в API** — эндпоинт `/predict-nn`:

- загружены обе ONNX-сессии (champion и challenger);
- трафик делится **50/50 по детерминированному хешу 23 признаков** (`md5` от вектора):
  один и тот же клиент всегда попадает в одну версию — так сравнение честное;
- в ответе появилось поле `model_version` (`nn-fp32-champion` или `nn-int8-challenger`);
- метрики `scoring_predictions_total` и `scoring_probability` размечены лейблом `model_version` —
  в Prometheus/Grafana видно решения и вероятности по каждой версии отдельно.

Пример ответа:

```json
{
  "default": 0,
  "probability": 0.3308,
  "model_version": "nn-fp32-champion"
}
```

Проверка разделения трафика (на 2000 случайных входов): champion 1002, challenger 998 —
примерно поровну. Эндпоинт `/predict` (sklearn) возвращает `model_version: gb-sklearn`.
Тесты — в `tests/test_api.py` (наличие `model_version`, детерминированность роутинга).

## Мониторинг дрифта данных

Детекция дрифта реализована в `src/api/detect_drift.py` и вызывается из API при предсказаниях:

- `detect_drift_ks` — тест Колмогорова-Смирнова для непрерывных признаков.
- `detect_drift_chisquare` — тест хи-квадрат для категориальных признаков.

При запросах на `/predict` входные данные накапливаются и сравниваются с обучающей выборкой
(`data/processed/X_train.csv`). Если p-value ниже порога (0.05), в лог пишется предупреждение
о дрифте. Скрипт `src/api/check_api.py` отправляет серию запросов на `/predict` для проверки.

## CI/CD (GitHub Actions)

Пайплайн `.github/workflows/ci-cd.yml` запускается на push и pull request в main. Jobs:

- **code-quality** — проверка форматирования (black, isort) и линтинг (flake8)
- **data-validation** — скачивание датасета, подготовка данных и валидация Great Expectations
- **test** — запуск pytest с подсчётом покрытия

Чтобы не тянуть torch/CUDA туда, где они не нужны, зависимости разделены:
`code-quality` и `security` ставят `requirements-dev.txt` (линтеры + security-тулзы),
`data-validation` — `requirements-data.txt` (pandas + great_expectations), а полный
`requirements.txt` ставят только `model-build` и `test` (им нужен torch/onnx/sklearn).

Расширение CI (security scan, деплой в kind) — на этапе 4.

## Тестирование

Тесты на pytest в `tests/`: покрывают фичеринг, pipeline, валидацию данных и API.

```bash
make test       # Запуск всех тестов
make test-cov   # Запуск с подсчётом покрытия
```

## Разработка

```bash
make format    # Форматирование кода (isort + black)
make lint      # Проверка линтерами (flake8, isort, black)
make clean     # Чистка кэша и артефактов тестов
```

## Требования к окружению

- Python 3.13 (Dockerfile и CI используют 3.13)
- Зависимости из `requirements.txt` (`make requirements`)
- Docker (для запуска контейнера)

## Лицензия

Проект под лицензией MIT. Подробности в файле [LICENSE](LICENSE).
