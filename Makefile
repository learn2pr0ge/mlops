PROJECT_NAME = credit-scoring-model
PYTHON_INTERPRETER = python
DOCKER_IMAGE = credit-scoring
DATA_URL = https://github.com/learn2pr0ge/credit-card-clients/releases/download/v1.0-data/UCI_Credit_Card.csv

## Установка зависимостей
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements.txt

## Скачиваем датасет в data/raw
.PHONY: data
data:
	mkdir -p data/raw
	wget -O data/raw/UCI_Credit_Card.csv $(DATA_URL)

## Подготовка данных
.PHONY: prepare
prepare:
	$(PYTHON_INTERPRETER) src/run_pipeline.py

## Обучение модели
.PHONY: train
train:
	$(PYTHON_INTERPRETER) src/models/train.py

## Обучение нейросети (PyTorch)
.PHONY: train-nn
train-nn:
	$(PYTHON_INTERPRETER) -m src.models.nn

## Экспорт нейросети в ONNX
.PHONY: onnx
onnx:
	$(PYTHON_INTERPRETER) -m src.models.onnx_conversion

## Валидация конвертации ONNX (сверка PyTorch vs ONNX)
.PHONY: validate-onnx
validate-onnx:
	$(PYTHON_INTERPRETER) -m src.models.validate_onnx

## Квантование ONNX-модели в INT8
.PHONY: quantize
quantize:
	$(PYTHON_INTERPRETER) -m src.models.quantize_model

## Автотест модели-кандидата перед деплоем (этап 7.3)
.PHONY: validate-candidate
validate-candidate:
	$(PYTHON_INTERPRETER) -m src.models.validate_candidate

## Сравнение оригинальной и квантованной моделей (размер, latency, ROC-AUC)
.PHONY: compare-quantization
compare-quantization:
	$(PYTHON_INTERPRETER) -m src.models.compare_quantization

## Бенчмарк latency и throughput для ONNX и INT8
.PHONY: benchmark
benchmark:
	$(PYTHON_INTERPRETER) -m src.models.benchmark

## Отчёт о дрейфе данных через Evidently (этап 6.1)
.PHONY: drift-report
drift-report:
	$(PYTHON_INTERPRETER) -m src.models.evidently_report

## Падение качества модели при дрейфе данных (этап 6.2)
.PHONY: concept-drift
concept-drift:
	$(PYTHON_INTERPRETER) -m src.models.concept_drift

## Регистрация двух версий модели в MLflow Registry (этап 6.3)
.PHONY: register-models
register-models:
	$(PYTHON_INTERPRETER) -m src.models.register_models

## Прогоняем весь DVC pipeline
.PHONY: repro
repro:
	dvc repro

## Запуск тестов
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m pytest tests

## Запуск тестов с подсчетом покрытия
.PHONY: test-cov
test-cov:
	$(PYTHON_INTERPRETER) -m pytest --cov=src --cov-report=term --cov-report=html tests

## Проверка кода линтерами flake8, isort, black
.PHONY: lint
lint:
	flake8 src tests
	isort --check --diff src tests
	black --check src tests

## Форматирование кода через isort и black
.PHONY: format
format:
	isort src tests
	black src tests

## Локальный запуск FastAPI через uvicorn
.PHONY: serve
serve:
	$(PYTHON_INTERPRETER) -m uvicorn src.api.api_model:app --host 0.0.0.0 --port 8000

## Нагрузочный тест Locust (требует работающего API на localhost:8000)
.PHONY: load-test
load-test:
	locust -f src/api/locust_load_test.py --headless -u 100 -r 10 -t 2m --host http://localhost:8000

## Нагрузочный тест API в Docker с лимитами CPU 1/2/4 (Locust)
.PHONY: bench-cpu
bench-cpu:
	bash src/api/run_cpu_benchmark.sh

## Проверка Terraform без облака: fmt + validate во всех папках
.PHONY: tf-check
tf-check:
	bash infrastructure/scripts/check.sh

## Сборка Docker образа API
.PHONY: docker-build
docker-build:
	docker build -t $(DOCKER_IMAGE) .

## Запуск Docker контейнера API (отдельно)
.PHONY: docker-run
docker-run:
	docker run --rm -p 8000:8000 $(DOCKER_IMAGE)

## Сборка Docker образа фронтенда
.PHONY: docker-build-frontend
docker-build-frontend:
	docker build -t credit-scoring-frontend:latest frontend/

## Собрать оба образа (API + Frontend)
.PHONY: docker-build-all
docker-build-all: docker-build docker-build-frontend
	@echo "OK: Оба образа собраны: credit-scoring API и credit-scoring-frontend"

## Docker Compose: запустить полный стек (API + Frontend)
.PHONY: docker-compose-up
docker-compose-up:
	docker-compose up -d
	@echo "OK: Стек поднялся:"
	@echo "  API на http://localhost:8000"
	@echo "  Frontend на http://localhost:8080"
	@echo ""
	@echo "Остановить: make docker-compose-down"

## Docker Compose: остановить стек
.PHONY: docker-compose-down
docker-compose-down:
	docker-compose down
	@echo "OK: Стек остановлен"

## Docker Compose: логи API
.PHONY: docker-compose-logs-api
docker-compose-logs-api:
	docker-compose logs -f api

## Docker Compose: логи Frontend
.PHONY: docker-compose-logs-frontend
docker-compose-logs-frontend:
	docker-compose logs -f frontend

## Docker Compose: логи обоих сервисов
.PHONY: docker-compose-logs
docker-compose-logs:
	docker-compose logs -f

## Kind: создать локальный Kubernetes кластер
.PHONY: kind-up
kind-up:
	kind create cluster --config kind-config.yaml --name local || echo "Кластер local уже существует"
	@echo "OK: Kind-кластер создан (local)"
	@echo "Проверить: kubectl get nodes"

## Kind: удалить локальный Kubernetes кластер
.PHONY: kind-down
kind-down:
	kind delete cluster --name local || echo "Кластер local не найден"
	@echo "OK: Kind-кластер удалён"

## Kind: информация о кластере
.PHONY: kind-status
kind-status:
	@echo "=== Kind clusters ==="
	kind get clusters
	@echo ""
	@echo "=== Nodes in 'local' cluster ==="
	kubectl get nodes -o wide || echo "Кластер local не запущен"

## Kubernetes: деплой приложения в текущий кластер
.PHONY: k8s-deploy
k8s-deploy: docker-build
	@echo "Деплой API в kind-кластер..."
	kind load docker-image $(DOCKER_IMAGE):latest --name local || echo "Внимание: kind load failed, будет использована образ из реестра"
	kubectl create namespace credit-scoring --dry-run=client -o yaml | kubectl apply -f -
	kubectl apply -f k8s/namespace.yaml
	kubectl apply -f k8s/api-configmap.yaml
	kubectl apply -f k8s/api-deployment.yaml
	kubectl apply -f k8s/api-service.yaml
	kubectl set image deployment/credit-scoring-api credit-scoring-api=$(DOCKER_IMAGE):latest -n credit-scoring || true
	@echo "OK: Манифесты применены"
	@echo "Ожидание готовности подов..."
	kubectl wait --for=condition=ready pod -l app=credit-scoring-api -n credit-scoring --timeout=120s || true
	@echo "OK: API готов"
	@echo ""
	@echo "Порт-форвард: kubectl port-forward -n credit-scoring svc/credit-scoring-api 8000:8000"
	@echo "Проверить: curl http://localhost:8000/health"

## Kubernetes: логи API подов
.PHONY: k8s-logs
k8s-logs:
	kubectl logs -l app=credit-scoring-api -n credit-scoring -f --all-containers=true

## Kubernetes: проверить статус подов
.PHONY: k8s-status
k8s-status:
	@echo "=== Pods in credit-scoring namespace ==="
	kubectl get pods -n credit-scoring -o wide
	@echo ""
	@echo "=== Services ==="
	kubectl get svc -n credit-scoring
	@echo ""
	@echo "=== Events ==="
	kubectl get events -n credit-scoring --sort-by='.lastTimestamp' || true

## Запуск API и Frontend раздельно на одной сети (без compose)
.PHONY: docker-local
docker-local: docker-build docker-build-frontend
	docker network create csm-net 2>/dev/null || true
	docker run -d --name credit-scoring-api --network csm-net $(DOCKER_IMAGE) || true
	docker run -d --name csm-frontend --network csm-net -p 8080:80 credit-scoring-frontend:latest || true
	@echo "OK: API запущен на http://localhost:8000 (внутренняя сеть)"
	@echo "OK: Frontend на http://localhost:8080"
	@echo ""
	@echo "Остановить: docker stop credit-scoring-api csm-frontend && docker network rm csm-net"

## Скан кода на уязвимости (bandit, pip-audit, checkov)
.PHONY: security
security:
	@echo "Запускаем security скан..."
	bandit -r src -ll -f json -o /tmp/bandit-report.json || echo "Внимание: Bandit нашёл потенциальные проблемы"
	pip-audit -r requirements-api.txt --desc || echo "Внимание: pip-audit нашёл уязвимости"
	checkov -d . --quiet --framework dockerfile,yaml || echo "Внимание: Checkov нашёл проблемы IaC"
	@echo "OK: Security скан завершён"

## Скан кода через черный список (shortcut для 'security')
.PHONY: scan-code
scan-code: security

## Скан Docker образа на уязвимости (Trivy)
.PHONY: scan-image
scan-image:
	@if [ -z "$(IMAGE)" ]; then \
		echo "Использование: make scan-image IMAGE=credit-scoring:latest"; \
		exit 1; \
	fi
	@echo "Скан образа $(IMAGE) через Trivy..."
	trivy image $(IMAGE) --severity CRITICAL,HIGH || echo "Внимание: Trivy нашёл уязвимости"
	@echo "OK: Скан образа завершён"

## Запуск smoke-тестов (требует работающего API на localhost:8000)
.PHONY: smoke-test
smoke-test:
	$(PYTHON_INTERPRETER) tests/smoke.py --url http://localhost:8000 --timeout 60

## Логирование: установить Loki + Promtail в minikube (этап 5.3)
.PHONY: loki-up
loki-up:
	helm repo add grafana https://grafana.github.io/helm-charts
	helm repo update grafana
	helm upgrade --install loki grafana/loki-stack --version 2.10.3 \
		-n monitoring --create-namespace \
		-f monitoring/values-loki.yaml
	@echo "OK: Loki и Promtail установлены. Добавьте datasource Loki (http://loki:3100) в Grafana"

## Логирование: удалить Loki + Promtail
.PHONY: loki-down
loki-down:
	helm uninstall loki -n monitoring || true
	@echo "OK: Loki удалён"

## Airflow: поднять standalone-стенд с DAG переобучения (этап 7)
.PHONY: airflow-up
airflow-up:
	docker compose -f deployment/airflow/docker-compose.yml up -d --build
	@echo "OK: Airflow поднимается на http://localhost:8081 (логин admin, пароль в логах)"
	@echo "DAG: credit_scoring_retraining"

## Airflow: остановить стенд
.PHONY: airflow-down
airflow-down:
	docker compose -f deployment/airflow/docker-compose.yml down
	@echo "OK: Airflow остановлен"

## Airflow: логи стенда
.PHONY: airflow-logs
airflow-logs:
	docker compose -f deployment/airflow/docker-compose.yml logs -f

## Чистим скомпилированные файлы и артефакты тестов
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .pytest_cache htmlcov .coverage coverage.xml

## Docker: очистить образы и контейнеры
.PHONY: docker-clean
docker-clean:
	docker-compose down
	docker rmi $(DOCKER_IMAGE) credit-scoring-frontend:latest 2>/dev/null || true
	docker network rm csm-net 2>/dev/null || true
	@echo "OK: Docker очищен"


