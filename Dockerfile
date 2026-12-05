FROM python:3.13-slim AS builder

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# ===== 2. dvc: достаем модели и данные версии из dvc.lock =====
FROM python:3.13-slim AS dvc

RUN pip install --no-cache-dir dvc==3.67.1

WORKDIR /repo
COPY .dvc/config .dvc/config
COPY dvc.yaml dvc.lock ./
COPY data/processed/X_train.csv.dvc data/processed/
COPY data/raw/files data/raw/files

RUN dvc config core.no_scm true \
    && dvc pull models/model.pkl models/model_quantized.onnx data/processed/X_train.csv

# ===== 3. runtime: финальный образ, только то что нужно API =====
FROM python:3.13-slim AS runtime

# пользователь без root, чтобы контейнер не работал от админа
RUN useradd -u 10001 -m app

# готовые зависимости из стадии builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1

WORKDIR /app

# модели и данные из стадии dvc
COPY --from=dvc /repo/models/model.pkl /repo/models/model_quantized.onnx ./models/
COPY --from=dvc /repo/data/processed/X_train.csv ./data/processed/
COPY --from=dvc /repo/models/model.pkl /repo/models/model_quantized.onnx ./models/

# код API
COPY src/ ./src/

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthcheck')" || exit 1

CMD ["uvicorn", "src.api.api_model:app", "--host", "0.0.0.0", "--port", "8000"]