"""DAG переобучения кредитного скоринга (этап 7)

Цепочка: check_drift >> retrain >> validate >> deploy.
Синтаксис Airflow 3 (schedule=, без provide_context).

- check_drift: ShortCircuit — продолжаем, только если есть дрифт данных
  или запуск форсирован (conf={"force": true}).
- retrain: переобучение NN -> экспорт ONNX -> квантование, модель пишется
  в отдельную папку кандидата models/candidate (прод models/ не трогаем).
- validate: автотест кандидата (сверка ONNX, качество vs champion, latency).
- deploy: регистрация версии в MLflow Registry.
"""

from datetime import datetime, timedelta

from airflow.operators.bash import BashOperator
from airflow.operators.python import ShortCircuitOperator
from airflow.sdk import dag

# Корень проекта внутри контейнера (смонтирован в docker-compose)
PROJECT_DIR = "/opt/project"
# Папка кандидата: retrain пишет туда, validate/deploy читают оттуда
CANDIDATE_DIR = "models/candidate"

default_args = {
    "owner": "ml-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


# Проверка дрифта: True -> продолжаем переобучение, False -> останавливаем ветку
def check_drift_fn(**context):
    # force=true (ручной запуск или webhook по алерту дрифта) — переобучаем всегда
    conf = context.get("dag_run").conf if context.get("dag_run") else {}
    if conf.get("force"):
        print("Запуск форсирован (force=true), пропускаем проверку дрифта")
        return True
    # считаем долю дрейфующих признаков через Evidently (этап 6.1)
    from src.models.evidently_report import build_report, load_reference, make_current

    ref = load_reference()
    cur = make_current(ref)
    snapshot = build_report(ref, cur)
    from src.models.evidently_report import drift_summary

    count, share = drift_summary(snapshot)
    print(f"Дрейфующих признаков: {int(count)}, доля: {share:.2f}")
    # порог 0.3: выше — переобучаем
    return share > 0.3


@dag(
    dag_id="credit_scoring_retraining",
    schedule="@weekly",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args=default_args,
    tags=["mlops", "retraining"],
    params={"force": False},
)
def credit_scoring_retraining():
    # 1. Проверка дрифта (ShortCircuit: без дрифта ветка останавливается)
    check_drift = ShortCircuitOperator(
        task_id="check_drift",
        python_callable=check_drift_fn,
    )

    # 2. Переобучение: NN -> ONNX -> INT8, всё в папку кандидата
    retrain = BashOperator(
        task_id="retrain",
        bash_command=(
            f"cd {PROJECT_DIR} && MODEL_OUT_DIR={CANDIDATE_DIR} "
            "python -m src.models.nn && "
            f"MODEL_OUT_DIR={CANDIDATE_DIR} python -m src.models.onnx_conversion && "
            f"MODEL_OUT_DIR={CANDIDATE_DIR} python -m src.models.quantize_model"
        ),
    )

    # 3. Автотест кандидата (этап 7.3): сверка ONNX, качество vs champion, latency
    validate = BashOperator(
        task_id="validate",
        bash_command=(
            f"cd {PROJECT_DIR} && MODEL_OUT_DIR={CANDIDATE_DIR} "
            "python -m src.models.validate_candidate"
        ),
    )

    # 4. Регистрация версии в MLflow Registry
    deploy = BashOperator(
        task_id="deploy",
        bash_command=f"cd {PROJECT_DIR} && python -m src.models.register_models",
    )

    check_drift >> retrain >> validate >> deploy


credit_scoring_retraining()
