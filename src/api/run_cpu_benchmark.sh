#!/bin/bash
# Нагрузочный тест API в Docker с разными лимитами CPU (этап 1.5)
# Поднимаем контейнер с --cpus 1/2/4, гоняем Locust, собираем RPS и latency.
set -euo pipefail

# Параметры прогона (можно поменять под себя)
IMAGE=credit-scoring
PORT=8000
USERS=100
SPAWN_RATE=10
RUN_TIME=60s
CPU_LIMITS="1 2 4"
LOCUST_FILE=src/api/locust_load_test.py

# Папка для CSV-отчётов Locust
mkdir -p reports

# Собираем образ один раз
echo "Сборка образа $IMAGE..."
docker build -t "$IMAGE" .

# Прогон по каждому лимиту CPU
for cpus in $CPU_LIMITS; do
  echo ""
  echo "=== Нагрузка при --cpus $cpus ==="
  name="bench-cpu-$cpus"

  # Запускаем контейнер с лимитом CPU
  docker run -d --rm --name "$name" --cpus "$cpus" -p "$PORT:8000" "$IMAGE" >/dev/null

  # Ждём, пока API ответит на healthcheck (до 30 попыток)
  echo "Ожидание готовности API..."
  for _ in $(seq 1 30); do
    if curl -sf "http://localhost:$PORT/healthcheck" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done

  # Гоняем Locust без UI, пишем результаты в reports/bench_cpu_<N>
  locust -f "$LOCUST_FILE" --headless \
    -u "$USERS" -r "$SPAWN_RATE" -t "$RUN_TIME" \
    --host "http://localhost:$PORT" \
    --csv "reports/bench_cpu_$cpus" --only-summary

  # Останавливаем контейнер
  docker stop "$name" >/dev/null
  echo "Готово для --cpus $cpus (результаты в reports/bench_cpu_${cpus}_stats.csv)"
done

echo ""
echo "Все прогоны завершены. Сводка по файлам reports/bench_cpu_*_stats.csv"
