# Runbook по алертам (этап 5.4)

Что делать, когда срабатывает алерт из `k8s/monitoring-alerts.yaml`.
По разделу на каждый алерт: симптом, влияние, диагностика, действия, эскалация.

Все команды — для minikube. Приложение живёт в namespace `credit-scoring`,
Deployment называется `credit-scoring-api`. Логи собираются централизованно в
Loki (Promtail со всех подов) и смотрятся в Grafana через LogQL, например
`{namespace="credit-scoring"} | json | level="ERROR"`. Для быстрой локальной
проверки на одном поде по-прежнему удобен `kubectl logs`.

Куда смотреть метрики и алерты:

    kubectl port-forward -n monitoring svc/monitoring-grafana 3000:80
    kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-prometheus 9090:9090
    kubectl port-forward -n monitoring svc/monitoring-kube-prometheus-alertmanager 9093:9093

---

## ApiDown

Симптом: `probe_success{job="credit-scoring-api-health"} == 0` больше 1 минуты.
blackbox не получает 2xx от `/healthcheck`.

Влияние: API не отвечает, заявки не скорятся.

Диагностика:

    kubectl get pods -n credit-scoring
    kubectl describe pod -n credit-scoring <pod>
    kubectl logs -n credit-scoring deploy/credit-scoring-api --tail=100

Логи за всё приложение в Grafana (Loki):

    {namespace="credit-scoring"} | json

Действия:

- Если поды не `Running` (`Pending`, `ImagePullBackOff`) — смотрим `describe`:
  не тянется образ или нет ресурсов на ноде.
- Если поды `Running`, но `/healthcheck` падает — смотрим логи, не поднялась модель
  (`Нет файла модели`) или ошибка старта uvicorn.
- Был ли недавний релиз: `kubectl rollout history deploy/credit-scoring-api -n credit-scoring`.
  Если да — откатываемся: `kubectl rollout undo deploy/credit-scoring-api -n credit-scoring`.

Эскалация: дежурный DevOps, при проблеме с моделью — владелец модели.

---

## HighErrorRate

Симптом: больше 5% ответов 5xx за 5 минут (по метрикам ingress-nginx).

Влияние: часть заявок возвращает ошибку, клиент не получает решение.

Диагностика:

    kubectl logs -n credit-scoring deploy/credit-scoring-api --tail=200 | grep -i error
    kubectl rollout history deploy/credit-scoring-api -n credit-scoring

Те же ошибки в Grafana (Loki) по всем подам:

    {namespace="credit-scoring"} | json | level="ERROR"

Действия:

- Если ошибки пошли после релиза — откат:
  `kubectl rollout undo deploy/credit-scoring-api -n credit-scoring`.
- Если в логах `OOMKilled` или падения по памяти — поднять `limits.memory`
  в `k8s/api-deployment.yaml`.
- Если ошибка валидации признаков (неверная схема запроса) — проверить контракт
  клиента: 23 признака, имена `PAY_0`, `BILL_AMT1` и т.д.

Эскалация: дежурный DevOps.

---

## HighLatencyP95

Симптом: p95 времени ответа POST-запросов больше 0.5 с за 5 минут.

Влияние: предсказания отдаются медленно, при нагрузке возможны таймауты.

Диагностика:

    kubectl top pods -n credit-scoring
    kubectl get hpa -n credit-scoring

Действия:

- Если CPU подов упёрся в лимит — проверить HPA: добавляет ли он реплики
  (`minReplicas: 2`, `maxReplicas: 5`, target CPU 70%).
- Если реплик уже максимум, а нагрузка держится — поднять `maxReplicas`
  в `k8s/api-hpa.yaml` или `limits.cpu` в `k8s/api-deployment.yaml`.
- Проверить, не идёт ли аномальная нагрузка (Locust, скан) по RPS в дашборде.

Эскалация: дежурный DevOps.

---

## ApiPodRestarting

Симптом: под перезапускался больше 3 раз за 15 минут.

Влияние: под нестабилен, часть запросов на него падает.

Диагностика:

    kubectl get pods -n credit-scoring
    kubectl describe pod -n credit-scoring <pod>
    kubectl logs -n credit-scoring <pod> --previous --tail=100

Действия:

- `OOMKilled` в `describe` — поднять `limits.memory` в `k8s/api-deployment.yaml`.
- Падает livenessProbe — проверить, успевает ли приложение стартовать
  (`initialDelaySeconds`), не висит ли загрузка модели.
- Ошибка в коде на старте — смотрим `--previous` логи, при необходимости откат релиза.

Эскалация: дежурный DevOps, при ошибке модели — владелец модели.

---

## ApiHighMemory

Симптом: под использует больше 85% лимита памяти дольше 3 минут.

Влияние: риск `OOMKilled` и перезапуска пода.

Диагностика:

    kubectl top pods -n credit-scoring
    kubectl describe pod -n credit-scoring <pod>

Действия:

- Поднять `limits.memory` в `k8s/api-deployment.yaml` (сейчас `512Mi`,
  под реально потребляет около 143 МБ — если дошли до 85%, значит есть утечка
  или вырос объём данных).
- Проверить логи на предмет накопления данных в памяти.

Эскалация: дежурный DevOps.
