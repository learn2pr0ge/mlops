# Infrastructure (Terraform, Yandex Cloud)

Инфраструктура описана кодом, но **`terraform apply` не выполнялся** —
проект разворачивается локально (minikube). Код проверен без облака:
`terraform fmt -check` и `terraform validate` во всех папках
(`bash infrastructure/scripts/check.sh`).

## Структура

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
└── scripts/
    ├── bootstrap.sh  # один раз: бакет для state
    └── check.sh      # fmt + validate без облака
```

## Как модули связаны

```mermaid
flowchart LR
  ENV[environments/staging] --> NET[network]
  ENV --> K8S[kubernetes]
  ENV --> ST[storage]
  ENV --> MON[monitoring]
  NET -- network_id, subnets, sg --> K8S
  K8S -- endpoint, ca_cert --> MON
```

## Staging и production

| | staging | production |
|---|---|---|
| Мастер | 1 зона | 3 зоны (a, b, d) |
| CPU-ноды | 1 группа, прерываемые | 2 группы в разных зонах |
| GPU-ноды (T4) | 0–1 | 0–2 |
| Сеть | 10.1.0.0/16 | 10.2.0.0/16 |
| State | `staging/terraform.tfstate` | `production/terraform.tfstate` |

## Как запустить в облаке

```bash
# 1. один раз: бакет для state
bash infrastructure/scripts/bootstrap.sh

# 2. ключи - только через переменные окружения
export YC_SERVICE_ACCOUNT_KEY_FILE=key.json
export AWS_ACCESS_KEY_ID=...           # ключ от бакета state
export AWS_SECRET_ACCESS_KEY=...
export TF_VAR_grafana_admin_password=...

# 3. staging
cd infrastructure/environments/staging
terraform init
terraform plan -out tfplan
terraform apply tfplan

# 4. доступ к кластеру
yc managed-kubernetes cluster get-credentials credit-scoring-staging --external
kubectl get nodes
```

## Безопасность

- Ключи и пароли не лежат в git: только переменные окружения (`.gitignore`).
- У каждого сервисного аккаунта узкие роли вместо `editor`.
- API кластера и SSH доступны только с IP из `white_ips_for_master`.
- Секреты k8s шифруются ключом KMS.
- State лежит в закрытом бакете с версионированием.
- Включён `network_policy_provider = CALICO` для NetworkPolicy.