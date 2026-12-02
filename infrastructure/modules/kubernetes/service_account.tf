resource "yandex_iam_service_account" "myaccount" {
  name        = var.service_account_name
  description = "K8S regional service account"
}

locals {
  sa_roles = [
    "k8s.clusters.agent",
    "vpc.publicAdmin",
    "load-balancer.admin",
    "container-registry.images.puller",
  ]
}

resource "yandex_resourcemanager_folder_iam_member" "sa_roles" {
  for_each = toset(local.sa_roles)

  folder_id = var.folder_id
  role      = each.value
  member    = "serviceAccount:${yandex_iam_service_account.myaccount.id}"
}

# Ключ шифрования секретов k8s (пароли, токены)
resource "yandex_kms_symmetric_key" "kms-key" {
  name              = var.kms_provider_key_name
  default_algorithm = "AES_128"
  rotation_period   = "8760h" # 1 год
}