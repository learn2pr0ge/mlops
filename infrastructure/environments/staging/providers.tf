# ключ не пишем в код: export YC_SERVICE_ACCOUNT_KEY_FILE=key.json
provider "yandex" {
  cloud_id  = var.cloud_id
  folder_id = var.folder_id
  zone      = var.default_zone
}

# helm подключается к кластеру, который создает module.kubernetes
provider "helm" {
  kubernetes = {
    host                   = module.kubernetes.external_v4_endpoint
    cluster_ca_certificate = module.kubernetes.cluster_ca_certificate
    exec = {
      api_version = "client.authentication.k8s.io/v1beta1"
      command     = "yc"
      args        = ["k8s", "create-token"]
    }
  }
}