resource "yandex_kubernetes_cluster" "k8s-regional" {
  name                    = var.cluster_name
  network_id              = var.network_id
  release_channel         = var.release_channel
  network_policy_provider = var.network_policy_provider
  service_account_id      = yandex_iam_service_account.myaccount.id
  node_service_account_id = yandex_iam_service_account.myaccount.id

  master {
    version            = var.master_version
    public_ip          = var.master_public_ip
    security_group_ids = var.master_security_group_ids

    # 1 подсеть -> зональный мастер (staging), 3 подсети -> региональный (production)
    dynamic "master_location" {
      for_each = var.master_subnets
      content {
        zone      = master_location.value["zone"]
        subnet_id = master_location.value["subnet_id"]
      }
    }

    maintenance_policy {
      auto_upgrade = true
    }
  }

  kms_provider {
    key_id = yandex_kms_symmetric_key.kms-key.id
  }

  # сначала роли, потом кластер - иначе кластеру не хватит прав
  depends_on = [
    yandex_resourcemanager_folder_iam_member.sa_roles,
  ]
}