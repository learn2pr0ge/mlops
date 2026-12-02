module "network" {
  source = "../../modules/network"

  network_name         = "credit-scoring-${var.environment}"
  subnets              = var.subnets
  white_ips_for_master = var.white_ips_for_master
}

module "kubernetes" {
  source = "../../modules/kubernetes"

  folder_id             = var.folder_id
  service_account_name  = "k8s-${var.environment}"
  kms_provider_key_name = "k8s-kms-${var.environment}"
  cluster_name          = "credit-scoring-${var.environment}"
  master_version        = var.master_version
  node_groups           = var.node_groups

  # outputs модуля network входы модуля kubernetes
  network_id                = module.network.network_id
  master_subnets            = module.network.k8s_masters_subnet_info
  worker_subnets            = module.network.k8s_workers_subnet_info
  master_security_group_ids = [module.network.sg_internal, module.network.sg_k8s_master]
  worker_security_group_ids = [module.network.sg_internal, module.network.sg_k8s_worker]
}

module "storage" {
  source = "../../modules/storage"

  folder_id   = var.folder_id
  environment = var.environment
  buckets     = var.buckets
}

module "monitoring" {
  source = "../../modules/monitoring"

  grafana_admin_password = var.grafana_admin_password


  depends_on = [module.kubernetes]
}