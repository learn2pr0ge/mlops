cloud_id    = "<CLOUD_ID>"
folder_id   = "<FOLDER_ID>"
environment = "production"

# production - три зоны, региональный мастер (отказоустойчивый)
subnets = {
  "k8s_masters" = [
    { name = "k8s_master_zone_a", zone = "ru-central1-a", cidr = ["10.2.1.0/28"] },
    { name = "k8s_master_zone_b", zone = "ru-central1-b", cidr = ["10.2.2.0/28"] },
    { name = "k8s_master_zone_d", zone = "ru-central1-d", cidr = ["10.2.3.0/28"] },
  ],
  "k8s_workers" = [
    { name = "k8s_worker_zone_a", zone = "ru-central1-a", cidr = ["10.2.4.0/24"] },
    { name = "k8s_worker_zone_b", zone = "ru-central1-b", cidr = ["10.2.5.0/24"] },
    { name = "k8s_worker_zone_d", zone = "ru-central1-d", cidr = ["10.2.6.0/24"] },
  ],
}

white_ips_for_master = ["1.2.3.4/32"] # свой IP и IP CI

master_version = "1.34"

node_groups = {
  cpu-nodes-a = {
    platform_id    = "standard-v3"
    cores          = 4
    memory         = 8
    boot_disk_type = "network-ssd"
    boot_disk_size = 64
    zone           = "ru-central1-a"
    auto_scale     = { min = 1, max = 5, initial = 2 }
  }
  cpu-nodes-b = {
    platform_id    = "standard-v3"
    cores          = 4
    memory         = 8
    boot_disk_type = "network-ssd"
    boot_disk_size = 64
    zone           = "ru-central1-b"
    auto_scale     = { min = 1, max = 5, initial = 1 }
  }
  gpu-nodes = {
    platform_id    = "standard-v3-t4"
    cores          = 4
    memory         = 16
    gpus           = 1
    boot_disk_type = "network-ssd"
    boot_disk_size = 64
    zone           = "ru-central1-a"
    preemptible    = true
    node_labels    = { workload = "gpu" }
    node_taints    = ["nvidia.com/gpu=true:NoSchedule"]
    auto_scale     = { min = 0, max = 2, initial = 0 }
  }
}

buckets = {
  dvc    = "credit-scoring-dvc-production"
  mlflow = "credit-scoring-mlflow-production"
}