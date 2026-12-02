cloud_id    = "<CLOUD_ID>"
folder_id   = "<FOLDER_ID>"
environment = "staging"

# staging - одна зона, зональный мастер, дешевле
subnets = {
  "k8s_masters" = [
    { name = "k8s_master_zone_a", zone = "ru-central1-a", cidr = ["10.1.1.0/28"] },
  ],
  "k8s_workers" = [
    { name = "k8s_worker_zone_a", zone = "ru-central1-a", cidr = ["10.1.4.0/24"] },
  ],
}

white_ips_for_master = ["1.2.3.4/32"] # свой IP: curl ifconfig.me

master_version = "1.34"

node_groups = {
  cpu-nodes = {
    platform_id    = "standard-v3"
    cores          = 2
    memory         = 4
    boot_disk_type = "network-ssd"
    boot_disk_size = 32
    zone           = "ru-central1-a"
    preemptible    = true
    auto_scale     = { min = 1, max = 3, initial = 1 }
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
    auto_scale     = { min = 0, max = 1, initial = 0 }
  }
}

buckets = {
  dvc    = "credit-scoring-dvc-staging"
  mlflow = "credit-scoring-mlflow-staging"
}