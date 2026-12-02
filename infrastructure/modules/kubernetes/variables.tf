#=========== main ==============
variable "folder_id" {
  description = "The folder ID"
  type        = string
}

#=========== service_account ==============
variable "service_account_name" {
  description = "Имя сервисного аккаунта кластера"
  type        = string
}
variable "kms_provider_key_name" {
  description = "Имя KMS-ключа для шифрования секретов k8s"
  type        = string
}

#=========== network (outputs модуля network) ==============
variable "network_id" {
  description = "ID сети из модуля network"
  type        = string
}
variable "master_subnets" {
  description = "Подсети мастеров: [{subnet_id, zone}, ...]"
  type = list(object({
    subnet_id = string,
    zone      = string
  }))

  validation {
    condition     = contains([1, 3], length(var.master_subnets))
    error_message = "Error! Нужна 1 подсеть (зональный мастер) или 3 (региональный)"
  }
}
variable "master_security_group_ids" {
  description = "Группы безопасности мастера"
  type        = list(string)
}

#=========== cluster ==============
variable "cluster_name" {
  type = string
}
variable "master_version" {
  description = "Версия k8s, список: yc managed-kubernetes list-versions"
  type        = string
  default     = "1.34"
}
variable "release_channel" {
  description = "RAPID, REGULAR или STABLE"
  type        = string
  default     = "REGULAR"
}
variable "network_policy_provider" {
  description = "Possible values: CALICO."
  type        = string
  default     = "CALICO"
}
variable "master_public_ip" {
  type    = bool
  default = true
}

#=========== node_groups ==============
variable "worker_subnets" {
  description = "Подсети воркеров: [{subnet_id, zone}, ...]"
  type = list(object({
    subnet_id = string,
    zone      = string
  }))
}
variable "worker_security_group_ids" {
  description = "Группы безопасности нод"
  type        = list(string)
}
variable "node_groups" {
  description = "Parameters of Kubernetes node groups."
  default     = {}
}