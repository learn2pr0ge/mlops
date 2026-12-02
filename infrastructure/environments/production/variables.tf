#=========== main ==============
variable "cloud_id" {
  description = "The cloud ID"
  type        = string
}
variable "folder_id" {
  description = "The folder ID"
  type        = string
}
variable "default_zone" {
  description = "The default zone"
  type        = string
  default     = "ru-central1-a"
}
variable "environment" {
  type = string
}

#=========== network ==============
variable "subnets" {
  description = "Subnets for k8s"
}
variable "white_ips_for_master" {
  type = list(string)
}

#=========== kubernetes ==============
variable "master_version" {
  type = string
}
variable "node_groups" {
  description = "Parameters of Kubernetes node groups."
}

#=========== storage ==============
variable "buckets" {
  type = map(string)
}

#=========== monitoring ==============
variable "grafana_admin_password" {
  type      = string
  sensitive = true
}