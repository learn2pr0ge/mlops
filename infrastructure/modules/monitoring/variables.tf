variable "namespace" {
  description = "Namespace для prometheus и grafana"
  type        = string
  default     = "monitoring"
}
variable "grafana_admin_password" {
  description = "Пароль admin в Grafana"
  type        = string
  sensitive   = true
}