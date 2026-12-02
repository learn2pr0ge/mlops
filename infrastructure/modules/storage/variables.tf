variable "folder_id" {
  description = "The folder ID"
  type        = string
}
variable "environment" {
  description = "staging или production"
  type        = string
}
variable "buckets" {
  description = "Бакеты: ключ - назначение, значение - имя"
  type        = map(string)
}