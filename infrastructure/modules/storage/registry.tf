resource "yandex_container_registry" "registry" {
  name      = "credit-scoring-${var.environment}"
  folder_id = var.folder_id
}