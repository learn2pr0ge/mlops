# отдельный аккаунт только для хранилища - DVC и MLflow
resource "yandex_iam_service_account" "storage" {
  name        = "storage-${var.environment}"
  description = "DVC и MLflow пишут в бакеты от этого аккаунта"
}

resource "yandex_resourcemanager_folder_iam_member" "storage_editor" {
  folder_id = var.folder_id
  role      = "storage.editor"
  member    = "serviceAccount:${yandex_iam_service_account.storage.id}"
}

# статический ключ (как логин/пароль) для dvc remote и mlflow
resource "yandex_iam_service_account_static_access_key" "storage" {
  service_account_id = yandex_iam_service_account.storage.id
  description        = "ключ для dvc и mlflow"
}

resource "yandex_storage_bucket" "buckets" {
  for_each = var.buckets

  bucket    = each.value
  folder_id = var.folder_id

  # старые версии файлов не удаляются - можно откатить модель
  versioning {
    enabled = true
  }
}