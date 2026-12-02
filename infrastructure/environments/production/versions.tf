terraform {
  required_version = ">= 1.6.3"

  required_providers {
    yandex = {
      source = "yandex-cloud/yandex"
    }
    helm = {
      source = "hashicorp/helm"
    }
  }

  # state лежит в Object Storage, в backend нельзя использовать переменные
  backend "s3" {
    endpoints = {
      s3 = "https://storage.yandexcloud.net"
    }
    bucket                      = "credit-scoring-tfstate"
    region                      = "ru-central1"
    key                         = "production/terraform.tfstate"
    skip_region_validation      = true
    skip_credentials_validation = true
    skip_requesting_account_id  = true
    skip_s3_checksum            = true
  }
}