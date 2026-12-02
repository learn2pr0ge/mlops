terraform {
  required_version = ">= 1.6.3"

  required_providers {
    helm = {
      source = "hashicorp/helm"
    }
  }
}