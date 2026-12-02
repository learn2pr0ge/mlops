output "cluster_id" { value = yandex_kubernetes_cluster.k8s-regional.id }
output "cluster_name" { value = yandex_kubernetes_cluster.k8s-regional.name }
output "external_v4_endpoint" { value = yandex_kubernetes_cluster.k8s-regional.master[0].external_v4_endpoint }
output "service_account_id" { value = yandex_iam_service_account.myaccount.id }
output "node_group_ids" {
  value = { for k, v in yandex_kubernetes_node_group.my_node_groups : k => v.id }
}

output "cluster_ca_certificate" { value = yandex_kubernetes_cluster.k8s-regional.master[0].cluster_ca_certificate }
