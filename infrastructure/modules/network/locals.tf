locals {
  # map(list(object)) -> плоский list(object), чтобы сделать for_each
  subnet_array = flatten([for k, v in var.subnets : [for j in v : {
    name = j.name
    zone = j.zone
    cidr = j.cidr
  }]])
  cluster_cidrs = flatten([
    for v in concat(var.subnets["k8s_masters"], var.subnets["k8s_workers"]) : v.cidr
  ])
}