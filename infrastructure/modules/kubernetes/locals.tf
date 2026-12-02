locals {

  worker_subnet_list = zipmap(
    [for s in var.worker_subnets : s.zone],
    [for s in var.worker_subnets : s.subnet_id]
  )
}