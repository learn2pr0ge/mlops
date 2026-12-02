resource "yandex_vpc_network" "mynet" {
  name = var.network_name
}

# одна подсеть через for_each вместо шести ресурсов
resource "yandex_vpc_subnet" "subnet-main" {
  for_each = { for k, v in local.subnet_array : v.name => v }

  network_id     = yandex_vpc_network.mynet.id
  v4_cidr_blocks = each.value.cidr
  zone           = each.value.zone
  name           = "${var.network_name}-${each.value.name}"
}