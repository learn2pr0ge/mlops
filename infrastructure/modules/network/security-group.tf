resource "yandex_vpc_security_group" "internal" {
  name        = "${var.network_name}-internal"
  description = "Managed by terraform"
  network_id  = yandex_vpc_network.mynet.id
  labels      = { firewall = "yc_internal" }

  ingress {
    protocol          = "ANY"
    description       = "self"
    predefined_target = "self_security_group"
    from_port         = 0
    to_port           = 65535
  }

  ingress {
    protocol       = "ANY"
    description    = "pod-pod / service-service по CIDR подсетей кластера"
    v4_cidr_blocks = local.cluster_cidrs
    from_port      = 0
    to_port        = 65535
  }

  ingress {
    protocol          = "TCP"
    description       = "health checks от балансировщика Yandex"
    predefined_target = "loadbalancer_healthchecks"
    from_port         = 0
    to_port           = 65535
  }

  egress {
    protocol       = "ANY"
    description    = "выход в интернет (образы, пакеты)"
    v4_cidr_blocks = ["0.0.0.0/0"]
    from_port      = 0
    to_port        = 65535
  }
}

resource "yandex_vpc_security_group" "k8s_master" {
  name        = "${var.network_name}-k8s-master"
  description = "Managed by terraform"
  network_id  = yandex_vpc_network.mynet.id
  labels      = { firewall = "k8s-master" }

  ingress {
    protocol       = "TCP"
    description    = "access to api k8s"
    v4_cidr_blocks = var.white_ips_for_master
    port           = 443
  }

  ingress {
    protocol       = "TCP"
    description    = "access to api k8s"
    v4_cidr_blocks = var.white_ips_for_master
    port           = 6443
  }
}

resource "yandex_vpc_security_group" "k8s_worker" {
  name        = "${var.network_name}-k8s-worker"
  description = "Managed by terraform"
  network_id  = yandex_vpc_network.mynet.id
  labels      = { firewall = "k8s-worker" }

  ingress {
    protocol       = "TCP"
    description    = "NodePort для сервисов через балансировщик"
    v4_cidr_blocks = ["0.0.0.0/0"]
    from_port      = 30000
    to_port        = 32767
  }

  ingress {
    protocol       = "TCP"
    description    = "ssh только со своего IP"
    v4_cidr_blocks = var.white_ips_for_master
    port           = 22
  }
}