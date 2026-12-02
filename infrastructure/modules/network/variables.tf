#=========== network ==============
variable "network_name" {
  description = "The name of main network"
  type        = string
}

#=========== subnet ==============
variable "subnets" {
  description = "Subnets for k8s"
  type = map(list(object({
    name = string,
    zone = string,
    cidr = list(string)
  })))

  # ru-central1-c выведена из эксплуатации, вместо нее ru-central1-d
  validation {
    condition = alltrue([
      for i in keys(var.subnets) : alltrue([
        for j in lookup(var.subnets, i) :
        contains(["ru-central1-a", "ru-central1-b", "ru-central1-d"], j.zone)
      ])
    ])
    error_message = "Error! Zones not supported!"
  }
}

variable "white_ips_for_master" {
  description = "IP, с которых можно ходить в API k8s (свой IP/32)"
  type        = list(string)

  validation {
    condition     = alltrue([for ip in var.white_ips_for_master : can(cidrhost(ip, 0))])
    error_message = "Error! Нужен CIDR, например 1.2.3.4/32"
  }
}
