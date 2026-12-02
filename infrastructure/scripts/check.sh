#!/bin/bash
# Проверка terraform без облака: формат + синтаксис во всех папках.
# Запуск из корня проекта: bash infrastructure/scripts/check.sh
set -e

terraform fmt -check -recursive infrastructure

for dir in infrastructure/modules/* infrastructure/environments/*; do
  echo "== $dir"
  terraform -chdir=$dir init -backend=false -input=false > /dev/null
  terraform -chdir=$dir validate
done

echo "Все проверки terraform прошли"