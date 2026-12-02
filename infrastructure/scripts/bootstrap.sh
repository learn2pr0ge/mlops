#!/bin/bash
# Запускается ОДИН раз до первого terraform init.
# Создает бакет для terraform state и ключ доступа к нему.
# Нужен настроенный yc (yc init).
set -e

BUCKET=credit-scoring-tfstate
SA=tfstate-sa
FOLDER_ID=$(yc config get folder-id)

# 1. сервисный аккаунт только для state
yc iam service-account create --name $SA
yc resource-manager folder add-access-binding $FOLDER_ID \
  --role storage.editor \
  --service-account-name $SA

# 2. бакет (по умолчанию закрытый) + версионирование,
#    чтобы можно было откатить испорченный state
yc storage bucket create --name $BUCKET
yc storage bucket update --name $BUCKET --versioning versioning-enabled

# 3. статический ключ - его значения нужны для terraform init
yc iam access-key create --service-account-name $SA

echo "Сохрани key_id и secret из вывода выше, затем:"
echo "  export AWS_ACCESS_KEY_ID=<key_id>"
echo "  export AWS_SECRET_ACCESS_KEY=<secret>"
echo "  cd infrastructure/environments/staging && terraform init"