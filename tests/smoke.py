"""Smoke-тест для проверки API после развёртывания в Kubernetes"""

import argparse
import sys
import time

import requests


def wait_for_api(url: str, timeout_sec: int = 300, check_interval: int = 5) -> bool:
    """Ждём, пока API станет доступен на эндпоинте /healthcheck"""
    start_time = time.time()
    while time.time() - start_time < timeout_sec:
        try:
            response = requests.get(f"{url}/healthcheck", timeout=5)
            if response.status_code == 200:
                elapsed = int(time.time() - start_time)
                print(f"API доступен (ждали {elapsed}с): {url}/healthcheck")
                return True
        except requests.RequestException:
            elapsed = int(time.time() - start_time)
            print(f"Ждём API ({elapsed}с)...")
            time.sleep(check_interval)

    print(f"API недоступен после {timeout_sec}с")
    return False


def test_health(url: str) -> bool:
    """Проверяем эндпоинт /healthcheck"""
    try:
        response = requests.get(f"{url}/healthcheck", timeout=10)
        if response.status_code == 200:
            print("OK: /healthcheck эндпоинт работает")
            return True
        else:
            print(f"FAIL: /healthcheck вернул статус {response.status_code}")
            return False
    except Exception as e:
        print(f"FAIL: /healthcheck ошибка: {e}")
        return False


def test_predict(url: str) -> bool:
    """Проверяем эндпоинт /predict с тестовыми данными (23 признака)"""
    # Тестовый клиент с 23 признаками
    test_data = {
        "LIMIT_BAL": 50000.0,
        "AGE": 35,
        "PAY_0": -1,
        "PAY_2": -1,
        "PAY_3": -1,
        "PAY_4": -1,
        "PAY_5": -1,
        "PAY_6": -1,
        "BILL_AMT1": 15000.0,
        "BILL_AMT2": 15000.0,
        "BILL_AMT3": 15000.0,
        "BILL_AMT4": 15000.0,
        "BILL_AMT5": 15000.0,
        "BILL_AMT6": 15000.0,
        "PAY_AMT1": 5000.0,
        "PAY_AMT2": 5000.0,
        "PAY_AMT3": 5000.0,
        "PAY_AMT4": 5000.0,
        "PAY_AMT5": 5000.0,
        "PAY_AMT6": 5000.0,
        "MARRIAGE": 1,
        "EDUCATION": 2,
        "SEX": 2,
    }

    try:
        response = requests.post(
            f"{url}/predict",
            json=test_data,
            timeout=10,
            headers={"Content-Type": "application/json"},
        )

        if response.status_code == 200:
            data = response.json()
            # Проверяем структуру ответа
            if "default" in data and "probability" in data:
                prob = data["probability"]
                decision = "дефолт" if data["default"] else "норма"
                print(f"OK: /predict работает (решение={decision}, " f"вероятность={prob:.4f})")
                return True
            else:
                print(f"FAIL: /predict: неверная структура ответа: {data}")
                return False
        else:
            print(f"FAIL: /predict вернул статус {response.status_code}")
            return False

    except Exception as e:
        print(f"FAIL: /predict ошибка: {e}")
        return False


def main() -> int:
    """Запуск smoke-тестов"""
    parser = argparse.ArgumentParser(description="Smoke-тест API кредитного скоринга")
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="URL API (default: http://localhost:8000)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Таймаут ожидания API в секундах (default: 300)",
    )
    args = parser.parse_args()

    print(f"\nSmoke-тест API: {args.url}\n")

    # Шаг 1: ждём пока API поднялся
    print("1. Ожидание доступности API...")
    if not wait_for_api(args.url, timeout_sec=args.timeout):
        print("FAIL: API недоступен")
        return 1

    # Шаг 2: проверяем /healthcheck
    print("\n2. Проверка /healthcheck эндпоинта...")
    if not test_health(args.url):
        print("FAIL: /healthcheck тест провалился")
        return 1

    # Шаг 3: проверяем /predict
    print("\n3. Проверка /predict эндпоинта...")
    if not test_predict(args.url):
        print("FAIL: /predict тест провалился")
        return 1

    print("\nУспех: все smoke-тесты пройдены\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
