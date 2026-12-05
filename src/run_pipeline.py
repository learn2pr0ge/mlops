from pathlib import Path
import subprocess
import sys

root_path = Path(__file__).resolve().parent.parent


# Модули для запуска через python -m
scripts = [
    "src.data.make_dataset",
    "src.features.build_features",
    "src.data.validation",
    "src.models.train",
    "src.models.nn",
]


def run_script(script):
    try:
        result = subprocess.run([sys.executable, "-m", script], cwd=root_path)
        return result.returncode
    except FileNotFoundError:
        print("Модуль не найден")
        sys.exit(1)


def main():
    for script in scripts:
        code = run_script(script)
        if code != 0:
            print(f"{script} завершился с кодом {code}. Останавливаю работу")
            sys.exit(1)
    print("Pipeline обработки данных выполнен успешно")
    return True


if __name__ == "__main__":
    main()
