"""Подключение пакета задачи и общей подготовки данных для pytest."""

import sys
from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = TASK_DIR.parents[1]

for directory in (PROJECT_DIR, TASK_DIR):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
