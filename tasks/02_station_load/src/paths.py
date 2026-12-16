"""Пути задачи 2 относительно расположения модулей задачи."""

from pathlib import Path

TASK_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = TASK_DIR.parents[1]

REPORTS_DIR = TASK_DIR / "reports"
LOCAL_DIR = TASK_DIR / "local"
DATA_DIR = LOCAL_DIR / "data"
MODELS_DIR = LOCAL_DIR / "models"
RESULT_DIR = LOCAL_DIR / "results"
MLFLOW_DIR = LOCAL_DIR / "mlruns"
