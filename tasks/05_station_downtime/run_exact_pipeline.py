"""Запуск прежнего настраиваемого пайплайна точных нулей."""

from pathlib import Path
import sys

from station_downtime.pipeline import main


if __name__ == "__main__":
    task = Path(__file__).resolve().parent
    repository = task.parents[1]
    if "--data" not in sys.argv:
        sys.argv.extend(["--data", str(repository / "data/processed/sessions.parquet")])
    if "--output" not in sys.argv:
        sys.argv.extend(["--output", str(task / "artifacts/configurable_downtime")])
    main()
