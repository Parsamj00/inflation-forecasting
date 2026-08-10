"""
Central path configuration for the inflation forecasting pipeline.

All scripts import from here instead of hardcoding paths, so the project
runs on any machine as long as the folder structure below is respected.

    project_root/
        data/
            raw/                <- place "Data Source.xlsx" here (not included, see README)
            processed/          <- intermediate outputs land here automatically
        reports/                <- generated PDF reports and plots land here automatically
        src/
            ...
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Pipeline file names
RAW_SOURCE_FILE = DATA_RAW_DIR / "Data Source.xlsx"
MERGED_DATA_FILE = DATA_PROCESSED_DIR / "merged_data.xlsx"
MERGED_DATA_CORR_READY_FILE = DATA_PROCESSED_DIR / "merged_data_corr_ready.xlsx"
CORR_MATRIX_FILE = DATA_PROCESSED_DIR / "corr_matrix.xlsx"
MODEL_INPUT_FILE = DATA_PROCESSED_DIR / "transformed_for_inflation_model.xlsx"
