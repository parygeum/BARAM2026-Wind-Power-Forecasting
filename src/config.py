"""Project-wide paths, constants, and locked decisions (D001-D023)."""
from pathlib import Path

# Directories
ROOT_DIR = Path(r"C:\WIndAi")
TRAIN_DIR = ROOT_DIR / "train"
TEST_DIR = ROOT_DIR / "test"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
SUBMISSIONS_DIR = ROOT_DIR / "submissions"
LOGS_DIR = ROOT_DIR / "logs"

# Read-only raw files
TRAIN_LABELS_PATH = TRAIN_DIR / "train_labels.csv"
LDAPS_TRAIN_PATH = TRAIN_DIR / "ldaps_train.csv"
GFS_TRAIN_PATH = TRAIN_DIR / "gfs_train.csv"
SCADA_VESTAS_PATH = TRAIN_DIR / "scada_vestas_train.csv"
SCADA_UNISON_PATH = TRAIN_DIR / "scada_unison_train.csv"
LDAPS_TEST_PATH = TEST_DIR / "ldaps_test.csv"
GFS_TEST_PATH = TEST_DIR / "gfs_test.csv"
SAMPLE_SUBMISSION_PATH = ROOT_DIR / "sample_submission.csv"
INFO_XLSX_PATH = ROOT_DIR / "info.xlsx"

# Target groups and capacities (D001, D006)
TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
CAPACITY_KWH = {
    "kpx_group_1": 21600.0,
    "kpx_group_2": 21600.0,
    "kpx_group_3": 21000.0,
}
GROUP_MANUFACTURER = {
    "kpx_group_1": "VESTAS",
    "kpx_group_2": "VESTAS",
    "kpx_group_3": "UNISON",
}
GROUP_TURBINES = {
    "kpx_group_1": [f"vestas_wtg{i:02d}" for i in range(1, 7)],
    "kpx_group_2": [f"vestas_wtg{i:02d}" for i in range(7, 13)],
    "kpx_group_3": [f"unison_wtg{i:02d}" for i in range(1, 6)],
}

# Label / SCADA scale factors (D018: only for converting SCADA estimates -> label scale)
SCADA_TO_LABEL_FACTOR = {
    "kpx_group_1": 0.986,
    "kpx_group_2": 0.989,
    "kpx_group_3": 1.000,
}

# Official metric parameters (D001)
EVAL_MIN_RATIO = 0.10  # actual >= 10% of capacity
FICR_TIER1_ERR = 0.06  # <= 6% -> price 4
FICR_TIER2_ERR = 0.08  # <= 8% -> price 3
FICR_TIER1_PRICE = 4.0
FICR_TIER2_PRICE = 3.0
FICR_MAX_PRICE = 4.0

# Data cleaning thresholds (I001, D017, I019, I007)
VESTAS_POWER_MIN = -50.0
VESTAS_POWER_MAX = 5000.0
UNISON_POWER_MAX = 840.0
LDAPS_DROP_CONST_COLS = ["surface_0_lsm"]

# Outage flag thresholds (I008, I026, I027)
OUTAGE_HIGH_WS_MS = 6.0  # wind speed >= 6 m/s with ~0 output -> outage/curtailment
PARTIAL_OUTAGE_WS_MS = 6.0
PARTIAL_OUTAGE_POWER_KWH10M = 1.0  # turbine 10-min power <= 1 kWh at high wind

# Validation parameters (D020)
HOLDOUT_START = "2024-01-01 01:00:00"
MONTHLY_CV_START = "2023-01-01 01:00:00"
PURGE_HOURS = 48
RANDOM_SEED = 42
