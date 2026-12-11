"""Shared paths and sensor definitions for the local ProcessIQ demonstration."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "manufacturing_data.csv"
SAMPLE_PATH = ROOT_DIR / "data" / "sample_prediction.csv"
MODEL_PATH = ROOT_DIR / "models" / "processiq.joblib"
REPORTS_DIR = ROOT_DIR / "reports"
SEED = 42

# This explicit allow-list is the boundary that prevents target leakage.
SENSOR_COLUMNS = [
    "temperature_c",
    "injection_pressure_mpa",
    "cooling_time_sec",
    "vibration_mm_s",
    "power_consumption_kw",
    "cycle_duration_sec",
    "rotational_speed_rpm",
    "material_moisture_pct",
]
SENSOR_LABELS = {
    "temperature_c": "Temperature",
    "injection_pressure_mpa": "Injection pressure",
    "cooling_time_sec": "Cooling time",
    "vibration_mm_s": "Vibration",
    "power_consumption_kw": "Power consumption",
    "cycle_duration_sec": "Cycle duration",
    "rotational_speed_rpm": "Rotational speed",
    "material_moisture_pct": "Material moisture",
}
SENSOR_UNITS = {
    "temperature_c": "°C",
    "injection_pressure_mpa": "MPa",
    "cooling_time_sec": "s",
    "vibration_mm_s": "mm/s",
    "power_consumption_kw": "kW",
    "cycle_duration_sec": "s",
    "rotational_speed_rpm": "rpm",
    "material_moisture_pct": "%",
}
TARGET_COLUMNS = ["is_anomaly", "is_defective", "anomaly_type"]
METADATA_COLUMNS = ["cycle_id", "timestamp", "machine_id"]
