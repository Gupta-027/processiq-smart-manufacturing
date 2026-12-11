"""Generate reproducible, SIMULATED injection moulding production cycles.

This is an educational simulator, not an engineering specification or a real
factory dataset. Baselines are deliberately simple: pressure and screw speed
influence power; cooling time influences duration; speed influences vibration.
Four machine offsets, independent sensor noise and a small seasonal term give
natural variation. Exactly 10% of rows receive injected anomalous behaviour.
Defects are sampled from a separate multivariate probability model; anomaly
labels are never used in that probability. Missingness is introduced last.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from config import DATA_PATH, SAMPLE_PATH, SEED, SENSOR_COLUMNS


def generate_dataset(n_cycles: int = 10_000, seed: int = SEED) -> pd.DataFrame:
    """Return a repeatable simulation with eight sensors and separate labels.

    Typical settings are 220°C, 85 MPa, 18 s cooling, 120 rpm, and 0.12%
    moisture. They are simulator assumptions, not recommended process limits.
    Four short, increasing drift episodes are spread through the chronology.
    Other anomaly types occur at randomly selected, non-overlapping cycles.
    """
    if not isinstance(n_cycles, int) or isinstance(n_cycles, bool) or n_cycles < 100:
        raise ValueError("n_cycles must be an integer of at least 100.")
    rng = np.random.default_rng(seed)
    position = np.arange(n_cycles)
    machine_number = rng.integers(0, 4, n_cycles)
    machine_offset = (machine_number - 1.5) * 0.45
    seasonal = np.sin(position * 2 * np.pi / 720)
    temperature = 220 + machine_offset + 0.7 * seasonal + rng.normal(0, 4.1, n_cycles)
    pressure = 85 + 0.35 * machine_offset + rng.normal(0, 3.1, n_cycles)
    cooling = 18 + 0.035 * (temperature - 220) + rng.normal(0, 0.75, n_cycles)
    speed = 120 + rng.normal(0, 7, n_cycles)
    vibration = 1.55 + 0.012 * (speed - 120) + rng.normal(0, 0.085, n_cycles)
    moisture = np.clip(rng.normal(0.12, 0.025, n_cycles), 0.025, 0.23)
    power = (
        16 + 0.10 * (pressure - 85) + 0.018 * (speed - 120)
        + 0.065 * (temperature - 220) + rng.normal(0, 0.25, n_cycles)
    )
    duration = 29 + 0.95 * (cooling - 18) + 0.08 * (pressure - 85) + rng.normal(0, 0.35, n_cycles)
    values = np.column_stack([temperature, pressure, cooling, vibration, power, duration, speed, moisture])
    df = pd.DataFrame(values, columns=SENSOR_COLUMNS)
    anomaly_type = np.full(n_cycles, "normal", dtype=object)
    n_anomalies = round(n_cycles * 0.10)
    n_drift = n_anomalies // 7
    drift_blocks = np.array_split(np.arange(n_drift), 4)
    drift_indices = []
    for fraction, block in zip((0.14, 0.39, 0.64, 0.89), drift_blocks):
        start = int(n_cycles * fraction)
        indices = np.arange(start, start + len(block))
        drift_indices.extend(indices.tolist())
        df.loc[indices, "temperature_c"] += np.linspace(3, 28, len(indices))
        df.loc[indices, "injection_pressure_mpa"] += np.linspace(0, 6, len(indices))
        anomaly_type[indices] = "sensor_drift"

    remaining = np.setdiff1d(position, drift_indices)
    random_indices = rng.choice(remaining, n_anomalies - n_drift, replace=False)
    groups = np.array_split(random_indices, 6)
    names = ["temperature_spike", "excessive_pressure", "abnormal_vibration", "abnormal_power", "multiple_deviations", "unusual_combination"]
    for name, indices in zip(names, groups):
        anomaly_type[indices] = name
        size = len(indices)
        if name == "temperature_spike":
            df.loc[indices, "temperature_c"] += rng.uniform(20, 38, size)
        elif name == "excessive_pressure":
            df.loc[indices, "injection_pressure_mpa"] += rng.uniform(15, 28, size)
        elif name == "abnormal_vibration":
            df.loc[indices, "vibration_mm_s"] += rng.uniform(0.65, 1.3, size)
        elif name == "abnormal_power":
            df.loc[indices, "power_consumption_kw"] += rng.uniform(3, 6, size)
        elif name == "multiple_deviations":
            df.loc[indices, "temperature_c"] += rng.uniform(12, 22, size)
            df.loc[indices, "material_moisture_pct"] += rng.uniform(0.09, 0.16, size)
            df.loc[indices, "injection_pressure_mpa"] += rng.uniform(8, 15, size)
        elif name == "unusual_combination":
            # All of these readings lie within roughly two normal marginal SDs,
            # but contradict the simulator's normal cross-sensor relationships.
            df.loc[indices, "injection_pressure_mpa"] = rng.uniform(88, 90, size)
            df.loc[indices, "power_consumption_kw"] = rng.uniform(15.0, 15.3, size)
            df.loc[indices, "cooling_time_sec"] = rng.uniform(18.7, 19.2, size)
            df.loc[indices, "cycle_duration_sec"] = rng.uniform(27.6, 28.2, size)

    # A separate stochastic quality mechanism allows normal defects and
    # non-defective anomalies. Sensor noise in this logit adds irreducible error.
    log_odds = (
        -3.6 + 0.13 * np.maximum(df["temperature_c"] - 226, 0)
        + 20 * np.maximum(df["material_moisture_pct"] - 0.13, 0)
        + 0.065 * np.maximum(df["injection_pressure_mpa"] - 91, 0)
        + 1.0 * np.maximum(df["vibration_mm_s"] - 1.8, 0)
        + 0.35 * np.maximum(17 - df["cooling_time_sec"], 0)
        + rng.normal(0, 0.4, n_cycles)
    )
    defect_probability = 0.018 + 0.94 * expit(log_odds)
    defects = (rng.random(n_cycles) < defect_probability).astype(int)
    missing_mask = rng.random((n_cycles, len(SENSOR_COLUMNS))) < 0.003
    df = df.mask(missing_mask)
    df.insert(0, "machine_id", [f"IM-{number + 1:02d}" for number in machine_number])
    df.insert(0, "timestamp", pd.date_range("2025-01-01", periods=n_cycles, freq="2min"))
    df.insert(0, "cycle_id", [f"C{number + 1:06d}" for number in position])
    df["is_anomaly"] = (anomaly_type != "normal").astype(int)
    df["is_defective"] = defects
    df["anomaly_type"] = anomaly_type
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=DATA_PATH.parent)
    args = parser.parse_args()
    dataset = generate_dataset(args.rows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(args.output_dir / DATA_PATH.name, index=False)
    # Include a representative mixture, without any target or anomaly-type data.
    sample = dataset.sample(n=min(30, len(dataset)), random_state=args.seed).drop(columns=["is_anomaly", "is_defective", "anomaly_type"])
    sample.to_csv(args.output_dir / SAMPLE_PATH.name, index=False)
    print(f"Saved {len(dataset):,} simulated cycles to {args.output_dir / DATA_PATH.name}")
    print(f"Anomalies: {dataset.is_anomaly.mean():.1%}; defects: {dataset.is_defective.mean():.1%}")


if __name__ == "__main__":
    main()
