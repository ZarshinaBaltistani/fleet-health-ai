"""Data sources: NASA C-MAPSS engine sensor data and maintenance logs.

If the real C-MAPSS files are in data/ they are used. Otherwise a synthetic
fleet with the same layout is generated, so the app runs out of the box.
Maintenance logs are always synthetic (C-MAPSS has no text data); they are
generated to match each engine's degradation so search and reports have
realistic material to work with.
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import DATA_DIR, FD, RUL_CAP

SETTINGS = [f"op_setting_{i}" for i in range(1, 4)]
SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + SENSORS
DROP_SENSORS = ["s1", "s5", "s6", "s10", "s16", "s18", "s19"]
FEATURES = [s for s in SENSORS if s not in DROP_SENSORS]

SENSOR_NAMES = {
    "s2": "LPC outlet temperature", "s3": "HPC outlet temperature",
    "s4": "LPT outlet temperature", "s7": "HPC outlet pressure",
    "s8": "Fan speed", "s9": "Core speed", "s11": "HPC static pressure",
    "s12": "Fuel flow ratio", "s13": "Corrected fan speed",
    "s14": "Corrected core speed", "s15": "Bypass ratio",
    "s17": "Bleed enthalpy", "s20": "HPT coolant bleed",
    "s21": "LPT coolant bleed",
}


def _read(path):
    df = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    return df


def _synthetic_engine(rng, unit, life, stop=None):
    """Sensors drift exponentially as the engine degrades, plus noise."""
    base = rng.normal(0, 0.15, len(SENSORS))
    direction = np.where(np.arange(len(SENSORS)) % 3 == 0, -1.0, 1.0)
    rows = []
    for c in range(1, (stop or life) + 1):
        wear = np.exp(4 * c / life) / np.exp(4)  # ~0 early, 1 at failure
        s = 100 + base + direction * 6 * wear + rng.normal(0, 0.4, len(SENSORS))
        if rng.random() < 0.01:  # occasional sensor spike / transient event
            s += rng.choice([-1, 1]) * rng.uniform(2.5, 4.0) * (rng.random(len(SENSORS)) < 0.4)
        for i, name in enumerate(SENSORS):
            if name in DROP_SENSORS:
                s[i] = 100.0
        rows.append([unit, c, 0.0, 0.0, 100.0, *s])
    return rows


def _synthetic(n_train=80, n_fleet=60, seed=7):
    rng = np.random.default_rng(seed)
    train, fleet, true_rul = [], [], []
    for u in range(1, n_train + 1):
        train += _synthetic_engine(rng, u, int(rng.integers(140, 320)))
    for u in range(1, n_fleet + 1):
        life = int(rng.integers(140, 320))
        stop = int(rng.integers(30, life - 5))
        fleet += _synthetic_engine(rng, u, life, stop)
        true_rul.append(life - stop)
    return (pd.DataFrame(train, columns=COLUMNS),
            pd.DataFrame(fleet, columns=COLUMNS),
            np.array(true_rul))


def load_engine_data():
    """Return (train, fleet, true_rul, source_name).

    train: engines run to failure (used to fit the models)
    fleet: engines still in service (what the dashboard monitors)
    """
    tr = DATA_DIR / f"train_{FD}.txt"
    te = DATA_DIR / f"test_{FD}.txt"
    ru = DATA_DIR / f"RUL_{FD}.txt"
    if tr.exists() and te.exists() and ru.exists():
        true_rul = pd.read_csv(ru, header=None)[0].values
        train, fleet, source = _read(tr), _read(te), f"NASA C-MAPSS {FD}"
    else:
        train, fleet, true_rul = _synthetic()
        source = "synthetic demo data (add C-MAPSS files to data/ for real data)"
    last = train.groupby("unit")["cycle"].transform("max")
    train["RUL"] = (last - train["cycle"]).clip(upper=RUL_CAP)
    return train, fleet, true_rul, source


HEALTHY_NOTES = [
    "Routine borescope inspection completed. No visible blade damage.",
    "Scheduled oil filter replacement. Oil analysis within limits.",
    "A-check completed. All engine parameters within normal band.",
    "Fan blade visual inspection: no nicks or erosion found.",
    "Engine wash performed to restore performance margin.",
]
WARNING_NOTES = [
    "EGT margin trending down over last flights. Monitor HPC efficiency.",
    "Slight rise in HPC outlet temperature noted during climb.",
    "Fuel flow higher than fleet average at cruise. Possible compressor fouling.",
    "Vibration on core module at upper edge of normal band. Recheck next A-check.",
    "Trend monitoring flagged gradual drop in corrected core speed.",
]
CRITICAL_NOTES = [
    "HPC degradation suspected: outlet temperature and pressure outside trend limits.",
    "Repeated exceedance of EGT limit during takeoff. Removal recommended.",
    "Borescope shows HPC blade tip erosion. Engine shop visit to be planned.",
    "High vibration alert on core module. Engine placed on watch list.",
    "Performance loss confirmed by trend analysis. Spare engine requested.",
]


def make_maintenance_logs(fleet: pd.DataFrame, health: dict, seed=11) -> pd.DataFrame:
    """Synthetic maintenance log entries whose tone follows engine health.

    health maps unit -> fraction of life used (0 = new, 1 = failed).
    """
    rng = np.random.default_rng(seed)
    start = date(2025, 1, 1)
    rows = []
    for unit, eng in fleet.groupby("unit"):
        last = int(eng["cycle"].max())
        earlier = rng.choice(np.arange(1, last), size=min(5, last - 1), replace=False)
        for cycle in sorted(earlier) + [last]:  # latest log reflects current state
            used = health.get(unit, 0.5) * cycle / last
            pool = (CRITICAL_NOTES if used > 0.8 else
                    WARNING_NOTES if used > 0.55 else HEALTHY_NOTES)
            rows.append({
                "unit": int(unit),
                "cycle": int(cycle),
                "log_date": (start + timedelta(days=int(cycle) * 2)).isoformat(),
                "text": str(rng.choice(pool)),
            })
    logs = pd.DataFrame(rows)
    logs.insert(0, "log_id", range(1, len(logs) + 1))
    return logs
