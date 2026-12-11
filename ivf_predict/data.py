"""Data sources: a synthetic IVF cohort and an adapter for the HFEA anonymised register.

The synthetic generator exists so the full pipeline is runnable and testable
without access-controlled clinical data. Its effect *directions* follow the
published literature (age is dominant, the decline steepens after ~37, more
eggs and blastocyst transfer help, previous failed cycles hurt), but the
coefficients are illustrative. Metrics on synthetic data say nothing about
real-world performance.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CAUSES = ["unexplained", "tubal", "male_factor", "ovulatory", "endometriosis"]


def make_synthetic_cohort(n: int = 20_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.normal(35.5, 4.5, n), 21, 46).round(0)
    # Ovarian reserve declines with age; AMH is log-normal.
    amh = np.exp(rng.normal(1.1 - 0.075 * (age - 30), 0.6, n)).round(2)
    afc = np.clip(rng.poisson(np.clip(4 + 4.5 * amh, 2, 40)), 0, 50)
    bmi = np.clip(rng.normal(25.5, 4.5, n), 16, 45).round(1)
    cause = rng.choice(CAUSES, n, p=[0.30, 0.15, 0.30, 0.15, 0.10])
    prev_cycles = rng.choice([0, 1, 2, 3, 4], n, p=[0.55, 0.22, 0.12, 0.07, 0.04])
    prev_live_birth = rng.random(n) < 0.12
    smoker = rng.random(n) < 0.10
    eggs = np.clip(rng.poisson(np.clip(0.55 * afc + 1, 1, 30)), 0, 40)
    blastocyst = rng.random(n) < np.clip(0.25 + 0.04 * eggs, 0, 0.9)
    frozen = rng.random(n) < 0.45
    embryos_transferred = np.where((age >= 40) & (rng.random(n) < 0.5), 2, 1)
    embryos_transferred = np.where(eggs == 0, 0, embryos_transferred)

    # Non-linear age effect: gentle until 35, steeper to 40, steepest after.
    age_term = -0.05 * (age - 30) - 0.12 * np.clip(age - 35, 0, None) - 0.15 * np.clip(age - 40, 0, None)
    logit = (
        -0.55 + age_term
        + 0.35 * np.log1p(eggs) - 0.6
        + 0.45 * blastocyst
        + 0.10 * frozen
        + 0.25 * (embryos_transferred == 2)
        + 0.35 * prev_live_birth
        - 0.18 * prev_cycles
        - 0.30 * (bmi >= 30) - 0.25 * smoker
        + np.select([cause == "tubal", cause == "endometriosis", cause == "male_factor"], [-0.15, -0.20, 0.05], 0.0)
        + rng.normal(0, 0.35, n)  # unobserved factors (embryo genetics, uterine factors)
    )
    p = 1 / (1 + np.exp(-logit))
    live_birth = (rng.random(n) < p) & (embryos_transferred > 0)

    df = pd.DataFrame({
        "age": age, "amh": amh, "afc": afc, "bmi": bmi, "cause": cause,
        "previous_ivf_cycles": prev_cycles, "previous_live_birth": prev_live_birth.astype(int),
        "smoker": smoker.astype(int), "eggs_collected": eggs, "blastocyst_transfer": blastocyst.astype(int),
        "frozen_cycle": frozen.astype(int), "embryos_transferred": embryos_transferred,
        "live_birth": live_birth.astype(int),
    })
    # Model the outcome per embryo-transfer cycle, as the HFEA reports it: cycles with
    # no transfer would make prediction trivially easy and inflate the metrics.
    return df[df["embryos_transferred"] > 0].reset_index(drop=True)


# HFEA anonymised register (https://www.hfea.gov.uk/about-us/data-research/).
# Column names differ between releases: check them against the file you download
# and edit this mapping. Age is reported in bands, so we map to band midpoints.
HFEA_COLUMNS = {
    "Patient age at treatment": "age_band",
    "Total number of previous IVF cycles": "previous_ivf_cycles",
    "Total number of previous live births - all": "previous_live_birth",
    "Fresh eggs collected": "eggs_collected",
    "Embryos transferred": "embryos_transferred",
    "Frozen cycle": "frozen_cycle",
    "Live birth occurrence": "live_birth",
}
AGE_BAND_MIDPOINTS = {"18-34": 31, "35-37": 36, "38-39": 38.5, "40-42": 41, "43-44": 43.5, "45-50": 47}


def load_hfea(path: str | Path) -> pd.DataFrame:
    raw = pd.read_csv(path) if str(path).endswith(".csv") else pd.read_excel(path)
    missing = [c for c in HFEA_COLUMNS if c not in raw.columns]
    if missing:
        raise KeyError(f"Columns not found, update HFEA_COLUMNS for this release: {missing}")
    df = raw[list(HFEA_COLUMNS)].rename(columns=HFEA_COLUMNS)
    df["age"] = df.pop("age_band").map(AGE_BAND_MIDPOINTS)
    df = df[df["embryos_transferred"].astype(str).str.isdigit()]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["previous_live_birth"] = (df["previous_live_birth"] > 0).astype(int)
    df["live_birth"] = (df["live_birth"] > 0).astype(int)
    return df.dropna(subset=["age", "live_birth"])
