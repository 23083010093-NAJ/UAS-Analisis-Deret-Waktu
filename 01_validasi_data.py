"""Tahap 0-1: validate the compiled BPS series and write the clean copy.

Cross-check: rebuild BPS-published % changes from the index values.
A wrongly-read PDF column would break these checks.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
RAW = ROOT / "data/raw/ihk_surabaya_raw.csv"
CLEAN = ROOT / "data/processed/ihk_surabaya_clean.csv"

# Published by BPS in tables/pages separate from the index values (see data/source_log.md).
MTM_PUBLISHED = {  # Lampiran 4 of each annual publication; Jan 2024 skipped (needs Dec 2023)
    2024: [None, 0.45, 0.60, 0.52, -0.21, -0.37, 0.10, -0.08, -0.11, 0.11, 0.19, 0.44],
    2025: [-0.72, -0.53, 1.30, 1.09, -0.22, 0.36, 0.19, -0.07, 0.17, 0.35, 0.21, 0.80],
}
YOY_PUBLISHED_2026 = [3.54, 5.11, 3.91, 3.17, 3.77, 3.88, 3.45, 3.62, 3.68]  # BRS headlines Jan-Sep 2026
TOL = 0.02  # percentage points; BPS rounds the index to 2 decimals

df = pd.read_csv(RAW, dtype={"tanggal": str})
df["tanggal"] = pd.to_datetime(df["tanggal"], format="%Y-%m")
df["ihk_umum"] = pd.to_numeric(df["ihk_umum"], errors="raise")
df = df.sort_values("tanggal").reset_index(drop=True)

expected = pd.date_range("2024-01-01", "2026-09-01", freq="MS")
assert df["tanggal"].is_unique, "duplicate months"
assert df["ihk_umum"].notna().all(), "missing values"
missing = expected.difference(df["tanggal"])
assert missing.empty, f"missing months: {list(missing.strftime('%Y-%m'))}"
assert df["ihk_umum"].between(90, 130).all(), "index outside plausible range for base 2022=100"

s = df.set_index("tanggal")["ihk_umum"]
mtm = (s.pct_change() * 100).round(2)
yoy = (s.pct_change(12) * 100).round(2)

errors = []
for year, vals in MTM_PUBLISHED.items():
    for m, pub in enumerate(vals, 1):
        if pub is not None:
            got = mtm[pd.Timestamp(year, m, 1)]
            if abs(got - pub) > TOL:
                errors.append(f"m-to-m {year}-{m:02d}: computed {got}, BPS {pub}")
for m, pub in enumerate(YOY_PUBLISHED_2026, 1):
    got = yoy[pd.Timestamp(2026, m, 1)]
    if abs(got - pub) > TOL:
        errors.append(f"y-on-y 2026-{m:02d}: computed {got}, BPS {pub}")
assert not errors, "\n".join(errors)

CLEAN.parent.mkdir(parents=True, exist_ok=True)
df.assign(tanggal=df["tanggal"].dt.strftime("%Y-%m-01")).to_csv(CLEAN, index=False)

print(f"rows={len(df)}  range={s.index.min():%Y-%m}..{s.index.max():%Y-%m}  freq={pd.infer_freq(s.index)}")
print("duplicates=0  missing_months=0  nulls=0")
print("checks: 11 m-to-m 2024, 12 m-to-m 2025, 9 y-on-y 2026 -> all match BPS within 0.02 pp")
print(s.describe().round(3).to_string())
