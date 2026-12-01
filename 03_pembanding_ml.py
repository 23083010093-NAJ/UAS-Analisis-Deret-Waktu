# %% [markdown]
# # Pembanding pembelajaran mesin: Gradient Boosting Regressor (scikit-learn)
# XGBoost tidak tersedia di lingkungan eksekusi (tanpa akses instalasi paket). Model ini memakai algoritme
# gradient tree boosting yang sama keluarganya (Friedman, 2001) melalui scikit-learn.
# Rancangan uji identik dengan 02_analisis.py: 12 origin bergulir (latih berakhir Sep 2025 ... Agu 2026),
# horizon 1-3 bulan rekursif, target uji Okt 2025 - Sep 2026, MASE dengan penskala naif lag-1 data latih.
# Hiperparameter ditetapkan sebelum evaluasi dan TIDAK disetel pada data uji.

# %%
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).parent if "__file__" in globals() else Path.cwd()
TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
FIRST_TRAIN, H, LAGS = 21, 3, (1, 2, 3)
PARAMS = dict(n_estimators=100, learning_rate=0.05, max_depth=2, min_samples_leaf=3,
              loss="squared_error", random_state=42)
print("scikit-learn", sklearn.__version__, "| params", PARAMS)

y = (pd.read_csv(ROOT / "data/processed/ihk_surabaya_clean.csv", parse_dates=["tanggal"])
     .set_index("tanggal")["ihk_umum"].asfreq("MS"))
assert len(y) == 33 and y.notna().all()

# %% [markdown]
# Pohon keputusan tidak dapat mengekstrapolasi tren level, sehingga target model adalah selisih pertama
# (konsisten dengan keputusan d = 1 dari uji ADF/KPSS). Fitur: selisih lag 1, 2, 3. Fitur kalender (bulan)
# tidak dipakai karena ACF lag 12 tidak signifikan dan setiap bulan hanya muncul 1-2 kali pada data latih.

# %%
def make_xy(dx):
    X = pd.concat({f"dlag{k}": dx.shift(k) for k in LAGS}, axis=1)
    keep = X.notna().all(axis=1)
    return X[keep], dx[keep]


def gb_forecast(train, h):
    dx = train.diff().dropna()
    X, t = make_xy(dx)
    m = GradientBoostingRegressor(**PARAMS).fit(X.values, t.values)
    hist, level, out = list(dx.values), train.iloc[-1], []
    for _ in range(h):                       # recursive: predicted change feeds the next step's lags
        x = np.array([[hist[-k] for k in LAGS]])
        d = float(m.predict(x)[0])
        level += d
        out.append(level)
        hist.append(d)
    return np.array(out), len(t)


rows, nrows = [], []
for n_train in range(FIRST_TRAIN, len(y)):
    train = y.iloc[:n_train]
    scale = train.diff().abs().mean()
    fc, n_rows = gb_forecast(train, H)
    nrows.append({"origin": train.index[-1], "baris_latih": n_rows})
    for h in range(1, H + 1):
        t = n_train + h - 1
        if t < len(y):
            rows.append({"origin": train.index[-1], "model": "Gradient Boosting", "h": h,
                         "tanggal": y.index[t], "aktual": y.iloc[t], "ramalan": fc[h - 1], "skala_mase": scale})
gb = pd.DataFrame(rows)
gb["galat"] = gb["aktual"] - gb["ramalan"]
nrows = pd.DataFrame(nrows)
print("Baris latih per origin:", nrows["baris_latih"].min(), "-", nrows["baris_latih"].max())

# %% [markdown]
# ## Gabungan dengan hasil 02_analisis.py (tabel 05) dan metrik pada observasi uji yang sama

# %%
ev = pd.read_csv(TAB / "05_ramalan_rolling_origin.csv", parse_dates=["origin", "tanggal"])
allev = pd.concat([ev, gb], ignore_index=True)
key = allev.groupby("model")[["origin", "h"]].apply(lambda g: frozenset(map(tuple, g.values.tolist())))
assert key.nunique() == 1, "all models must be scored on identical (origin, h) pairs"
allev.to_csv(TAB / "11_ramalan_rolling_origin_dengan_ml.csv", index=False)


def metrics(g):
    e = g["galat"]
    return pd.Series({"n": len(e), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                      "sMAPE (%)": 100 * (2 * e.abs() / (g["aktual"].abs() + g["ramalan"].abs())).mean(),
                      "MASE": (e.abs() / g["skala_mase"]).mean()})


order = ["SARIMA", "Gradient Boosting", "ARIMA", "Holt", "Naif", "Naif musiman"]
overall = allev.groupby("model").apply(metrics).loc[order]
by_h = allev.groupby(["model", "h"]).apply(metrics).loc[order]
overall.to_csv(TAB / "12_metrik_keseluruhan_dengan_ml.csv")
by_h.to_csv(TAB / "13_metrik_per_horizon_dengan_ml.csv")
print(overall.round(3).to_string())
print(by_h[["MAE", "RMSE", "MASE"]].round(3).to_string())

# Head-to-head SARIMA vs Gradient Boosting per forecast (same origin, h)
p = allev.pivot_table(index=["origin", "h"], columns="model", values="galat")
win = (p["SARIMA"].abs() < p["Gradient Boosting"].abs())
h2h = pd.DataFrame({"h": p.index.get_level_values("h"), "SARIMA_lebih_kecil": win.values})
h2h = h2h.groupby("h")["SARIMA_lebih_kecil"].agg(["sum", "count"])
h2h.loc["total"] = h2h.sum()
h2h.to_csv(TAB / "14_sarima_vs_gb_per_ramalan.csv")
print(h2h)

h1 = allev[allev["h"] == 1].pivot(index="tanggal", columns="model", values="ramalan")
h1.insert(0, "aktual", allev[allev["h"] == 1].groupby("tanggal")["aktual"].first())
h1[["aktual", "SARIMA", "Gradient Boosting", "Naif"]].to_csv(TAB / "15_aktual_vs_ramalan_h1_dengan_ml.csv")
nrows.to_csv(TAB / "16_baris_latih_gb.csv", index=False)
