# %% [markdown]
# # Analisis Nonstasioneritas dan Peramalan IHK Umum Kota Surabaya (2022=100) dengan SARIMA
# Model utama SARIMA; pembanding ARIMA dan Holt (keluarga Holt-Winters); baseline naif dan naif musiman.
# Data: `data/processed/ihk_surabaya_clean.csv` (hasil `01_validasi_data.py`; sumber BPS, lihat `data/source_log.md`).
# Seluruh angka pada laporan dan poster berasal dari eksekusi notebook ini.

# %%
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import statsmodels
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tools.sm_exceptions import ConvergenceWarning, InterpolationWarning
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.stattools import acf, adfuller, kpss

ROOT = Path.cwd() if (Path.cwd() / "data").exists() else Path(__file__).parent
FIG, TAB = ROOT / "outputs/figures", ROOT / "outputs/tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05          # significance level used throughout
FIRST_TRAIN = 21      # first rolling origin: train Jan 2024-Sep 2025, test window Oct 2025-Sep 2026
H = 3                 # forecast horizon (months) evaluated and used for the final forecast
M = 12                # candidate seasonal period for monthly data
COLORS = {"Aktual": "black", "SARIMA": "#1f4e79", "ARIMA": "#e07b00", "Holt": "#2a9d8f",
          "Naif": "#9e9e9e", "Naif musiman": "#c7c7c7"}
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 11})

print("Python", sys.version.split()[0], "| pandas", pd.__version__, "| numpy", np.__version__,
      "| statsmodels", statsmodels.__version__, "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)

y = (pd.read_csv(ROOT / "data/processed/ihk_surabaya_clean.csv", parse_dates=["tanggal"])
     .set_index("tanggal")["ihk_umum"].asfreq("MS"))
assert len(y) == 33 and y.notna().all(), "expected 33 complete monthly observations"
print(f"n = {len(y)}, {y.index[0]:%b %Y} - {y.index[-1]:%b %Y}")

# %% [markdown]
# ## 1. Statistik deskriptif dan EDA

# %%
dy = y.diff().dropna()                     # change in index points
mtm_pct = (y.pct_change() * 100).dropna()  # month-to-month change in percent (labelled separately)
desc = pd.DataFrame({"IHK (indeks)": y.describe(), "Perubahan bulanan (poin)": dy.describe()})
desc.loc["range"] = [y.max() - y.min(), dy.max() - dy.min()]
desc.to_csv(TAB / "01_statistik_deskriptif.csv")
desc.round(3)

# %%
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(y.index, y, marker="o", color=COLORS["Aktual"])
ax.set(title="IHK Umum Kota Surabaya, Jan 2024 - Sep 2026", xlabel="Bulan", ylabel="IHK (2022=100)")
ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "01_ihk_aktual.png")

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].bar(mtm_pct.index, mtm_pct, width=20, color=np.where(mtm_pct >= 0, "#1f4e79", "#c0392b"))
axes[0].set(title="Perubahan IHK bulan ke bulan", ylabel="Persen (%)", xlabel="Bulan")
for yr, g in y.groupby(y.index.year):
    axes[1].plot(g.index.month, g.values, marker="o", label=str(yr))
axes[1].set(title="Plot musiman", xlabel="Bulan kalender", ylabel="IHK (2022=100)", xticks=range(1, 13))
axes[1].legend()
axes[2].hist(dy, bins=10, color="#1f4e79", edgecolor="white")
axes[2].set(title="Distribusi perubahan bulanan", xlabel="Perubahan IHK (poin indeks)", ylabel="Frekuensi")
fig.tight_layout(); fig.savefig(FIG / "02_eda_perubahan_musiman_distribusi.png")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
plot_acf(y, lags=15, ax=axes[0], title="ACF IHK (level)")
plot_acf(dy, lags=15, ax=axes[1], title="ACF selisih pertama IHK")
fig.tight_layout(); fig.savefig(FIG / "03_acf_level_vs_diff.png")
print("ACF selisih pertama pada lag 12:", round(acf(dy, nlags=12)[12], 3),
      "| batas kasar 95%:", round(1.96 / np.sqrt(len(dy)), 3))
print("Rata-rata perubahan bulanan per bulan kalender (poin) dan jumlah tahun pengamatan:")
dy.groupby(dy.index.month).agg(["mean", "count"]).round(2).T

# %% [markdown]
# ## 2. Uji stasioneritas ADF dan KPSS
# ADF: H0 = ada unit root. KPSS: H0 = stasioner (level `c` atau tren `ct`). Lag ADF dipilih dengan AIC;
# lag KPSS dengan metode `auto` (Hobijn dkk.). Tingkat signifikansi 5%.
# Tabel p-value KPSS statsmodels terbatas pada 0,01-0,10; nilai di luar rentang ditandai `<` atau `>`.

# %%
def verdict(adf_p, kpss_p):
    adf_rej, kpss_rej = adf_p < ALPHA, kpss_p < ALPHA
    return {(True, False): "stasioner", (False, True): "nonstasioner",
            (True, True): "bertentangan", (False, False): "belum konklusif"}[(adf_rej, kpss_rej)]


def stationarity_table(series_dict):
    rows = []
    for name, x in series_dict.items():
        for reg in ("c", "ct"):
            a = adfuller(x, regression=reg, autolag="AIC")
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", InterpolationWarning)
                k = kpss(x, regression=reg, nlags="auto")
            bound = ("<" if k[1] <= 0.01 else ">") if w else ""
            rows.append({"seri": name, "spesifikasi": reg, "n": len(x),
                         "ADF stat": a[0], "ADF p": a[1], "ADF lag": a[2], "ADF kritis 5%": a[4]["5%"],
                         "KPSS stat": k[0], "KPSS p": f"{bound}{k[1]:.3f}", "KPSS lag": k[2],
                         "KPSS kritis 5%": k[3]["5%"], "keputusan (5%)": verdict(a[1], k[1])})
    return pd.DataFrame(rows)


stat_full = stationarity_table({"IHK level": y, "Selisih pertama": dy, "Selisih kedua": dy.diff().dropna()})
stat_full.to_csv(TAB / "02_uji_stasioneritas.csv", index=False)
stat_full.round(3)

# %% [markdown]
# Pemeriksaan yang sama hanya pada jendela latih pertama (Jan 2024 - Sep 2025), karena keputusan
# orde differencing untuk evaluasi tidak boleh memakai data uji.

# %%
y_tr0 = y.iloc[:FIRST_TRAIN]
stat_train = stationarity_table({"IHK level (latih)": y_tr0, "Selisih pertama (latih)": y_tr0.diff().dropna()})
stat_train.to_csv(TAB / "03_uji_stasioneritas_jendela_latih.csv", index=False)
stat_train.round(3)

# %% [markdown]
# **Keputusan differencing** memakai jendela latih saja dan ditetapkan oleh kode, bukan diketik manual:
# `d = 1` bila level tidak stasioner pada kedua spesifikasi, sedangkan selisih pertama stasioner pada minimal satu
# spesifikasi dan tidak nonstasioner pada spesifikasi lain. Seasonal differencing (`D = 1`, `m = 12`) hanya dipakai
# bila ACF selisih pertama (latih) pada lag 12 melewati batas 95%. Tabel sampel penuh di atas hanya konfirmasi.

# %%
dtr = y_tr0.diff().dropna()
lvl = stat_train.query("seri == 'IHK level (latih)'")["keputusan (5%)"]
d1 = stat_train.query("seri == 'Selisih pertama (latih)'")["keputusan (5%)"]
acf12 = acf(dtr, nlags=M)[M]
D_ORDER = int(abs(acf12) > 1.96 / np.sqrt(len(dtr)))
D_REG = 1 if (lvl != "stasioner").all() and (d1 == "stasioner").any() and (d1 != "nonstasioner").all() else None
assert D_REG is not None, "differencing decision is not clear-cut; review the tables before modelling"
print(f"ACF selisih pertama (latih) lag 12 = {acf12:.3f}, batas 95% = {1.96 / np.sqrt(len(dtr)):.3f}")
print(f"d = {D_REG}, D = {D_ORDER}")

# %% [markdown]
# ## 3. Identifikasi model (hanya jendela latih pertama, n = 21)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
plot_acf(dtr, lags=12, ax=axes[0], title="ACF selisih pertama (latih)")
plot_pacf(dtr, lags=8, ax=axes[1], title="PACF selisih pertama (latih)", method="ywm")
fig.tight_layout(); fig.savefig(FIG / "04_acf_pacf_latih.png")

# %% [markdown]
# Kandidat dibatasi (p + q <= 2, P + Q = 1 untuk SARIMA) karena hanya ada 21 observasi latih.
# ARIMA/SARIMA memakai `d` hasil uji dan konstanta drift (`trend='t'`) karena rata-rata selisih pertama positif.
# Pemilihan memakai AICc pada jendela latih pertama; orde lalu dikunci dan parameternya diestimasi ulang
# di setiap origin evaluasi.
# Holt-Winters musiman tidak dipakai: statsmodels membutuhkan minimal dua siklus penuh (24 observasi),
# dan model itu memerlukan sekitar 17 parameter. Keluarga Holt-Winters diwakili oleh Holt
# (tren aditif, dengan/tanpa damping) tanpa komponen musiman.

# %%
def fit_arima(x, order, seasonal=(0, 0, 0, 0)):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = ARIMA(x, order=order, seasonal_order=seasonal, trend="t").fit()
    return res, sum(issubclass(i.category, ConvergenceWarning) for i in w)


def fit_holt(x, damped):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = ETSModel(x, error="add", trend="add", damped_trend=damped).fit(disp=False)
    return res, sum(issubclass(i.category, ConvergenceWarning) for i in w)


cands = []
for p in range(3):
    for q in range(3 - p):
        for P, Q in [(0, 0), (1, 0), (0, 1)]:
            seas = (P, D_ORDER, Q, M) if (P or Q) else (0, 0, 0, 0)
            res, nwarn = fit_arima(y_tr0, (p, D_REG, q), seas)
            cands.append({"keluarga": "SARIMA" if seas[3] else "ARIMA",
                          "spesifikasi": f"({p},{D_REG},{q})" + (f"({P},{D_ORDER},{Q})[{M}]" if seas[3] else ""),
                          "order": (p, D_REG, q), "seasonal": seas, "k": len(res.params),
                          "AIC": res.aic, "BIC": res.bic, "AICc": res.aicc, "peringatan konvergensi": nwarn})
for damped in (False, True):
    res, nwarn = fit_holt(y_tr0, damped)
    cands.append({"keluarga": "Holt", "spesifikasi": "Holt aditif" + (" damped" if damped else ""),
                  "damped": damped, "k": len(res.params), "AIC": res.aic, "BIC": res.bic,
                  "AICc": res.aicc, "peringatan konvergensi": nwarn})
cand = pd.DataFrame(cands)
ok = cand[cand["peringatan konvergensi"] == 0]
best = ok.loc[ok.groupby("keluarga")["AICc"].idxmin()].set_index("keluarga")
cand.drop(columns=["order", "seasonal", "damped"]).to_csv(TAB / "04_kandidat_model.csv", index=False)
print("Model terpilih per keluarga (AICc minimum, tanpa peringatan konvergensi):")
print(best[["spesifikasi", "k", "AICc"]].round(2).to_string())
cand.drop(columns=["order", "seasonal", "damped"]).sort_values(["keluarga", "AICc"]).round(2)

# %% [markdown]
# ## 4. Evaluasi rolling-origin
# Origin bergerak dari 21 hingga 32 observasi latih (latih berakhir Sep 2025 ... Agu 2026).
# Pada setiap origin semua model diestimasi ulang hanya dari data sebelum origin, lalu meramal 1-3 bulan
# ke depan secara rekursif. Target uji: Okt 2025 - Sep 2026 (sama untuk semua model).
# Metrik: MAE dan RMSE (poin indeks); sMAPE (%) = 100 * mean(2|e| / (|y| + |ŷ|));
# MASE = |e| dibagi rata-rata |y_t - y_(t-1)| pada data latih origin tersebut. Penskala naif non-musiman dipakai
# karena pola musiman tidak didukung uji di atas.

# %%
def forecast_all(train, h):
    out = {}
    for fam in ("SARIMA", "ARIMA"):
        b = best.loc[fam]
        out[fam] = fit_arima(train, b["order"], b["seasonal"])[0].forecast(h).values
    out["Holt"] = fit_holt(train, bool(best.loc["Holt", "damped"]))[0].forecast(h).values
    out["Naif"] = np.repeat(train.iloc[-1], h)
    out["Naif musiman"] = np.array([train.iloc[len(train) - M + i] for i in range(h)])
    return out


rows = []
for n_train in range(FIRST_TRAIN, len(y)):
    train = y.iloc[:n_train]
    scale = train.diff().abs().mean()
    for model, fc in forecast_all(train, H).items():
        for h in range(1, H + 1):
            t = n_train + h - 1
            if t < len(y):
                rows.append({"origin": train.index[-1], "model": model, "h": h, "tanggal": y.index[t],
                             "aktual": y.iloc[t], "ramalan": fc[h - 1], "skala_mase": scale})
ev = pd.DataFrame(rows)
ev["galat"] = ev["aktual"] - ev["ramalan"]
assert (ev["aktual"].abs() + ev["ramalan"].abs() > 0).all()  # sMAPE denominator never zero
ev.to_csv(TAB / "05_ramalan_rolling_origin.csv", index=False)


def metrics(g):
    e = g["galat"]
    return pd.Series({"n": len(e), "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                      "sMAPE (%)": 100 * (2 * e.abs() / (g["aktual"].abs() + g["ramalan"].abs())).mean(),
                      "MASE": (e.abs() / g["skala_mase"]).mean()})


order_models = ["SARIMA", "ARIMA", "Holt", "Naif", "Naif musiman"]
by_h = ev.groupby(["model", "h"]).apply(metrics).unstack("h").swaplevel(axis=1).sort_index(axis=1).loc[order_models]
overall = ev.groupby("model").apply(metrics).loc[order_models]
by_h.to_csv(TAB / "06_metrik_per_horizon.csv")
overall.to_csv(TAB / "07_metrik_keseluruhan.csv")
overall.round(3)

# %%
by_h.round(3)

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(y.index, y, color=COLORS["Aktual"], marker="o", label="Aktual", zorder=5)
h1 = ev[ev["h"] == 1]
for m in ["SARIMA", "ARIMA", "Holt", "Naif musiman"]:
    g = h1[h1["model"] == m]
    ax.plot(g["tanggal"], g["ramalan"], marker="s", ms=4, ls="--", color=COLORS[m], label=m)
ax.axvspan(y.index[FIRST_TRAIN], y.index[-1], color="grey", alpha=.08, label="Periode uji")
ax.set(title="Aktual vs ramalan 1 bulan ke depan (rolling-origin)", xlabel="Bulan", ylabel="IHK (2022=100)")
ax.legend(ncol=3, fontsize=9); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "05_aktual_vs_ramalan_h1.png")

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
for m in ["SARIMA", "ARIMA", "Holt"]:
    g = h1[h1["model"] == m]
    ax.plot(g["tanggal"], g["galat"].abs(), marker="o", color=COLORS[m], label=m)
ax.set(title="Galat absolut per origin (h = 1)", xlabel="Bulan target", ylabel="|Galat| (poin indeks)")
ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "06_galat_per_origin.png")

# %%
tab_h1 = h1.pivot(index="tanggal", columns="model", values="ramalan")[["SARIMA", "ARIMA", "Holt"]]
tab_h1.insert(0, "aktual", h1.drop_duplicates("tanggal").set_index("tanggal")["aktual"])
tab_h1.to_csv(TAB / "10_aktual_vs_ramalan_h1.csv")
tab_h1.round(2)

# %% [markdown]
# ## 5. Diagnostik residual (model diestimasi pada seluruh 33 observasi)
# Residual pertama dibuang karena merupakan artefak inisialisasi differencing.
# Ljung-Box pada lag 6 dan 12 (n residual = 32); derajat bebas dikurangi jumlah parameter ARMA.

# %%
full = {}
for fam in ("SARIMA", "ARIMA"):
    b = best.loc[fam]
    full[fam] = fit_arima(y, b["order"], b["seasonal"])[0]
full["Holt"] = fit_holt(y, bool(best.loc["Holt", "damped"]))[0]

diag = []
for fam, res in full.items():
    r = pd.Series(np.asarray(res.resid), index=y.index).iloc[1:]
    b = best.loc[fam]
    n_arma = b["order"][0] + b["order"][2] + b["seasonal"][0] + b["seasonal"][2] if fam != "Holt" else 0
    lb = acorr_ljungbox(r, lags=[6, 12], model_df=n_arma)
    jb_p = jarque_bera(r)[1]
    diag.append({"model": fam, "spesifikasi": b["spesifikasi"], "rata-rata residual": r.mean(),
                 "sd residual": r.std(), "Ljung-Box p (lag 6)": lb["lb_pvalue"].iloc[0],
                 "Ljung-Box p (lag 12)": lb["lb_pvalue"].iloc[1], "Jarque-Bera p": jb_p})
diag = pd.DataFrame(diag)
diag.to_csv(TAB / "08_diagnostik_residual.csv", index=False)
diag.round(3)

# %%
print(full["SARIMA"].summary())

# %%
r = pd.Series(np.asarray(full["SARIMA"].resid), index=y.index).iloc[1:]
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
axes[0].plot(r.index, r, marker="o", color=COLORS["SARIMA"]); axes[0].axhline(0, color="k", lw=.8)
axes[0].set(title=f"Residual SARIMA{best.loc['SARIMA', 'spesifikasi']}", xlabel="Bulan", ylabel="Residual (poin)")
plot_acf(r, lags=12, ax=axes[1], title="ACF residual SARIMA")
axes[2].hist(r, bins=10, color=COLORS["SARIMA"], edgecolor="white")
axes[2].set(title="Distribusi residual SARIMA", xlabel="Residual (poin)", ylabel="Frekuensi")
fig.tight_layout(); fig.savefig(FIG / "07_diagnostik_residual_sarima.png")

# %% [markdown]
# ## 6. Peramalan Okt - Des 2026
# Horizon 3 bulan sama dengan horizon yang dievaluasi; horizon lain perlu dikonfirmasi.
# Model akhir = model utama (SARIMA, ARIMA, Holt) dengan MASE keseluruhan terkecil pada evaluasi rolling-origin,
# dipasang ulang pada seluruh 33 observasi. Interval prediksi 95% berasal dari model. Ramalan bukan angka resmi BPS.

# %%
final_name = overall.loc[["SARIMA", "ARIMA", "Holt"], "MASE"].idxmin()
sf = full[final_name].get_prediction(start=len(y), end=len(y) + H - 1).summary_frame(alpha=0.05)
lo, hi = ("pi_lower", "pi_upper") if "pi_lower" in sf else ("mean_ci_lower", "mean_ci_upper")
fc_tab = pd.DataFrame({"ramalan": sf["mean"].values, "batas bawah 95%": sf[lo].values, "batas atas 95%": sf[hi].values},
                      index=pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=H, freq="MS", name="bulan"))
fc_tab.to_csv(TAB / "09_ramalan_final.csv")
print(f"Model akhir: {final_name} {best.loc[final_name, 'spesifikasi']}")
fc_tab.round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(y.index, y, color=COLORS["Aktual"], marker="o", label="Aktual (BPS)")
ax.plot(fc_tab.index, fc_tab["ramalan"], color=COLORS[final_name], marker="s", ls="--", label=f"Ramalan {final_name}")
ax.fill_between(fc_tab.index, fc_tab["batas bawah 95%"], fc_tab["batas atas 95%"], color=COLORS[final_name],
                alpha=.2, label="Interval prediksi 95%")
ax.axvline(y.index[-1], color="grey", ls=":")
ax.set(title=f"IHK Umum Kota Surabaya: aktual dan ramalan {final_name} {best.loc[final_name, 'spesifikasi']}",
       xlabel="Bulan", ylabel="IHK (2022=100)")
ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(FIG / "08_ramalan_final.png")
