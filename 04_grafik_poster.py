# Grafik untuk poster A1, digambar pada ukuran fisik akhir (mm) agar ukuran huruf sesuai panduan (label 17-21 pt).
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).parent
TAB, OUT = ROOT / "outputs/tables", ROOT / "poster_ihk_surabaya/assets"
OUT.mkdir(parents=True, exist_ok=True)
MM = 1 / 25.4
C = {"SARIMA": "#1F4E79", "Gradient Boosting": "#D9822B", "Naif": "#8C8C8C", "Aktual": "#1A1A1A"}
BULAN = ["Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
# Arial is metric-compatible with Liberation Sans (used for the committed PNGs); DejaVu is matplotlib's bundled fallback.
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 18, "axes.titlesize": 20,
                     "axes.labelsize": 19, "xtick.labelsize": 17, "ytick.labelsize": 17,
                     "legend.fontsize": 17, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#444444", "axes.linewidth": 1.2, "savefig.dpi": 300})


def idfmt(ax, fmt="{:.0f}"):
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt.format(v).replace(".", ",")))


def month_ticks(ax, dates, every):
    ticks = dates[::every]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{BULAN[d.month - 1]}\n{d.year}" if (d.month == 1 or i == 0) else BULAN[d.month - 1]
                        for i, d in enumerate(ticks)])


# 1. IHK aktual
y = pd.read_csv(ROOT / "data/processed/ihk_surabaya_clean.csv", parse_dates=["tanggal"]).set_index("tanggal")["ihk_umum"]
fig, ax = plt.subplots(figsize=(255 * MM, 118 * MM))
ax.axvspan(pd.Timestamp("2025-09-16"), pd.Timestamp("2026-09-15"), color="#E8EEF5", zorder=0)
ax.text(pd.Timestamp("2026-03-15"), 105.6, "Periode uji\nOkt 2025–Sep 2026", ha="center", va="bottom",
        fontsize=17, color=C["SARIMA"])
ax.plot(y.index, y.values, color=C["Aktual"], marker="o", ms=5, lw=2.4)
ax.set_ylabel("IHK (2022 = 100)")
ax.set_ylim(105, 113.5)
month_ticks(ax, y.index, 3)
ax.grid(axis="y", color="#DDDDDD", lw=0.8)
idfmt(ax)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "grafik_ihk_aktual.png")
plt.close(fig)

# 2. Aktual vs ramalan h = 1
h1 = pd.read_csv(TAB / "15_aktual_vs_ramalan_h1_dengan_ml.csv", parse_dates=["tanggal"]).set_index("tanggal")
fig, ax = plt.subplots(figsize=(322 * MM, 138 * MM))
ax.plot(h1.index, h1["aktual"], color=C["Aktual"], marker="o", ms=8, lw=3, label="Aktual", zorder=5)
ax.plot(h1.index, h1["SARIMA"], color=C["SARIMA"], marker="s", ms=7, lw=2.4, label="SARIMA")
ax.plot(h1.index, h1["Gradient Boosting"], color=C["Gradient Boosting"], marker="^", ms=8, lw=2.4,
        label="Gradient Boosting")
ax.plot(h1.index, h1["Naif"], color=C["Naif"], ls="--", lw=2, label="Naif (baseline)")
ax.set_ylabel("IHK (2022 = 100)")
ax.set_title("Ramalan 1 bulan ke depan pada periode uji", loc="left", pad=10)
month_ticks(ax, h1.index, 1)
ax.grid(axis="y", color="#DDDDDD", lw=0.8)
idfmt(ax)
ax.legend(loc="upper left", frameon=False, ncol=2)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "grafik_aktual_vs_prediksi.png")
plt.close(fig)

# 3. MAE per horizon
bh = pd.read_csv(TAB / "13_metrik_per_horizon_dengan_ml.csv")
models = ["SARIMA", "Gradient Boosting", "Naif"]
fig, ax = plt.subplots(figsize=(210 * MM, 138 * MM))
w = 0.26
for i, m in enumerate(models):
    v = bh[bh["model"] == m].sort_values("h")
    bars = ax.bar(v["h"] + (i - 1) * w, v["MAE"], w, color=C[m], label=m if m != "Naif" else "Naif (baseline)")
    for b, val in zip(bars, v["MAE"]):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}".replace(".", ","),
                ha="center", va="bottom", fontsize=15)
ax.set_xticks([1, 2, 3])
ax.set_xticklabels(["1 bulan", "2 bulan", "3 bulan"])
ax.set_xlabel("Horizon ramalan")
ax.set_ylabel("MAE (poin indeks)")
ax.set_title("MAE menurut horizon", loc="left", pad=10)
ax.set_ylim(0, 1.2)
idfmt(ax, "{:.1f}")
ax.grid(axis="y", color="#DDDDDD", lw=0.8)
ax.legend(loc="upper left", frameon=False)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "grafik_mae_per_horizon.png")
plt.close(fig)

# Tabel evaluasi untuk poster (dari tabel 12)
ov = pd.read_csv(TAB / "12_metrik_keseluruhan_dengan_ml.csv")
ov[["model", "n", "MAE", "RMSE", "MASE", "sMAPE (%)"]].round(3).to_csv(OUT / "tabel_evaluasi.csv", index=False)
print(ov.round(3))
