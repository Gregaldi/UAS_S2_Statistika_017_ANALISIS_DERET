"""
Analisis Deret Waktu: peramalan jumlah request per jam pada Elastic Load Balancer (AWS CloudWatch).

Sumber data : Numenta Anomaly Benchmark (NAB), realAWSCloudwatch/elb_request_count_8c0756.csv
Kelompok    : Gregorius Aldi Bagaskoro (26051905017) & Alina Rusyda Hariadi (26051905023)
Jalankan    : python analisis_deret_waktu.py
              (membaca ../data/*.csv, menulis ../out dan ../fig)

Alur skrip:
    1. Data & statistik deskriptif
    2. Uji stasioneritas
    3. Gambar eksplorasi (G2-G4) dan kandidat orde
    4. Identifikasi & estimasi SARIMA (grid, BIC)
    5. Diagnostik residual (G5)
    6. Peramalan, akurasi, rolling-origin, Diebold-Mariano (G6)
    7. Model akhir pada seluruh data & ramalan 24 jam ke depan
    8. Gambar alur prosedur (G1)
"""

import itertools
import json
import os
import sys
import warnings

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import statsmodels  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf  # noqa: E402
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.tsa.holtwinters import ExponentialSmoothing  # noqa: E402
from statsmodels.tsa.seasonal import STL  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf  # noqa: E402

# =============================================================================
# Konfigurasi
# =============================================================================
SEED = 2026
S = 24          # periode musiman (jam per hari)
H = 48          # panjang data uji / horizon ramalan (jam)
ALPHA = 0.05    # tingkat signifikansi interval prediksi

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
OUT_DIR = os.path.join(BASE_DIR, "..", "out")
FIG_DIR = os.path.join(BASE_DIR, "..", "fig")
RAW_FILE = os.path.join(DATA_DIR, "elb_request_count_8c0756.csv")
HOURLY_FILE = os.path.join(DATA_DIR, "elb_request_hourly.csv")

# Warna dan ukuran gambar
C1, C2, C3, C4 = "#1f4e79", "#c0392b", "#7f7f7f", "#2e8b57"
CM = 6.85 / 2.54    # lebar satu kolom (inci)
FW = 14.2 / 2.54    # lebar dua kolom (inci)

SNAIVE = "Seasonal naive (24 jam)"
HW_ADD = "Holt-Winters aditif"


# =============================================================================
# Fungsi bantu
# =============================================================================
def setup_plot_style():
    """Atur gaya bawaan matplotlib untuk semua gambar artikel."""
    plt.rcParams.update({
        "font.family": "Liberation Sans", "font.size": 7, "axes.titlesize": 7.5,
        "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "lines.linewidth": 0.8, "savefig.dpi": 300, "figure.dpi": 150,
    })


def dec(p=1):
    """Formatter sumbu desimal dengan koma (format Indonesia)."""
    return FuncFormatter(lambda v, _: f"{v:.{p}f}".replace(".", ","))


def thousands():
    """Formatter sumbu bilangan bulat dengan titik pemisah ribuan."""
    return FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", "."))


def save_fig(fig, name, **kwargs):
    """Simpan gambar ke folder fig/ lalu tutup."""
    fig.tight_layout(**kwargs)
    fig.savefig(os.path.join(FIG_DIR, name))
    plt.close(fig)


def describe(s):
    """Statistik deskriptif ringkas satu deret."""
    return dict(n=int(len(s)), mean=s.mean(), sd=s.std(), min=s.min(), q1=s.quantile(.25),
                median=s.median(), q3=s.quantile(.75), max=s.max(), skew=stats.skew(s),
                kurt=stats.kurtosis(s), cv=s.std() / s.mean() * 100)


def ljung_box(x, lags, **kwargs):
    """Uji Ljung-Box, dikembalikan sebagai {lag: {Q, p}}."""
    lb = acorr_ljungbox(x, lags=lags, **kwargs)
    return {int(i): dict(Q=float(r.lb_stat), p=float(r.lb_pvalue)) for i, r in lb.iterrows()}


def stat_tests(s):
    """Uji stasioneritas ADF dan KPSS."""
    a = adfuller(s, autolag="AIC")
    k = kpss(s, regression="c", nlags="auto")
    return dict(adf=a[0], adf_p=a[1], adf_lag=a[2], kpss=k[0], kpss_p=k[1])


def fit_sarima(series, order, sorder):
    """Estimasi model SARIMA tanpa paksaan stasioneritas/invertibilitas."""
    return SARIMAX(series, order=order, seasonal_order=sorder, enforce_stationarity=False,
                   enforce_invertibility=False).fit(disp=False, maxiter=200)


def metrics(actual, forecast):
    """Ukuran akurasi ramalan: RMSE, MAE, MAPE, sMAPE."""
    a = actual.values
    f = np.asarray(forecast)
    e = a - f
    return dict(RMSE=float(np.sqrt((e ** 2).mean())),
                MAE=float(np.abs(e).mean()),
                MAPE=float((np.abs(e) / a).mean() * 100),
                sMAPE=float((2 * np.abs(e) / (np.abs(a) + np.abs(f))).mean() * 100))


def back_transform(fc_log):
    """Kembalikan ramalan skala log ke skala asli (median)."""
    return np.exp(np.asarray(fc_log))


def diebold_mariano(e1, e2):
    """Uji Diebold-Mariano (galat kuadrat) sederhana; mengembalikan (statistik t, p-value)."""
    d = e1 ** 2 - e2 ** 2
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(t), float(2 * (1 - stats.t.cdf(abs(t), len(d) - 1)))


# =============================================================================
# 1. Data & statistik deskriptif
# =============================================================================
def load_data(R):
    """Baca data 5 menit, agregasi per jam, dan simpan deret per jam."""
    raw = pd.read_csv(RAW_FILE, parse_dates=["timestamp"]).set_index("timestamp")
    R["raw_n"] = len(raw)
    R["raw_start"] = str(raw.index[0])
    R["raw_end"] = str(raw.index[-1])
    R["raw_gaps10min"] = int((raw.index.to_series().diff() == pd.Timedelta("10min")).sum())

    raw = raw[raw.index < "2014-04-24"]  # buang jam terakhir yang tidak lengkap
    g = raw["value"].resample("h").agg(["sum", "count"])
    R["hours_incomplete"] = int((g["count"] < 12).sum())
    y = (g["sum"] * 12 / g["count"]).rename("request")  # jam dgn catatan hilang diproporsikan
    y.index.freq = "h"
    R["n"] = len(y)
    R["start"] = str(y.index[0])
    R["end"] = str(y.index[-1])

    pd.DataFrame({"timestamp": y.index, "request_per_jam": y.round(3)}).to_csv(HOURLY_FILE, index=False)
    return y


def split_data(y, R):
    """Bagi deret menjadi data latih dan data uji (H jam terakhir)."""
    tr, te = y[:-H], y[-H:]
    R["n_train"] = len(tr)
    R["n_test"] = len(te)
    R["train_end"] = str(tr.index[-1])
    R["test_start"] = str(te.index[0])
    return tr, te


def descriptive_analysis(y, tr, te, R):
    """Statistik deskriptif, pola jam/hari, pencilan, Kruskal-Wallis, dan kekuatan STL."""
    R["desc_all"], R["desc_train"], R["desc_test"] = describe(y), describe(tr), describe(te)

    hod = y.groupby(y.index.hour).mean()
    R["hod_mean"] = hod.round(1).to_dict()
    R["peak_hour"] = int(hod.idxmax())
    R["trough_hour"] = int(hod.idxmin())
    dow = y.groupby(y.index.dayofweek).mean()
    R["dow_mean"] = dow.round(1).to_dict()

    z = (y - y.mean()) / y.std()
    outlier = z.abs() > 3
    R["n_outlier_z3"] = int(outlier.sum())
    R["outlier_times"] = [str(t) for t in y.index[outlier]]
    R["outlier_vals"] = [float(v) for v in y[outlier]]

    # Kruskal-Wallis: efek jam
    kw = stats.kruskal(*[y[y.index.hour == h].values for h in range(24)])
    R["kw_hour"] = dict(H=kw.statistic, p=kw.pvalue)

    # Kekuatan musiman (Fs) dan tren (Ft) dari STL
    stl = STL(np.log(tr), period=S, robust=True).fit()
    R["Fs"] = max(0, 1 - np.var(stl.resid) / np.var(stl.seasonal + stl.resid))
    R["Ft"] = max(0, 1 - np.var(stl.resid) / np.var(stl.trend + stl.resid))


# =============================================================================
# 2. Uji stasioneritas
# =============================================================================
def stationarity_analysis(tr, ly, R):
    """ADF/KPSS pada berbagai transformasi, ACF awal, dan Ljung-Box data mentah."""
    R["stat"] = {"level": stat_tests(tr),
                 "log": stat_tests(ly),
                 "log_D1": stat_tests(ly.diff(S).dropna()),
                 "log_d1": stat_tests(ly.diff().dropna()),
                 "log_d1D1": stat_tests(ly.diff().diff(S).dropna())}
    acf_tr = acf(tr, nlags=S)
    R["acf_lag24"] = float(acf_tr[S])
    R["acf_lag1"] = float(acf_tr[1])
    R["bartlett_bound"] = 1.96 / np.sqrt(len(tr))
    R["lb_raw"] = ljung_box(tr, lags=[24, 48])


# =============================================================================
# 3. Gambar eksplorasi & kandidat orde
# =============================================================================
def plot_series(y, tr, te):
    """G2: plot deret waktu data latih dan data uji."""
    fig, ax = plt.subplots(figsize=(FW, 1.9))
    ax.plot(tr.index, tr, color=C1, label="Data latih (n = 288)")
    ax.plot(te.index, te, color=C2, label="Data uji (n = 48)")
    ax.axvline(te.index[0], color=C3, ls="--", lw=.6)
    for day in pd.date_range(y.index[0].normalize(), y.index[-1], freq="D"):
        ax.axvline(day, color="#e5e5e5", lw=.4, zorder=0)
    ax.set_ylabel("Request per jam")
    ax.set_xlabel("Waktu (10–23 April 2014)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.yaxis.set_major_formatter(thousands())
    ax.legend(frameon=False, loc="upper left", ncol=2)
    save_fig(fig, "g2_plot_deret.png")


def plot_hourly_boxplot(y):
    """G3: boxplot request per jam pada tiap jam dalam sehari."""
    fig, ax = plt.subplots(figsize=(CM, 1.9))
    ax.boxplot([y[y.index.hour == h] for h in range(24)], widths=.6,
               flierprops=dict(markersize=1.5, markeredgewidth=.4),
               medianprops=dict(color=C2, lw=.8), boxprops=dict(lw=.5),
               whiskerprops=dict(lw=.5), capprops=dict(lw=.5))
    ax.set_xticks(range(1, 25, 3))
    ax.set_xticklabels(range(0, 24, 3))
    ax.set_xlabel("Jam pada stempel waktu data")
    ax.set_ylabel("Request per jam")
    ax.yaxis.set_major_formatter(thousands())
    save_fig(fig, "g3_boxplot_jam.png")


def plot_acf_pacf(ly):
    """G4: ACF/PACF untuk log(y) dan differencing musiman log(y)."""
    fig, axs = plt.subplots(2, 2, figsize=(FW, 2.6))
    series = [("log(y)", ly), ("Δ24 log(y)", ly.diff(S).dropna())]
    for j, (name, s) in enumerate(series):
        plot_acf(s, lags=60, ax=axs[0, j], title=f"ACF {name}", zero=False,
                 markersize=2, lw=.8, auto_ylims=True)
        plot_pacf(s, lags=60, ax=axs[1, j], title=f"PACF {name}", zero=False, method="ywm",
                  markersize=2, lw=.8, auto_ylims=True)
    for ax in axs.ravel():
        ax.set_xlabel("Lag (jam)")
        ax.yaxis.set_major_formatter(dec(1))
        for pc in ax.collections:
            pc.set_alpha(.25)
        for ln in ax.lines:
            ln.set_linewidth(.8)
        ax.axvline(24, color=C2, lw=.4, ls=":")
        ax.axvline(48, color=C2, lw=.4, ls=":")
    save_fig(fig, "g4_acf_pacf.png")


def candidate_orders(ly, R):
    """Lag ACF/PACF signifikan setelah differencing musiman (kandidat orde)."""
    s2 = ly.diff(S).dropna()
    a = acf(s2, nlags=60)
    p = pacf(s2, nlags=60, method="ywm")
    bound = 1.96 / np.sqrt(len(s2))
    R["acf_D1_sig"] = [int(i) for i in range(1, 61) if abs(a[i]) > bound]
    R["pacf_D1_sig"] = [int(i) for i in range(1, 61) if abs(p[i]) > bound]
    R["acf_D1_bound"] = bound


# =============================================================================
# 4. Identifikasi & estimasi SARIMA
# =============================================================================
def grid_search_sarima(ly, R):
    """Grid SARIMA (p,d,q)(P,D,Q)24; model terpilih = BIC terkecil (parsimoni)."""
    rows = []
    for p, d, q, P, D, Q in itertools.product(range(3), range(2), range(3), range(2), range(2), range(2)):
        try:
            r = fit_sarima(ly, (p, d, q), (P, D, Q, S))
            rows.append(dict(p=p, d=d, q=q, P=P, D=D, Q=Q, aic=r.aic, bic=r.bic, llf=r.llf))
        except Exception:
            pass
    grid = pd.DataFrame(rows).sort_values("bic").reset_index(drop=True)
    grid.to_csv(os.path.join(OUT_DIR, "grid_sarima.csv"), index=False)
    R["grid_n"] = len(grid)
    R["grid_top"] = grid.head(8).to_dict("records")
    R["grid_best_aic"] = grid.sort_values("aic").iloc[0].to_dict()

    best = grid.iloc[0]
    order = (int(best.p), int(best.d), int(best.q))
    sorder = (int(best.P), int(best.D), int(best.Q), S)
    R["best_order"], R["best_sorder"] = list(order), list(sorder)
    return order, sorder


def estimate_models(ly, order, sorder, R):
    """Estimasi model terpilih (BIC), model terbaik AIC, dan model airline."""
    res = fit_sarima(ly, order, sorder)

    ga = R["grid_best_aic"]
    res_aic = fit_sarima(ly, (int(ga["p"]), int(ga["d"]), int(ga["q"])),
                         (int(ga["P"]), int(ga["D"]), int(ga["Q"]), S))
    R["aic_best_params"] = {k: float(v) for k, v in res_aic.params.items()}

    R["sarima"] = dict(
        aic=res.aic, bic=res.bic, llf=res.llf,
        params={k: dict(coef=float(res.params[k]), se=float(res.bse[k]),
                        z=float(res.tvalues[k]), p=float(res.pvalues[k]))
                for k in res.params.index})

    # Alternatif parsimoni: model airline
    airline = fit_sarima(ly, (0, 1, 1), (0, 1, 1, S))
    R["airline"] = dict(aic=airline.aic, bic=airline.bic)
    return res, airline


# =============================================================================
# 5. Diagnostik residual
# =============================================================================
def residual_diagnostics(res, R):
    """Ljung-Box, Shapiro-Wilk, Jarque-Bera, dan Ljung-Box residual kuadrat."""
    resid = res.resid[S + 1:]  # buang periode inisialisasi diffuse
    R["resid_desc"] = dict(mean=resid.mean(), sd=resid.std())
    R["lb_resid"] = ljung_box(resid, lags=[12, 24, 36, 48], model_df=len(res.params) - 1)
    sw = stats.shapiro(resid)
    R["shapiro"] = dict(W=sw.statistic, p=sw.pvalue)
    jb = stats.jarque_bera(resid)
    R["jb"] = dict(JB=jb.statistic, p=jb.pvalue, skew=stats.skew(resid),
                   kurt=stats.kurtosis(resid) + 3)
    lbsq = acorr_ljungbox(resid ** 2, lags=[24])
    R["lb_sq"] = dict(Q=float(lbsq.lb_stat.iloc[0]), p=float(lbsq.lb_pvalue.iloc[0]))
    return resid


def plot_diagnostics(resid):
    """G5: plot residual, ACF residual, dan Q-Q plot."""
    fig, axs = plt.subplots(1, 3, figsize=(FW, 1.7))

    axs[0].plot(resid.index, resid, color=C1, lw=.5)
    axs[0].axhline(0, color=C2, lw=.5)
    axs[0].set_title("Residual baku")
    axs[0].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axs[0].xaxis.set_major_locator(mdates.DayLocator(interval=4))
    axs[0].yaxis.set_major_formatter(dec(1))

    plot_acf(resid, lags=48, ax=axs[1], zero=False, title="ACF residual",
             markersize=2, lw=.8, auto_ylims=True)
    axs[1].set_xlabel("Lag (jam)")
    axs[1].yaxis.set_major_formatter(dec(1))

    (osm, osr), (slope, intercept, _) = stats.probplot(resid, dist="norm")
    axs[2].plot(osm, osr, ".", ms=1.5, color=C1)
    axs[2].plot(osm, slope * np.array(osm) + intercept, color=C2, lw=.6)
    axs[2].set_title("Q–Q plot residual")
    axs[2].set_xlabel("Kuantil teoretis")
    axs[2].set_ylabel("Kuantil sampel")
    axs[2].xaxis.set_major_formatter(dec(1))
    axs[2].yaxis.set_major_formatter(dec(1))

    for ax in axs[:2]:
        for ln in ax.lines:
            ln.set_linewidth(.7)
    save_fig(fig, "g5_diagnostik.png")


# =============================================================================
# 6. Peramalan & akurasi
# =============================================================================
def best_nonseasonal_arima(ly):
    """Cari ARIMA nonmusiman dengan AIC terkecil; mengembalikan (orde, hasil)."""
    best_order, best_aic, best_res = None, 1e9, None
    for p, d, q in itertools.product(range(4), range(2), range(4)):
        try:
            r = SARIMAX(ly, order=(p, d, q), enforce_stationarity=False,
                        enforce_invertibility=False).fit(disp=False, maxiter=200)
            if r.aic < best_aic:
                best_order, best_aic, best_res = (p, d, q), r.aic, r
        except Exception:
            pass
    return best_order, best_res


def forecast_and_compare(tr, te, ly, res, airline, order, sorder, R):
    """Ramal data uji dengan SARIMA terpilih dan model pembanding; hitung akurasi."""
    fc = res.get_forecast(H)
    ci = fc.conf_int(alpha=ALPHA)
    f_sar = pd.Series(back_transform(fc.predicted_mean), index=te.index)
    lo = np.exp(ci.iloc[:, 0].values)
    hi = np.exp(ci.iloc[:, 1].values)
    R["pi_cover"] = float(((te.values >= lo) & (te.values <= hi)).mean() * 100)

    models = {SNAIVE: np.tile(tr.values[-S:], H // S)}

    arima_order, arima_res = best_nonseasonal_arima(ly)
    R["arima_order"] = list(arima_order)
    models[f"ARIMA{arima_order} nonmusiman"] = back_transform(arima_res.forecast(H))

    hw_add = ExponentialSmoothing(tr, trend=None, seasonal="add", seasonal_periods=S).fit()
    hw_mul = ExponentialSmoothing(tr, trend=None, seasonal="mul", seasonal_periods=S).fit()
    hw_damped = ExponentialSmoothing(ly, trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=S).fit()
    models[HW_ADD] = hw_add.forecast(H).values
    models["Holt-Winters multiplikatif"] = hw_mul.forecast(H).values
    models["Holt-Winters redaman (log)"] = back_transform(hw_damped.forecast(H).values)
    models["SARIMA (0,1,1)(0,1,1)24 [airline]"] = back_transform(airline.forecast(H))
    sel_key = f"SARIMA{order}{sorder[:3]}24 [terpilih]"
    models[sel_key] = f_sar.values

    R["models_aic"] = {"hw_add": hw_add.aic, "hw_mul": hw_mul.aic}
    R["lb_hw_resid"] = ljung_box(hw_add.resid, lags=[24, 48])
    R["acc"] = {k: metrics(te, v) for k, v in models.items()}
    R["acc_train_sarima"] = metrics(tr[S + 1:], np.exp(res.fittedvalues[S + 1:]))
    R["sel_key"] = sel_key
    return models, f_sar, lo, hi, sel_key


def rolling_origin(y, order, sorder, sel_key, R):
    """Validasi rolling-origin (h = 24, 4 origin) untuk model utama."""
    roll = {SNAIVE: [], HW_ADD: [], sel_key: []}
    for o in [96, 72, 48, 24]:
        trn = y.iloc[:len(y) - o]
        tst = y.iloc[len(y) - o:len(y) - o + 24]
        roll[SNAIVE].append(metrics(tst, trn.values[-S:])["MAPE"])
        hw = ExponentialSmoothing(trn, seasonal="add", seasonal_periods=S).fit()
        roll[HW_ADD].append(metrics(tst, hw.forecast(24).values)["MAPE"])
        sar = fit_sarima(np.log(trn), order, sorder)
        roll[sel_key].append(metrics(tst, np.exp(sar.forecast(24)))["MAPE"])
    R["rolling_mape"] = {k: dict(vals=v, mean=float(np.mean(v))) for k, v in roll.items()}


def diebold_mariano_tests(te, f_sar, models, R):
    """Diebold-Mariano: SARIMA terpilih vs HW aditif dan vs seasonal naive."""
    e_sar = te.values - f_sar.values
    R["dm_vs_hw"] = diebold_mariano(e_sar, te.values - models[HW_ADD])
    R["dm_vs_naive"] = diebold_mariano(e_sar, te.values - models[SNAIVE])


def plot_forecast(tr, te, f_sar, lo, hi, models):
    """G6: ramalan SARIMA dan Holt-Winters pada data uji."""
    fig, ax = plt.subplots(figsize=(FW, 2.0))
    last = tr[-72:]
    ax.plot(last.index, last, color=C1, label="Data latih (3 hari terakhir)")
    ax.plot(te.index, te, color="black", label="Aktual (data uji)")
    ax.plot(te.index, f_sar, color=C2, label="Ramalan SARIMA")
    ax.fill_between(te.index, lo, hi, color=C2, alpha=.15, lw=0, label="Interval prediksi 95%")
    ax.plot(te.index, models[HW_ADD], color=C4, ls="--", lw=.7, label=HW_ADD)
    ax.set_ylabel("Request per jam")
    ax.set_xlabel("Waktu (19–23 April 2014)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=12))
    ax.yaxis.set_major_formatter(thousands())
    ax.legend(frameon=False, ncol=2, loc="upper left")
    ax.set_ylim(0, 4200)
    save_fig(fig, "g6_peramalan.png")


# =============================================================================
# 7. Model akhir & ramalan 24 jam ke depan
# =============================================================================
def final_forecast(y, order, sorder, R):
    """Estimasi ulang model pada seluruh data dan ramal 24 jam ke depan."""
    full = fit_sarima(np.log(y), order, sorder)
    ff = full.get_forecast(24)
    mean = ff.predicted_mean
    ci = ff.conf_int()
    R["final_params"] = {k: float(full.params[k]) for k in full.params.index}
    R["final_fc_24"] = dict(mean=float(np.exp(mean).mean()),
                            peak=float(np.exp(mean).max()),
                            peak_t=str(mean.index[int(np.argmax(mean.values))]))
    pd.DataFrame({"timestamp": mean.index,
                  "ramalan": np.exp(mean.values),
                  "bawah95": np.exp(ci.iloc[:, 0].values),
                  "atas95": np.exp(ci.iloc[:, 1].values)}
                 ).round(1).to_csv(os.path.join(OUT_DIR, "ramalan_24jam.csv"), index=False)


def save_outputs(te, f_sar, lo, hi, models, R):
    """Simpan ramalan data uji, versi pustaka, dan results.json."""
    pd.DataFrame({"timestamp": te.index, "aktual": te.values, "ramalan_sarima": f_sar.values,
                  "bawah95": lo, "atas95": hi,
                  "ramalan_hw_aditif": models[HW_ADD],
                  "ramalan_snaive": models[SNAIVE]}
                 ).round(1).to_csv(os.path.join(OUT_DIR, "ramalan_data_uji.csv"), index=False)
    R["versions"] = dict(python=sys.version.split()[0], numpy=np.__version__,
                         pandas=pd.__version__, scipy=scipy.__version__,
                         statsmodels=statsmodels.__version__, matplotlib=matplotlib.__version__)
    with open(os.path.join(OUT_DIR, "results.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print(json.dumps(R, indent=1, default=float)[:9000])


# =============================================================================
# 8. Gambar alur prosedur (Gambar 1)
# =============================================================================
def plot_flowchart():
    """G1: diagram alur prosedur analisis (8 langkah)."""
    steps = ["1. Akuisisi data\nNAB: ELB request\n(5 menit, 4.032 titik)",
             "2. Praproses\nagregasi per jam,\nproporsi jam tak lengkap",
             "3. Pembagian data\nlatih 288 jam\nuji 48 jam",
             "4. Eksplorasi\nplot, STL, ACF/PACF",
             "5. Uji stasioneritas\nADF dan KPSS;\ntransformasi log, differencing",
             "6. Identifikasi & estimasi\ngrid SARIMA (BIC)\npembanding: HW, ARIMA, naive",
             "7. Diagnostik residual\nLjung–Box, Shapiro–Wilk",
             "8. Peramalan & evaluasi\nRMSE, MAE, MAPE,\nrolling-origin, Diebold–Mariano"]
    pos = [(0, 1.1), (1, 1.1), (2, 1.1), (3, 1.1), (3, 0.1), (2, 0.1), (1, 0.1), (0, 0.1)]

    fig, ax = plt.subplots(figsize=(FW, 2.0))
    ax.axis("off")
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 2)
    for (x, yv), text in zip(pos, steps):
        ax.add_patch(FancyBboxPatch((x + .05, yv), .88, .8,
                                    boxstyle="round,pad=0.01,rounding_size=0.04",
                                    fc="#eaf1f8", ec=C1, lw=.7))
        ax.text(x + .49, yv + .4, text, ha="center", va="center", fontsize=5.6, linespacing=1.25)

    arrow = dict(arrowstyle="-|>", lw=.7, color=C3, mutation_scale=6)
    for (x1, y1), (x2, y2) in zip(pos[:-1], pos[1:]):
        if y1 == y2:  # panah mendatar
            start, end = (x1 + .93, x2 + .05) if x2 > x1 else (x1 + .05, x2 + .93)
            ax.annotate("", xy=(end, y1 + .4), xytext=(start, y1 + .4), arrowprops=arrow)
        else:         # panah turun ke baris berikutnya
            ax.annotate("", xy=(x2 + .49, y2 + .8), xytext=(x1 + .49, y1), arrowprops=arrow)
    save_fig(fig, "g1_alur.png", pad=.2)


# =============================================================================
# Program utama
# =============================================================================
def main():
    warnings.filterwarnings("ignore")
    np.random.seed(SEED)
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    setup_plot_style()
    R = {}  # semua hasil -> out/results.json

    # 1. Data & deskriptif
    y = load_data(R)
    tr, te = split_data(y, R)
    descriptive_analysis(y, tr, te, R)
    ly = np.log(tr)

    # 2. Uji stasioneritas
    stationarity_analysis(tr, ly, R)

    # 3. Gambar eksplorasi & kandidat orde
    plot_series(y, tr, te)
    plot_hourly_boxplot(y)
    plot_acf_pacf(ly)
    candidate_orders(ly, R)

    # 4. Identifikasi & estimasi
    order, sorder = grid_search_sarima(ly, R)
    res, airline = estimate_models(ly, order, sorder, R)

    # 5. Diagnostik residual
    resid = residual_diagnostics(res, R)
    plot_diagnostics(resid)

    # 6. Peramalan & akurasi
    models, f_sar, lo, hi, sel_key = forecast_and_compare(tr, te, ly, res, airline, order, sorder, R)
    rolling_origin(y, order, sorder, sel_key, R)
    diebold_mariano_tests(te, f_sar, models, R)
    plot_forecast(tr, te, f_sar, lo, hi, models)

    # 7. Model akhir & simpan hasil
    final_forecast(y, order, sorder, R)
    save_outputs(te, f_sar, lo, hi, models, R)

    # 8. Gambar alur prosedur
    plot_flowchart()


if __name__ == "__main__":
    main()
