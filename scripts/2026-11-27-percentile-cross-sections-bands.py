"""Temperature cross-sections of the global NN against the quadratic benchmark,
at the 10th, 50th and 90th percentiles of observed precipitation, with
country-cluster bootstrap bands on the network.

    python scripts/2026-11-27-percentile-cross-sections-bands.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _repo_root():
    for q in Path(__file__).resolve().parents:
        if (q / "config" / "config.yaml").exists():
            return q
    raise SystemExit("repo root not found: no config/config.yaml above this file")


ROOT = _repo_root()
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "archive"))
from hdf5_min import read_weights                                   # noqa: E402


def _figures_dir():
    for q in (ROOT / "paper", ROOT.parent / "Paper", ROOT.parent / "paper"):
        if (q / "Figures").is_dir():
            return q / "Figures"
    raise SystemExit("no Figures directory found beside or inside the repo root")


RUN = ROOT / "runs/estimation/2026-08-27_11-01-35_global_IC_country_trends"
BOOT = ROOT / "runs/bootstrap/2026-08-29_20-56-38global_IC"
NODE = "(2,)"
DATA = ROOT / "data/MainData.xlsx"
OUT = _figures_dir() / "Results"
PCTS = (10, 50, 90)
DATA_END = 2024
NN_C, QD_C, BAND_C = "#1f77b4", "#d62728", "#1f77b4"


def swish(z):
    return z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def nn_surface(weights_h5, Tz, Pz):
    w = read_weights(str(weights_h5))
    order = lambda n: 0 if "_" not in n else int(n.split("_")[1])
    names = sorted({k.split("/")[1] for k in w if k.startswith("layers/")}, key=order)
    h = np.stack([Tz.ravel(), Pz.ravel()], axis=-1)
    for n in names:
        W = np.asarray(w[f"layers/{n}/vars/0"], float)
        h = h @ W
        b = f"layers/{n}/vars/1"
        if b in w:
            h = swish(h + np.asarray(w[b], float))
    return h[..., 0].reshape(Tz.shape)


def within_fit(df, cols):
    cc, yy = pd.Categorical(df.CountryCode), pd.Categorical(df.Year)
    n = len(df)
    D1 = np.zeros((n, len(cc.categories))); D1[np.arange(n), cc.codes] = 1.0
    D2 = np.zeros((n, len(yy.categories))); D2[np.arange(n), yy.codes] = 1.0
    t = df.Year.to_numpy(float); t -= t.mean()
    W = np.hstack([D1, D2, D1 * t[:, None], D1 * (t ** 2)[:, None]])
    B = np.linalg.pinv(W.T @ W) @ W.T
    ann = lambda v: v - W @ (B @ v)
    X = np.column_stack([df[c].to_numpy(float) for c in cols])
    Xt = np.column_stack([ann(X[:, k]) for k in range(X.shape[1])])
    return np.linalg.lstsq(Xt, ann(df.GrowthWDI.to_numpy(float)), rcond=None)[0]


d = pd.read_excel(DATA)
d = d[d.Year <= DATA_END].dropna(subset=["GrowthWDI", "TempPopWeight", "PrecipPopWeight"])
mT, sT = np.nanmean(d.TempPopWeight), np.nanstd(d.TempPopWeight)
mP, sP = np.nanmean(d.PrecipPopWeight), np.nanstd(d.PrecipPopWeight)

z = np.load(BOOT / "bootstrap_bands.npz", allow_pickle=True)
Tg, Pg = z["T"][0, :], z["P"][:, 0]
pi, ti = (int(x) for x in z["center_idx"])
T, P = np.meshgrid(Tg, Pg)

S = np.load(BOOT / "bootstrap_surfaces.npy")[:, 0].astype(float)
assert S.shape[1:] == T.shape, (S.shape, T.shape)
ok = np.isfinite(S).all(axis=(1, 2))
S = S[ok]

Z = nn_surface(RUN / "parameters" / f"{NODE}.weights.h5", (T - mT) / sT, (P - mP) / sP)
Z = Z - Z[pi, ti]
S = S - S[:, pi, ti][:, None, None]

q = within_fit(d.assign(T=d.TempPopWeight, T2=d.TempPopWeight ** 2,
                        Pm=d.PrecipPopWeight / 1000.0,
                        Pm2=(d.PrecipPopWeight / 1000.0) ** 2),
               ["T", "T2", "Pm", "Pm2"])

print(f"data {len(d):,} rows | T ~ ({mT:.3f}, {sT:.3f}) | P ~ ({mP:.1f}, {sP:.1f})")
print(f"draws {S.shape[0]}/{len(ok)} finite | centred at T={Tg[ti]:.2f}C, P={Pg[pi]:.0f}mm")
print(f"quadratic coefs T {q[0]:+.5f}  T2 {q[1]:+.6f}  Pm {q[2]:+.5f}  Pm2 {q[3]:+.5f}")

fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), sharey=True)
for ax, pc in zip(axes, PCTS):
    p0 = float(np.percentile(d.PrecipPopWeight, pc))
    j = int(np.argmin(np.abs(Pg - p0)))
    lo, hi = np.percentile(S[:, j, :], [2.5, 97.5], axis=0)
    ax.fill_between(Tg, lo, hi, color=BAND_C, alpha=0.18, lw=0,
                    label="95% bootstrap" if pc == PCTS[0] else None)
    ax.plot(Tg, Z[j], color=NN_C, lw=1.8, label=f"NN {NODE}" if pc == PCTS[0] else None)
    pm = p0 / 1000.0
    qc = q[0] * Tg + q[1] * Tg ** 2 + q[2] * pm + q[3] * pm ** 2
    qc = qc - (q[0] * Tg[ti] + q[1] * Tg[ti] ** 2 + q[2] * pm + q[3] * pm ** 2)
    ax.plot(Tg, qc, color=QD_C, lw=1.6, ls="--",
            label="Quadratic benchmark" if pc == PCTS[0] else None)

    h, edges = np.histogram(d.TempPopWeight, bins=30, range=(Tg[0], Tg[-1]))
    base, span = ax.get_ylim()[0], 0.12 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    ax.bar(edges[:-1], h / h.max() * span, width=np.diff(edges), bottom=base,
           align="edge", color="0.7", alpha=0.55, lw=0, zorder=0)

    ax.axhline(0, color="0.3", lw=0.8, ls=":")
    ax.axvline(Tg[ti], color="0.3", lw=0.8, ls=":")
    ax.set_title(f"{pc}th pct precip ({pm:.2f} m)")
    ax.set_xlabel("Temperature (°C)")
    ax.set_xlim(Tg[0], Tg[-1])
axes[0].set_ylabel("Δ ln(GDP), centred at mean T")
axes[0].legend(frameon=False, fontsize=9, loc="lower left")
fig.tight_layout()

OUT.mkdir(parents=True, exist_ok=True)
stem = f"{BOOT.name}_nn_vs_quadratic_percentiles_bands"
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", dpi=200)
print(f"-> {OUT / (stem + '.pdf')}")

for pc in PCTS:
    p0 = float(np.percentile(d.PrecipPopWeight, pc))
    j = int(np.argmin(np.abs(Pg - p0)))
    lo, hi = np.percentile(S[:, j, :], [2.5, 97.5], axis=0)
    pm = p0 / 1000.0
    qc = q[0] * Tg + q[1] * Tg ** 2 + q[2] * pm + q[3] * pm ** 2
    qc = qc - (q[0] * Tg[ti] + q[1] * Tg[ti] ** 2 + q[2] * pm + q[3] * pm ** 2)
    inside = ((qc >= lo) & (qc <= hi)).mean()
    print(f"p{pc:<3} NN@0C {Z[j][0]:+.4f}  NN@30C {Z[j][-1]:+.4f}  "
          f"band@30C [{lo[-1]:+.4f},{hi[-1]:+.4f}]  "
          f"quadratic inside the band over {inside:.0%} of the T range")
