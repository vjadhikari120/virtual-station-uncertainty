"""Figures for the Monte Carlo and Bayesian results: discharge bands, input contributions and posterior.

Run from this folder after manning_uncertainty.py; reads and writes out/.
"""

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

mc = pd.read_csv("out/mc_results_by_date.csv", parse_dates=["date"])
b = pd.read_csv("out/bayes_results_by_date.csv", parse_dates=["date"])
post = pd.read_csv("out/bayes_posterior_samples.csv")
con = pd.read_csv("out/mc_contribution_by_season.csv", index_col=0)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
# Fig 1
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for a, (d, t, lo, hi, med) in zip(
    ax,
    [
        (mc, "Monte Carlo 90% band (inputs only)", "mc_p05", "mc_p95", "mc_p50"),
        (b, "Bayesian 90% predictive band", "pred_p05", "pred_p95", "q_median"),
    ],
):
    a.fill_between(d.date, d[lo], d[hi], color="#9ecae1", alpha=0.7, label=t, step=None)
    a.plot(d.date, d[med], color="#08519c", lw=1, label="SWOT/Manning median")
    m = d.q_source == "measured"
    a.scatter(d.date[m], d.q_gauge[m], c="k", s=22, label="Gauge Q (measured)", zorder=3)
    a.scatter(
        d.date[~m],
        d.q_gauge[~m],
        facecolors="none",
        edgecolors="k",
        s=22,
        label="Gauge Q (rating curve)",
        zorder=3,
    )
    a.set_ylabel("Q (m³/s)")
    a.legend(frameon=False, fontsize=8, loc="upper left")
ax[0].set_title("Discharge at the virtual station with uncertainty")
plt.tight_layout()
plt.savefig("out/fig1_discharge_bands.png", dpi=200)
plt.close()
# Fig 2
cols = ["wse_random", "wse_datum", "geometry", "slope_random", "slope_bias", "n_calibration"]
lab = [
    "WSE (per date)",
    "WSE datum",
    "Cross-section",
    "Slope (per date)",
    "Slope bias",
    "n calibration",
]
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.25
for i, (s, c) in enumerate(zip(["monsoon", "post", "dry"], ["#2c7fb8", "#f0a030", "#7a5195"])):
    ax.barh(np.arange(6) + (i - 1) * w, con.loc[s, cols] * 100, height=w * 0.9, color=c, label=s)
ax.set_yticks(range(6))
ax.set_yticklabels(lab)
ax.invert_yaxis()
ax.set_xlabel("Spread in Q from this input alone (% , 1 sd)")
ax.legend(frameon=False)
ax.set_title("Which input drives the discharge uncertainty")
plt.tight_layout()
plt.savefig("out/fig2_input_contributions.png", dpi=200)
plt.close()
# Fig 3
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(
    np.exp(post["ln slope scale"]), np.exp(post["ln n monsoon"]), s=2, alpha=0.15, color="#2c7fb8"
)
ax[0].set_xlabel("slope multiplier")
ax[0].set_ylabel("n monsoon")
ax[0].set_title("n and slope trade off")
for c, col, l in [
    ("ln n monsoon", "#2c7fb8", "monsoon"),
    ("ln n post-monsoon", "#f0a030", "post-monsoon"),
    ("ln n dry", "#7a5195", "dry"),
]:
    ax[1].hist(
        np.exp(post[c]), bins=60, range=(0.012, 0.09), alpha=0.6, color=col, label=l, density=True
    )
ax[1].set_xlabel("Manning n")
ax[1].legend(frameon=False)
ax[1].set_title("Posterior of n by season")
plt.tight_layout()
plt.savefig("out/fig3_posterior.png", dpi=200)
