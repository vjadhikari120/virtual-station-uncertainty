"""
Uncertainty of Manning discharge at the virtual station (Devghat, Narayani River).

Part 1  Monte Carlo (forward propagation): draw the input errors, push each draw through Manning,
        and see how wide the discharge band is and which input drives it.
Part 2  Bayesian calibration (MCMC): treat n (by season) and a few nuisance terms as unknowns with
        priors, update them with the 31 measured-discharge dates, and report credible / predictive
        intervals for all 66 dates. The 35 rating-curve dates are held out.

Inputs : final_wse_slope_table.csv (66 dates), master_profile.csv (drone DEM + ADCP bed)
Outputs: ./out/*.csv and ./out/*.png
Run    : python manning_uncertainty.py
"""

import json
import os
import time
from multiprocessing import Pool

import emcee
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE = os.environ.get("TABLE", os.path.join(HERE, "data", "final_wse_slope_table.csv"))
PROFILE = os.environ.get("PROFILE", os.path.join(HERE, "data", "master_profile.csv"))
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(42)

# assumptions (change here, everything else follows)
SIG_DATUM = 0.15  # m, shared vertical offset between SWOT WSE (+geoid) and the cross-section datum
SIG_BED = 0.30  # m, shared bed elevation change (ADCP bed is Dec 2025; SWOT dates go back to 2023)
SIG_SLOPE_BIAS = (
    0.20  # relative, shared slope bias (slope never checked against an independent survey)
)
SIG_Q_MEAS = 0.08  # relative error of gauge Q on measured dates
SIG_Q_RATING = 0.10  # relative error of gauge Q on rating-curve dates
N_MC = 5000
SEASONS = ["monsoon", "post", "dry"]

# data
f = pd.read_csv(TABLE)
f["date"] = pd.to_datetime(f["date"])
prof = pd.read_csv(PROFILE).sort_values("chainage").reset_index(drop=True)
x = prof.chainage.values
z0 = prof.elevation.values
is_bed = (prof.source == "adcp_bed").values

wse = f.wse_dem_datum_m.values
sem = f.sem_m.values
S = f.slope_final_m_per_m.values
Qg = f.q_gauge_m3s.values
cal = (f.q_source == "measured").values
sea = f.season.values
sea_idx = np.array([SEASONS.index(s) for s in sea])
nD = len(f)

# relative slope sd: from the CI where the slope was measured, from the spread of measured slopes where it was filled
meas = (f.slope_final_source == "measured_long_reach").values
rel_sd_S = np.full(nD, np.nan)
rel_sd_S[meas] = ((f.slope_final_ci_hi - f.slope_final_ci_lo) / (2 * 1.96)).values[meas] / S[meas]
for k, s in enumerate(SEASONS):
    m = meas & (sea_idx == k)
    v = S[m]
    spread = (
        (np.percentile(v, 75) - np.percentile(v, 25)) / 1.349 / np.median(v)
    )  # robust relative sd
    rel_sd_S[(~meas) & (sea_idx == k)] = spread
assert np.isfinite(rel_sd_S).all()


# hydraulics lookup A(h, bed shift), P(h, bed shift)
def apr(xx, zz, w):
    d1 = w - zz[:-1]
    d2 = w - zz[1:]
    dx = np.diff(xx)
    A = np.zeros_like(dx)
    P = np.zeros_like(dx)
    both = (d1 > 0) & (d2 > 0)
    one = (d1 > 0) ^ (d2 > 0)
    A[both] = (d1[both] + d2[both]) / 2 * dx[both]
    P[both] = np.hypot(dx[both], (zz[1:] - zz[:-1])[both])
    t = d1[one] / (d1[one] - d2[one])
    left = d1[one] > 0
    seg = np.where(left, t * dx[one], (1 - t) * dx[one])
    dep = np.where(left, d1[one], d2[one])
    A[one] = dep * seg / 2
    P[one] = np.hypot(seg, dep)
    return A.sum(), P.sum()


bgrid = np.round(np.arange(-1.2, 1.2001, 0.1), 3)
hgrid = np.round(np.arange(118.0, 134.0, 0.02), 3)
Atab = np.zeros((len(bgrid), len(hgrid)))
Ptab = np.zeros_like(Atab)
for i, b in enumerate(bgrid):
    zz = z0 + b * is_bed
    for j, h in enumerate(hgrid):
        Atab[i, j], Ptab[i, j] = apr(x, zz, h)
Ai = RegularGridInterpolator((bgrid, hgrid), Atab, bounds_error=False, fill_value=None)
Pi = RegularGridInterpolator((bgrid, hgrid), Ptab, bounds_error=False, fill_value=None)


def Kfun(h, b):
    """K = A R^(2/3); h array (per date), b scalar or array same shape."""
    h = np.asarray(h, float)
    b = np.broadcast_to(np.asarray(b, float), h.shape)
    pts = np.stack([b, h], axis=-1)
    A = Ai(pts)
    P = Pi(pts)
    return A * (A / P) ** (2 / 3)


def metrics(Q, O):
    nse = 1 - np.sum((Q - O) ** 2) / np.sum((O - O.mean()) ** 2)
    return dict(
        NSE=nse,
        MAPE=np.mean(np.abs(Q - O) / O) * 100,
        PBIAS=np.sum(Q - O) / np.sum(O) * 100,
        RMSE=np.sqrt(np.mean((Q - O) ** 2)),
    )


# baseline calibration (same as thesis: n by season, min RMSE on the 31 measured dates)
K0 = Kfun(wse, 0.0) * np.sqrt(S)


def fit_n(K, Q):  # closed form for min sum (K/n - Q)^2
    return np.sum(K**2) / np.sum(K * Q)


n_seas = np.array([fit_n(K0[cal & (sea_idx == k)], Qg[cal & (sea_idx == k)]) for k in range(3)])
n_single = fit_n(K0[cal], Qg[cal])
Q_base = K0 / n_seas[sea_idx]
print("baseline n by season", n_seas.round(4), "single", round(n_single, 4))
print(
    "baseline all-66",
    {k: round(v, 3) for k, v in metrics(Q_base, Qg).items()},
    "held-out 35",
    {k: round(v, 3) for k, v in metrics(Q_base[~cal], Qg[~cal]).items()},
)


# PART 1  MONTE CARLO
def draw_inputs(components, N):
    """Return Q draws (N x nD) with only the listed components switched on."""
    out = np.empty((N, nD))
    # bootstrap n by season (resample the calibration dates inside each season)
    for r in range(N):
        h = wse.copy()
        b = 0.0
        Sr = S.copy()
        nn = n_seas.copy()
        if "wse_random" in components:
            h = h + rng.normal(0, sem)
        if "wse_datum" in components:
            h = h + rng.normal(0, SIG_DATUM)
        if "geometry" in components:
            b = rng.normal(0, SIG_BED)
        if "slope_random" in components:
            Sr = Sr * np.exp(rng.normal(0, rel_sd_S))
        if "slope_bias" in components:
            Sr = Sr * np.exp(rng.normal(0, SIG_SLOPE_BIAS))
        if "n_calibration" in components:
            for k in range(3):
                idx = np.where(cal & (sea_idx == k))[0]
                bi = rng.choice(idx, len(idx), replace=True)
                nn[k] = fit_n((Kfun(wse[bi], 0.0) * np.sqrt(S[bi])), Qg[bi])
        out[r] = Kfun(h, b) * np.sqrt(Sr) / nn[sea_idx]
    return out


t0 = time.time()
comps = ["wse_random", "wse_datum", "geometry", "slope_random", "slope_bias", "n_calibration"]
draws = {c: draw_inputs([c], 1500) for c in comps}
draws["all"] = draw_inputs(comps, N_MC)
print("MC done", round(time.time() - t0, 1), "s")


def relsd(D):
    return np.std(np.log(D), axis=0)


contrib = pd.DataFrame({c: relsd(draws[c]) for c in comps + ["all"]})
contrib["season"] = sea
contrib_season = contrib.groupby("season").median().loc[SEASONS]
contrib_season.to_csv(f"{OUT}/mc_contribution_by_season.csv")
print("\nMedian relative sd of Q by source (log sd ~ fraction):\n", contrib_season.round(3))

D = draws["all"]
mc = pd.DataFrame(
    dict(
        date=f.date,
        season=sea,
        q_source=f.q_source,
        q_gauge=Qg,
        q_base=Q_base,
        mc_p05=np.percentile(D, 5, 0),
        mc_p50=np.percentile(D, 50, 0),
        mc_p95=np.percentile(D, 95, 0),
    )
)
mc["mc_halfwidth_pct"] = (mc.mc_p95 - mc.mc_p05) / 2 / mc.mc_p50 * 100
mc["gauge_inside_90"] = (mc.q_gauge >= mc.mc_p05) & (mc.q_gauge <= mc.mc_p95)
mc.to_csv(f"{OUT}/mc_results_by_date.csv", index=False)
print(
    "\nMC 90% band covers gauge Q on",
    mc.gauge_inside_90.mean().round(3),
    "of dates;",
    "by season",
    mc.groupby("season").gauge_inside_90.mean().round(2).to_dict(),
)
print(
    "MC median half-width %, by season",
    mc.groupby("season").mc_halfwidth_pct.median().round(1).to_dict(),
)

# how much of the real scatter do the input errors explain?  compare model-vs-gauge log error with MC log sd
resid = np.log(Q_base / Qg)
cmp = pd.DataFrame(dict(season=sea, obs_resid_sd=resid, mc_sd=relsd(D)))
sc = (
    cmp.groupby("season")
    .agg(
        obs_rmse_log=("obs_resid_sd", lambda v: np.sqrt(np.mean(v**2))),
        mc_sd_log=("mc_sd", "median"),
    )
    .loc[SEASONS]
)
sc["share_explained_by_inputs_pct"] = (sc.mc_sd_log**2 / sc.obs_rmse_log**2 * 100).clip(upper=100)
sc.to_csv(f"{OUT}/mc_scatter_explained.csv")
print("\nObserved misfit vs MC spread:\n", sc.round(3))

# PART 2  BAYESIAN (emcee)
gK = (np.log(Kfun(wse + 0.05, 0.0)) - np.log(Kfun(wse - 0.05, 0.0))) / 0.10  # dlnK/dh per date
sigQ = np.where(cal, SIG_Q_MEAS, SIG_Q_RATING)
LN_PRIOR_N, SD_PRIOR_N = np.log(0.035), 0.5
names = [
    "ln n monsoon",
    "ln n post-monsoon",
    "ln n dry",
    "ln slope scale",
    "datum offset (m)",
    "bed shift (m)",
    "ln resid sd",
]


def split(theta):
    return theta[:3], theta[3], theta[4], theta[5], np.exp(theta[6])


def log_prior(theta):
    lnn, lphi, dlt, b, lsx = theta[:3], theta[3], theta[4], theta[5], theta[6]
    if (
        np.any(np.abs(lnn - LN_PRIOR_N) > 3)
        or abs(b) > 1.15
        or abs(dlt) > 1.5
        or not (-6 < lsx < 0.5)
    ):
        return -np.inf
    sx = np.exp(lsx)
    lp = -0.5 * np.sum(((lnn - LN_PRIOR_N) / SD_PRIOR_N) ** 2)
    lp += (
        -0.5 * (lphi / SIG_SLOPE_BIAS) ** 2
        - 0.5 * (dlt / SIG_DATUM) ** 2
        - 0.5 * (b / SIG_BED) ** 2
    )
    lp += -0.5 * (sx / 0.3) ** 2 + lsx  # half-normal(0.3) on sx, with Jacobian for ln sx
    return lp


def mu_sd(theta):
    lnn, lphi, dlt, b, sx = split(theta)
    K = Kfun(wse + dlt, b) * np.sqrt(S)
    mu = np.log(K) + 0.5 * lphi - lnn[sea_idx]
    var = sigQ**2 + (0.5 * rel_sd_S) ** 2 + (gK * sem) ** 2 + sx**2
    return mu, np.sqrt(var)


def log_post(theta, use):
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    mu, sd = mu_sd(theta)
    r = np.log(Qg[use]) - mu[use]
    return lp - 0.5 * np.sum((r / sd[use]) ** 2 + 2 * np.log(sd[use]))


def sample(use, nsteps=3000, nburn=1000, nwalk=32, seed=1):
    r = np.random.default_rng(seed)
    p0 = np.concatenate([np.log(n_seas), [0, 0, 0, np.log(0.15)]])
    pos = p0 + 0.02 * r.standard_normal((nwalk, 7))
    sam = emcee.EnsembleSampler(nwalk, 7, log_post, args=(use,))
    sam.run_mcmc(pos, nsteps, progress=False)
    return sam.get_chain(discard=nburn, thin=5, flat=True), sam


def loo_one(i):
    use = cal.copy()
    use[i] = False
    ch, _ = sample(use, nsteps=1500, nburn=500, nwalk=28, seed=100 + i)
    sel = ch[rng.choice(len(ch), 400, replace=False)]
    mus = []
    sds = []
    for th in sel:
        m, s = mu_sd(th)
        mus.append(m[i])
        sds.append(s[i])
    mus = np.array(mus)
    sds = np.array(sds)
    draw = mus + sds * np.random.default_rng(i).standard_normal(len(mus))
    return (
        i,
        np.exp(np.median(draw)),
        np.exp(np.percentile(draw, 5)),
        np.exp(np.percentile(draw, 95)),
    )


if __name__ == "__main__":
    t0 = time.time()
    chain, sam = sample(cal, nsteps=4000, nburn=1500, nwalk=40)
    try:
        tau = sam.get_autocorr_time(tol=0)
        print("\nautocorr time (steps):", np.round(tau, 0), " chain length per walker 4000")
    except Exception as e:
        print("autocorr:", e)
    print("MCMC done", round(time.time() - t0, 1), "s;", len(chain), "samples")
    post = pd.DataFrame(chain, columns=names)
    summ = pd.DataFrame(
        {"median": post.median(), "p05": post.quantile(0.05), "p95": post.quantile(0.95)}
    )
    for c in names[:3] + [names[3]] + [names[6]]:
        summ.loc[c.replace("ln ", ""), ["median", "p05", "p95"]] = np.exp(
            summ.loc[c, ["median", "p05", "p95"]]
        ).values
    summ = summ.drop(index=[c for c in names[:4] + [names[6]] if c in summ.index])
    summ.index = [
        "n monsoon",
        "n post-monsoon",
        "n dry",
        "slope scale",
        "resid sd (log)",
        "datum offset (m)",
        "bed shift (m)",
    ][:0] + list(summ.index)
    summ.to_csv(f"{OUT}/bayes_parameter_summary.csv")
    print("\nPosterior (median, 5%, 95%):\n", summ.round(4))
    cor = post.corr().round(2)
    cor.to_csv(f"{OUT}/bayes_correlations.csv")
    print(
        "\ncorr(ln n_monsoon, ln slope scale) =",
        cor.loc["ln n monsoon", "ln slope scale"],
        " corr(ln n_dry, ln slope scale) =",
        cor.loc["ln n dry", "ln slope scale"],
    )
    post.sample(4000, random_state=0).to_csv(f"{OUT}/bayes_posterior_samples.csv", index=False)

    # predictive for all 66 dates
    sel = chain[rng.choice(len(chain), 3000, replace=False)]
    qc = np.empty((len(sel), nD))
    qp = np.empty_like(qc)
    for j, th in enumerate(sel):
        lnn, lphi, dlt, b, sx = split(th)
        Sj = S * np.exp(rng.normal(0, rel_sd_S) + 0.5 * 0)  # latent slope draw around the data
        hj = wse + dlt + rng.normal(0, sem)
        Qtrue = Kfun(hj, b) * np.sqrt(Sj * np.exp(lphi)) / np.exp(lnn)[sea_idx]
        qc[j] = Qtrue  # credible band for the true discharge (no residual, no gauge error)
        qp[j] = Qtrue * np.exp(
            rng.normal(0, np.sqrt(sx**2 + sigQ**2))
        )  # predictive band for a gauge reading
    bay = pd.DataFrame(
        dict(
            date=f.date,
            season=sea,
            q_source=f.q_source,
            q_gauge=Qg,
            calibration=cal,
            q_median=np.median(qc, 0),
            cred_p05=np.percentile(qc, 5, 0),
            cred_p95=np.percentile(qc, 95, 0),
            pred_p05=np.percentile(qp, 5, 0),
            pred_p95=np.percentile(qp, 95, 0),
        )
    )
    bay["pred_inside_90"] = (bay.q_gauge >= bay.pred_p05) & (bay.q_gauge <= bay.pred_p95)
    bay["cred_halfwidth_pct"] = (bay.cred_p95 - bay.cred_p05) / 2 / bay.q_median * 100
    bay.to_csv(f"{OUT}/bayes_results_by_date.csv", index=False)
    summ2 = {}
    for nm, m in [("all 66", np.ones(nD, bool)), ("calibration 31", cal), ("held-out 35", ~cal)]:
        mm = metrics(bay.q_median.values[m], Qg[m])
        mm["coverage90"] = bay.pred_inside_90[m].mean()
        summ2[nm] = mm
    summ2 = pd.DataFrame(summ2).T
    summ2.to_csv(f"{OUT}/bayes_skill_and_coverage.csv")
    print("\n", summ2.round(3))
    print(
        "\ncredible half-width % by season",
        bay.groupby("season").cred_halfwidth_pct.median().round(1).to_dict(),
    )
    print(
        "coverage by season (predictive 90%)",
        bay.groupby("season").pred_inside_90.mean().round(2).to_dict(),
    )

    # leave-one-out over the 31 measured dates
    t1 = time.time()
    idx = np.where(cal)[0]
    with Pool(2) as pool:
        res = pool.map(loo_one, idx)
    loo = pd.DataFrame(res, columns=["i", "q_loo", "p05", "p95"]).set_index("i")
    loo["q_gauge"] = Qg[loo.index]
    loo["season"] = sea[loo.index]
    loo["date"] = f.date.values[loo.index]
    loo["inside"] = (loo.q_gauge >= loo.p05) & (loo.q_gauge <= loo.p95)
    loo.to_csv(f"{OUT}/bayes_loo_by_date.csv")
    ml = metrics(loo.q_loo.values, loo.q_gauge.values)
    ml["coverage90"] = loo.inside.mean()
    # frequentist LOO for the same data (thesis number): refit seasonal n without the date
    qf = []
    for i in idx:
        k = sea_idx[i]
        use = cal & (sea_idx == k)
        use[i] = False
        qf.append(K0[i] / fit_n(K0[use], Qg[use]))
    mf = metrics(np.array(qf), Qg[idx])
    print(
        "\nLOO Bayesian:",
        {k: round(v, 3) for k, v in ml.items()},
        " LOO least-squares seasonal n:",
        {k: round(v, 3) for k, v in mf.items()},
        "| LOO time",
        round(time.time() - t1),
        "s",
    )
    pd.DataFrame({"bayes_loo": ml, "lsq_loo": mf}).T.to_csv(f"{OUT}/loo_summary.csv")
    json.dump(
        dict(n_seas=n_seas.tolist(), n_single=float(n_single)), open(f"{OUT}/baseline_n.json", "w")
    )
