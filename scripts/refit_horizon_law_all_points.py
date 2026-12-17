"""Refit the BTC horizon law p*(h) = a*h^b on ALL daily walk-forward observations (not the 5 horizon means)."""
import json
import numpy as np, pandas as pd
from scipy.optimize import curve_fit

d = pd.read_parquet("results/BTC_USD_expanding_wf.parquet")
h, p = d.horizon.values.astype(float), d.p_star.values
r2 = lambda y, f: 1 - ((y - f) ** 2).sum() / ((y - y.mean()) ** 2).sum()
(a, b), _ = curve_fit(lambda h, a, b: a * h ** b, h, p, p0=[1, -0.1])          # level-scale least squares
X = np.c_[np.ones_like(h), np.log(h)]
bl = np.linalg.lstsq(X, np.log(p), rcond=None)[0]                               # log-log OLS
lh, lp = pd.Series(np.log(h)), pd.Series(np.log(p))
g = d.timestamp.values
xw = lh - lh.groupby(g).transform("mean"); yw = lp - lp.groupby(g).transform("mean")
bw = (xw * yw).sum() / (xw ** 2).sum()
yrs = d.timestamp.dt.year.values; rng = np.random.default_rng(0); boot = []
for _ in range(1000):
    s = rng.choice(np.unique(yrs), len(np.unique(yrs)))
    idx = np.concatenate([np.where(yrs == y)[0] for y in s])
    boot.append(np.linalg.lstsq(X[idx], np.log(p[idx]), rcond=None)[0][1])
out = dict(N=len(d), level_fit=dict(a=a, b=b, R2=r2(p, a * h ** b)),
           loglog_fit=dict(a=float(np.exp(bl[0])), b=float(bl[1]), R2_log=r2(np.log(p), X @ bl)),
           old_law_R2_all_points=r2(p, 0.960 * h ** -0.136),
           within_date=dict(b=float(bw), R2=r2(yw.values, (bw * xw).values)),
           date_level_share_of_log_variance=r2(lp.values, lp.groupby(g).transform("mean").values),
           loglog_b_year_block_bootstrap_90=list(np.percentile(boot, [5, 95])))
json.dump(out, open("results/btc_horizon_law_all_points.json", "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
