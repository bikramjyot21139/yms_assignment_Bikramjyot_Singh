#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will trade more than 2% away from the
previous close at some point during the day.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Self-contained, standard library only. Every feature for day D is computed from the info files
dated <= D (public before 09:15 on D). The model is the average of a logistic regression on the
label and a Gaussian regression on log(max move), both linear in the same 7 standardised features.
The coefficients and the threshold in MODEL below were fitted on the training dates only
(see NOTES.md).
"""
import argparse
import csv
import json
import math
import os

# ---- learned parameters ----------------------------------------------------------------------
MODEL = {
 "features": [
  "log_iv",
  "mkt_log_rng5",
  "zscore",
  "log_rng20",
  "rng1_over_iv",
  "hit_rate_hist",
  "log_vol_surge"
 ],
 "mean": [
  -4.105834627841295,
  -3.797012268150302,
  -0.7132216903366775,
  -3.740875758202413,
  1.3930343573545823,
  0.5028516913336758,
  0.03565493690201968
 ],
 "scale": [
  0.22699474978438547,
  0.18497846482984734,
  0.7215682329749274,
  0.234387465842956,
  0.5897983896919042,
  0.12576014341956646,
  0.4258298257395137
 ],
 "logit_coef": [
  -0.1893796614252875,
  0.49866375697298415,
  0.735263624745145,
  0.1490317459897146,
  0.052296001661128175,
  0.03880302116668224,
  0.09220150689851055
 ],
 "logit_intercept": -0.321188581668322,
 "logmove_coef": [
  -0.07993159735467475,
  0.13973873289355404,
  0.22108463781174206,
  0.05891654837990705,
  0.03058166027036734,
  0.017920615026058143,
  0.02562945331573998
 ],
 "logmove_intercept": 0.6113188053582398,
 "logmove_sd": 0.48768810306050864,
 "threshold": 0.73,
 "trained_on": "68 training dates (20260304..20261027), non-masked"
}


# ---- features -------------------------------------------------------------------------------
# Features (all from info files dated <= D):
#   log_iv         log of the option-implied daily sd, vix / 100 / sqrt(252)
#   zscore         vix_zscore_smooth (implied vol versus the whole F&O universe)
#   log_rng20      log of the stock's average high-low range over its last 20 known days
#   rng1_over_iv   yesterday's high-low range divided by the implied daily sd
#   hit_rate_hist  share of the stock's past days with a >2% move (shrunk towards 40%)
#   log_vol_surge  log(yesterday's traded value / 20-day median traded value)
#   mkt_log_rng5   log of the median across stocks of each stock's last-5-day average range
#                  (market-wide "how wild has it been lately", the same for all 50 rows)
# The previous day's realised move is read from the files themselves: day D's phi/plo/pclose give
# the previous day's range, and the previous trading day's own pclose turns it into that day's
# exact max move. Blank values (only in the practice files) fall back to the latest known value.
SQRT252 = math.sqrt(252.0)
FIELDS = ['pclose', 'phi', 'plo', 'pvolume', 'mddv_20', 'vix', 'vix_zscore_smooth']
FEATURE_NAMES = ['log_iv', 'mkt_log_rng5', 'zscore', 'log_rng20', 'rng1_over_iv',
                 'hit_rate_hist', 'log_vol_surge']


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_info_dir(path, upto=None):
    """{date: {name: row}} for every <date>_n50.info.csv in `path` dated <= upto."""
    out = {}
    for fn in sorted(os.listdir(path)):
        if not fn.endswith('_n50.info.csv'):
            continue
        d = fn[:8]
        if upto is not None and d > upto:
            continue
        with open(os.path.join(path, fn), newline='') as f:
            rows = {}
            for r in csv.DictReader(f):
                row = {k: num(r.get(k)) for k in FIELDS}
                row['vix_asof'] = (r.get('vix_asof') or '').strip() or None
                rows[r['name'].strip()] = row
            out[d] = rows
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _median(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def stock_history(info, dates, name):
    """One entry per available info file (date order) with the realised values it reveals:
      rng = (phi - plo) / pclose : the previous trading day's high-low range
      mm  = max(phi - pp, pp - plo) / pp, pp = the close before that day (taken from the previous
            trading day's own info file): exactly that previous day's "max move", i.e. its label
    """
    hist = []
    for d in dates:
        r = info[d].get(name)
        if r is None:
            continue
        pc, hi, lo = r['pclose'], r['phi'], r['plo']
        rng = (hi - lo) / pc if pc and hi and lo else None
        mm = None
        p = r['vix_asof']                      # previous trading day
        if p and p in info and name in info[p]:
            pp = info[p][name]['pclose']
            if pp and hi and lo:
                mm = max(hi - pp, pp - lo) / pp
        hist.append(dict(date=d, rng=rng, mm=mm, vix=r['vix'], zs=r['vix_zscore_smooth']))
    return hist


def _last(hist, key, k):
    return [h[key] for h in hist if h[key] is not None][-k:]


def build_features(info, date, names=None):
    """{name: {feature: value}} for `date`, from the info files dated <= date only.

    Blank values (only in the practice files, never during grading) are replaced by the stock's
    latest known value, so every stock always gets a prediction."""
    dates = sorted(d for d in info if d <= date)
    today = info[date]
    names = names or sorted(today)
    raw = {}
    for s in names:
        hist = stock_history(info, dates, s)
        r = today.get(s) or {k: None for k in FIELDS}
        vix = r['vix'] or _mean(_last(hist, 'vix', 1))
        zs = r['vix_zscore_smooth'] if r['vix_zscore_smooth'] is not None else _mean(_last(hist, 'zs', 1))
        rngs = _last(hist, 'rng', 20)
        rng5, rng20 = _mean(rngs[-5:]), _mean(rngs)
        here = hist[-1] if hist and hist[-1]['date'] == date else None
        rng1 = here['rng'] if here and here['rng'] is not None else rng5
        mms = [h['mm'] for h in hist if h['mm'] is not None]
        surge = r['pvolume'] / r['mddv_20'] if r['pvolume'] and r['mddv_20'] else None
        raw[s] = dict(vix=vix, zs=zs, rng1=rng1, rng5=rng5, rng20=rng20,
                      hits=sum(m > 0.02 for m in mms), n=len(mms), surge=surge)

    mkt_iv = _mean(v['vix'] / 100.0 / SQRT252 for v in raw.values() if v['vix']) or 0.02
    mkt_rng5 = _median(v['rng5'] for v in raw.values()) or 0.025

    feats = {}
    for s, v in raw.items():
        iv = v['vix'] / 100.0 / SQRT252 if v['vix'] else mkt_iv
        rng1 = v['rng1'] or mkt_rng5
        rng20 = v['rng20'] or rng1
        feats[s] = {
            'log_iv': math.log(iv),
            'mkt_log_rng5': math.log(mkt_rng5),
            'zscore': v['zs'] if v['zs'] is not None else 0.0,
            'log_rng20': math.log(max(rng20, 1e-4)),
            'rng1_over_iv': rng1 / iv,
            'hit_rate_hist': (v['hits'] + 0.4 * 5) / (v['n'] + 5),
            'log_vol_surge': math.log(v['surge']) if v['surge'] else 0.0,
        }
    return feats


# ---- prediction -----------------------------------------------------------------------------
def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def probability(model, f):
    z = [(f[k] - m) / s for k, m, s in zip(model['features'], model['mean'], model['scale'])]
    logit = model['logit_intercept'] + sum(c * x for c, x in zip(model['logit_coef'], z))
    logit = max(-30.0, min(30.0, logit))
    p1 = 1.0 / (1.0 + math.exp(-logit))
    mu = model['logmove_intercept'] + sum(c * x for c, x in zip(model['logmove_coef'], z))
    p2 = norm_cdf((mu - math.log(2.0)) / model['logmove_sd'])
    return 0.5 * (p1 + p2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)   # not needed by this model
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--model', default=None, help='optional JSON file overriding MODEL')
    ap.add_argument('--with-prob', action='store_true', help='also write the probability column')
    a = ap.parse_args()

    model = MODEL
    if a.model:
        with open(a.model) as f:
            model = json.load(f)
    info = load_info_dir(a.historical_info, upto=a.date)
    names = sorted(info[a.date])
    feats = build_features(info, a.date, names)

    rows = []
    for n in names:
        p = probability(model, feats[n])
        row = dict(name=n, prediction=p > model['threshold'])
        if a.with_prob:
            row['prob'] = round(p, 4)
        rows.append(row)

    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, a.date + '.predictions.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
