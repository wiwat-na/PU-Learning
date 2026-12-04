"""PaySim grid: same PU methods / scenarios as 08_main_grid.py (delay in hours: 0/24/48 = 0/1/2 days).
usage: python 11_paysim_grid.py [bal|nobal] [n_seeds] [tuned]"""
import sys, os, time, itertools, warnings, json
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from floptics import FLOPTICS
from delays import draw_delay

VAR = sys.argv[1] if len(sys.argv) > 1 else "bal"
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 5
TUNED = len(sys.argv) > 3 and sys.argv[3] == "tuned"
TP = json.load(open(os.environ.get("MULE_TP") or "./results/tuned_params_paysim.json")) if TUNED else {}
SUF = os.environ.get("MULE_OUT", "")
DENS = os.environ.get("MULE_DENSITY", "1") == "1"
BUDGETS = (0.001, 0.005, 0.01, 0.05)


def hp(method, c):
    return TP.get(method, {}).get(str(c)) if TUNED else None
D = "./data/paysim"
R = "./results"
sfx = "_nobal" if VAR == "nobal" else ""
tr = pd.read_parquet(f"{D}/feat_train{sfx}.parquet")
te = pd.read_parquet(f"{D}/feat_test{sfx}.parquet")
FEATS = [c for c in tr.columns if c not in ("acct", "y_window", "first_fraud_t")]
Xtr, Xte = tr[FEATS].values.astype(np.float32), te[FEATS].values.astype(np.float32)
ytr, yte = tr.y_window.values, te.y_window.values
T_END = 248
P = dict(objective="binary", learning_rate=0.1, num_leaves=63, min_child_samples=5, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
# MULE_DETERMINISTIC=1: bit-identical re-runs (LightGBM deterministic mode); default off = settings used for the paper
if os.environ.get("MULE_DETERMINISTIC") == "1":
    P.update(deterministic=True, force_col_wise=True)
K, NEG_SUB = 3, 100_000
fft = tr.first_fraud_t.values
ACT = (tr.in_cnt.fillna(0).values + tr.out_cnt.fillna(0).values).astype(float)   # for the feature-dependent delay
te_seen = te.acct.isin(tr.acct).values
FIXED = ~te.acct.isin(tr.acct[tr.y_window.values == 1]).values   # fixed candidate set: no fraud received in the training window


def fit_predict(X, y, Xp, seed, balanced=True, raw=False, hp=None):
    w = np.where(y == 1, (y == 0).sum() / max(1, y.sum()), 1.0) if balanced else None
    hp = dict(hp or {}); rounds = hp.pop("rounds", 200)
    return lgb.train({**P, **hp, "seed": seed}, lgb.Dataset(X, y, weight=w), rounds).predict(Xp, raw_score=raw)


def evaluate(score, excl_accts):
    keep = ~te.acct.isin(excl_accts).values
    y, s = yte[keep], score[keep]
    new = (~te_seen[keep]) | (y == 0)
    out = {}
    for name, yy, ss in (("all", y, s), ("new", y[new], s[new]), ("fixed", yte[FIXED], score[FIXED])):
        o = np.argsort(-ss); k1 = max(1, int(0.01 * len(yy))); kp = int(yy.sum())
        out[name] = dict(auprc=average_precision_score(yy, ss), auroc=roc_auc_score(yy, ss),
                         recall_at_1pct=yy[o[:k1]].sum() / kp, prec_at_k=yy[o[:kp]].mean(), n_pos=kp,
                         n_cand=len(yy), prevalence=kp / len(yy), n_excluded=len(yte) - len(yy))
        for b in BUDGETS:
            kb = max(1, int(round(b * len(yy)))); tp = int(yy[o[:kb]].sum())
            out[name].update({f"p_at_{b * 100:g}pct": tp / kb, f"r_at_{b * 100:g}pct": tp / max(1, kp), f"tp_at_{b * 100:g}pct": tp})
    return out


def rerank(score, mask, excl):
    keep = ~te.acct.isin(excl).values
    res, base = evaluate(np.where(mask, score - 10.0, score), excl), evaluate(score, excl)
    return res, dict(demoted_frac=float(mask[keep].mean()), demoted_mules=int(yte[keep][mask[keep]].sum()),
                     lost_tp_at_1pct=int(base["all"]["tp_at_1pct"] - res["all"]["tp_at_1pct"]))


def rankpct(x):
    return (np.argsort(np.argsort(x)) + 1) / len(x)


def bag(lab, NEG, rng, seed, h=None):
    sc = np.zeros(len(Xte))
    for k in range(K):
        nb = rng.choice(NEG, min(len(NEG), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        sc += fit_predict(Xtr[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))], Xte, seed * 10 + k, balanced=False, hp=h) / K
    return sc


def bbe(kU, kL, nU, nL, delta=0.1):
    keys = np.unique(np.concatenate([kU, kL]))[::-1]
    qU = np.searchsorted(np.sort(-kU), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-kL), -keys, side="right") / nL
    cU, cL = np.sqrt(np.log(4 / delta) / (2 * nU)), np.sqrt(np.log(4 / delta) / (2 * nL))
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12); ub[qL - cL <= 0] = np.inf
    ok = qL > 0
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))


# inverted FLOPTICS (label-free)
qt = QuantileTransformer(n_quantiles=200, random_state=0).fit(np.nan_to_num(Xtr, nan=-1))
pca = PCA(2, random_state=0).fit(qt.transform(np.nan_to_num(Xtr, nan=-1)))
Ztr = pca.transform(qt.transform(np.nan_to_num(Xtr, nan=-1)))
Zte = pca.transform(qt.transform(np.nan_to_num(Xte, nan=-1)))
# label-free MinPts rule: largest MinPts whose dense core still holds >= 20% of accounts
# (HI-Small's MinPts=5000 gives a 22% core)
for MP in (20000, 10000, 5000, 2000, 1000, 500, 200, 100, 50):
    fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(Ztr)
    if (fl.labels_ >= 0).mean() >= 0.2:
        break
core = fl.labels_ >= 0
lab_te = fl.predict(Zte)
filt = dict(min_pts=MP, n_clusters=int(fl.bin_label_.max() + 1), train_core_frac=float(core.mean()),
            train_posrate_core=float(ytr[core].mean()), train_posrate_noise=float(ytr[~core].mean()),
            train_posrate_all=float(ytr.mean()), train_pos_share_in_noise=float(ytr[~core].sum() / ytr.sum()),
            test_core_frac=float((lab_te >= 0).mean()), test_posrate_core=float(yte[lab_te >= 0].mean()),
            test_posrate_noise=float(yte[lab_te < 0].mean()), test_posrate_all=float(yte.mean()),
            test_pos_share_in_noise=float(yte[lab_te < 0].sum() / yte.sum()))
filt["min_pts"] = MP
OTHER = {}
if DENS:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from density_filters import fit_all
    Qtr, Qte = qt.transform(np.nan_to_num(Xtr, nan=-1)), qt.transform(np.nan_to_num(Xte, nan=-1))
    p10 = PCA(10, random_state=0).fit(Qtr)
    OTHER = fit_all(Ztr, Zte, p10.transform(Qtr), p10.transform(Qte), float(core.mean()))
    for nm, (trm, tem, sec) in OTHER.items():
        filt.update({f"{nm}_time_s": sec, f"{nm}_train_core_frac": float(trm.mean()),
                     f"{nm}_train_posrate_core": float(ytr[trm].mean()) if trm.any() else float("nan"),
                     f"{nm}_train_posrate_noise": float(ytr[~trm].mean()), f"{nm}_test_core_frac": float(tem.mean()),
                     f"{nm}_test_pos_share_in_core": float(yte[tem].sum() / yte.sum())})
if not TUNED or SUF:
    json.dump(filt, open(f"{R}/paysim_invfloptics_filter_{VAR}{SUF}.json", "w"), indent=1)
print("FLOPTICS filter:", {k: round(v, 5) if isinstance(v, float) else v for k, v in filt.items()}, flush=True)

rows, OUT = [], f"{R}/paysim_grid_{VAR}{'_tuned' if TUNED else ''}{SUF}.csv"


def log(model, info, res, extra=None):
    for split, r in res.items():
        rows.append(dict(model=model, eval=split, variant=VAR, **info, **(extra or {}), **r))
    print(f"{model:22s} d={info['delay_days']} c={info['c']} s={info['seed']} nL={info['n_labelled']} "
          f"AUPRC={res['all']['auprc']:.4f} new={res['new']['auprc']:.4f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


pos0, neg0 = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
for seed in range(NSEED):
    log("OracleBag", dict(delay_days=0, c=1.0, seed=seed, n_labelled=len(pos0)),
        evaluate(bag(pos0, neg0, np.random.default_rng(seed), seed, hp("BaggingPU", 1.0)), tr.acct.values[pos0]))
DELAYS = [int(x) for x in os.environ.get("MULE_DELAYS", "0,1,2").split(",")]
CS = [float(x) for x in os.environ.get("MULE_CS", "1.0,0.1,0.05,0.01").split(",")]
for delay, c, seed in itertools.product(DELAYS, CS, range(NSEED)):
    rng = np.random.default_rng(1000 * seed + int(100 * c) + 7 * delay)
    dl = draw_delay(rng, delay * 24, len(pos0), activity=ACT[pos0])
    disc = pos0[fft[pos0] + dl <= T_END]
    lab = disc[rng.random(len(disc)) < c] if c < 1 else disc
    if len(lab) < 5:
        lab = rng.choice(disc, 5, replace=False)
    s = np.zeros(len(ytr), int); s[lab] = 1
    U = np.flatnonzero(s == 0); nL, nU = len(lab), len(U)
    excl = tr.acct.values[lab]
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))
    for k in range(2):
        trn = np.flatnonzero(fold != k); L = trn[s[trn] == 1]; Uk = trn[s[trn] == 0]
        Uk = Uk if len(Uk) <= NEG_SUB else rng.choice(Uk, NEG_SUB, replace=False)
        i = np.concatenate([L, Uk]); tst = np.flatnonzero(fold == k)
        z[tst] = fit_predict(Xtr[i], s[i], Xtr[tst], seed * 10 + k, raw=True); wk = len(Uk) / max(1, len(L))
    p = 1 / (1 + np.exp(-z)); p_un = p / (p + (1 - p) * wk)
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=len(disc) / len(pos0),
                pi_true=float(ytr.mean()), pi_EN=float(min(1, nL / (p_un[lab].mean() * len(s)))),
                pi_BBE=float((nL + bbe(z[U], z[lab], nU, nL) * nU) / len(s)))
    Us = U if nU <= NEG_SUB else rng.choice(U, NEG_SUB, replace=False)
    i = np.concatenate([lab, Us])
    sc_nv = fit_predict(Xtr[i], s[i], Xte, seed, hp=hp("Naive", c))
    log("Naive", info, evaluate(sc_nv, excl))
    sc_bag = bag(lab, U, rng, seed, hp("BaggingPU", c))
    log("BaggingPU", info, evaluate(sc_bag, excl))
    core_te = lab_te >= 0
    log("BaggingPU+InvFL-filter", info, *rerank(sc_bag, core_te, excl))
    log("Naive+InvFL-filter", info, *rerank(sc_nv, core_te, excl))
    for lam in (0.1, 0.3):
        log(f"BaggingPU+InvFL-soft{lam}", info, evaluate(rankpct(sc_bag) - lam * core_te, excl))
    rr = np.random.default_rng(10_000 + seed * 100 + int(100 * c) + 7 * delay)
    rnd = np.zeros(len(core_te), bool); rnd[rr.choice(len(core_te), int(core_te.sum()), replace=False)] = True
    log("BaggingPU+Random-demotion", info, *rerank(sc_bag, rnd, excl))
    for nm, (_, tem, _) in OTHER.items():
        log(f"BaggingPU+{nm}-filter", info, *rerank(sc_bag, tem, excl))
    spies = rng.choice(lab, max(1, int(0.15 * nL)), replace=False); Lr = np.setdiff1d(lab, spies)
    i = np.concatenate([Lr, spies, Us]); yy = np.r_[np.ones(len(Lr)), np.zeros(len(spies) + len(Us))]
    m_sc = fit_predict(Xtr[i], yy, Xtr[np.concatenate([spies, U])], seed, hp=hp("Spy2step", c))
    thr = np.quantile(m_sc[:len(spies)], 0.05); pu = m_sc[len(spies):]
    RN = U[pu < thr]
    if len(RN) < 1000:
        RN = U[pu < np.quantile(pu, 0.5)]
    log("Spy2step", info, evaluate(bag(lab, RN, rng, seed, hp("Spy2step", c)), excl))
    RNf = U[~core[U]]
    log("InvFL-hard", info, evaluate(bag(lab, RNf, rng, seed, hp("InvFL-hard", c)), excl), dict(neg_posrate=float(ytr[RNf].mean())))
    RNr = rng.choice(U, len(RNf), replace=False)
    log("Random-RN", info, evaluate(bag(lab, RNr, rng, seed, hp("Random-RN", c)), excl))
print("done")
