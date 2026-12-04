"""Step 8: main experiment grid for the paper (HI-Small), 2-hop SIGN graph features + LightGBM.

Candidates: accounts with >=1 counterparty in the train window (accounts with only self-transfers,
21% of accounts, contain no mule and are dropped from every method's negatives).

Methods (all P vs negatives, LightGBM; bagged ones average K=3 bags of P + max(20|P|, 20k) negatives):
  OracleBag   : true labels, no delay (upper bound; once per seed)
  Naive       : P vs all unlabelled candidates (class-balanced)
  BaggingPU   : Mordelet & Vert 2014
  Spy2step    : Liu et al. 2002 (balanced, fallback to lowest-50% if the spy threshold is empty)
  "Inverted" FLOPTICS: FLOPTICS (weighted, bin_size=100, MinPts=5000, eps'=1) on a LABEL-FREE 2-D PCA
  embedding of the SIGN features. Dense clusters = typical (normal) behaviour, noise = atypical.
  (A first try that used the dense core as reliable negatives scored AUPRC 0.03: the core is too easy.)
  InvFL-hard  : negatives = unlabelled candidates in FLOPTICS noise only (drop the easy dense core),
                i.e. density-based hard-negative selection. Bagged like BaggingPU.
  Random-RN   : control for InvFL-hard: random unlabelled subset of the SAME size
  BaggingPU+InvFL-filter : BaggingPU scores, test accounts in dense clusters demoted below all others
                (alert triage: analysts see atypical accounts first)
Priors reported per scenario (honest-negative reporting): Elkan-Noto and BBE on a 2-fold OOF naive score.
FLOPTICS filter evidence: positive rate in dense clusters vs noise, on train and on the test window
(test points assigned with FLOPTICS.predict on the train grid).

usage: python 08_main_grid.py [full|nofmt] [n_seeds] [tuned]
  nofmt = ablation that removes the 14 payment-format share features from every SIGN block.
"""
import os
import sys, time, itertools, warnings, json
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from floptics import FLOPTICS
import scipy.sparse as sps
from sklearn.decomposition import PCA

VAR = sys.argv[1] if len(sys.argv) > 1 else "full"
NSEED = int(sys.argv[2]) if len(sys.argv) > 2 else 5
TUNED = len(sys.argv) > 3 and sys.argv[3] == "tuned"     # use per-method params chosen on the val window (14_tune.py)
TP = json.load(open(os.environ.get("MULE_TP") or f"{R}/tuned_params_{TAG or 'hi'}.json")) if TUNED else {}
if TUNED and "_windows" in TP:   # protocol check: hyper-parameters must be selected before the test window starts
    assert TP["_windows"]["tune_val_end_days"] * 1440 <= T_TRAIN_END, "tuning validation window overlaps the test window"
SUF = os.environ.get("MULE_OUT", "")
DENS = os.environ.get("MULE_DENSITY", "1") == "1"        # also fit the alternative density filters (E5)


def hp(method, c):
    return TP.get(method, {}).get(str(c)) if TUNED else None
DELAYS = [int(x) for x in os.environ.get("MULE_DELAYS", "0,1,2").split(",")]          # optional subset of the grid
CS = [float(x) for x in os.environ.get("MULE_CS", "1.0,0.1,0.05,0.01").split(",")]
SCEN = list(itertools.product(DELAYS, CS, range(NSEED)))
K = 3
NEG_SUB = 100_000

Str = np.load(f"{D}/sign_train.npy")
Ste = np.load(f"{D}/sign_test.npy")
nf = len(FEATS)
if VAR == "nofmt":
    keep = [i for i, f in enumerate(FEATS) if "_fmt_" not in f]
    cols = np.concatenate([np.array(keep) + b * nf for b in range(Str.shape[1] // nf)])
    Str, Ste = Str[:, cols], Ste[:, cols]
print("features", Str.shape[1], flush=True)

A = sps.load_npz(f"{D}/adj_train.npz")
cand = np.asarray(A.sum(1)).ravel() > 0
C = np.flatnonzero(cand)
true_pi = ytr.mean()

# ---- inverted FLOPTICS (label-free, computed once)
t0 = time.time()
pca = PCA(2, random_state=0).fit(Str[C[::10]])
Zc = pca.transform(Str[C])
for MP in ((20000, 10000, 5000, 2000, 1000, 500) if (TAG or SUF) else (5000,)):   # label-free rule: largest MinPts with core >= 20%
    fl = FLOPTICS(bin_size=100, min_pts=MP, eps=1.0, weighted=True).fit(Zc)
    if (fl.labels_ >= 0).mean() >= 0.2:
        break
print("FLOPTICS MinPts", MP, flush=True)
core_c = fl.labels_ >= 0
core = np.zeros(len(ytr), bool); core[C] = core_c
Ate = sps.load_npz(f"{D}/adj_test.npz")
cand_te = np.asarray(Ate.sum(1)).ravel() > 0
Zte = pca.transform(Ste)
lab_te = fl.predict(Zte)
yte = te.y_window.values
filt = dict(fl_time_s=time.time() - t0, n_clusters=int(fl.bin_label_.max() + 1), eps=fl.eps_,
            train_core_frac=float(core_c.mean()), train_posrate_core=float(ytr[C][core_c].mean()),
            train_posrate_noise=float(ytr[C][~core_c].mean()), train_posrate_all=float(ytr[C].mean()),
            train_pos_share_in_noise=float(ytr[C][~core_c].sum() / ytr[C].sum()),
            test_core_frac=float((lab_te[cand_te] >= 0).mean()),
            test_posrate_core=float(yte[cand_te][lab_te[cand_te] >= 0].mean()),
            test_posrate_noise=float(yte[cand_te][lab_te[cand_te] < 0].mean()),
            test_posrate_all=float(yte[cand_te].mean()),
            test_pos_share_in_noise=float(yte[cand_te][lab_te[cand_te] < 0].sum() / yte[cand_te].sum()))
filt["min_pts"] = MP
# ---- alternative label-free density filters with the same training coverage (E5)
OTHER = {}
if DENS:
    from density_filters import fit_all
    pca10 = PCA(10, random_state=0).fit(Str[C[::10]])
    OTHER = fit_all(Zc, Zte, pca10.transform(Str[C]), pca10.transform(Ste), float(core_c.mean()))
    for nm, (trm, tem, sec) in OTHER.items():
        filt[f"{nm}_time_s"] = sec
        filt[f"{nm}_train_core_frac"] = float(trm.mean())
        filt[f"{nm}_train_posrate_core"] = float(ytr[C][trm].mean()) if trm.any() else float("nan")
        filt[f"{nm}_train_posrate_noise"] = float(ytr[C][~trm].mean())
        filt[f"{nm}_test_core_frac"] = float(tem[cand_te].mean())
        filt[f"{nm}_test_pos_share_in_core"] = float(yte[cand_te][tem[cand_te]].sum() / yte[cand_te].sum())
if not TUNED or SUF:
    json.dump(filt, open(f"{R}/invfloptics_filter_{VAR}{SUF}.json", "w"), indent=1)
np.save(f"{R}/invfloptics_reachability_{VAR}.npy", np.c_[fl.reachability_[fl.ordering_], fl.bin_label_[fl.ordering_]])
print("FLOPTICS filter:", {k: round(v, 5) if isinstance(v, float) else v for k, v in filt.items()}, flush=True)


def bag(lab, NEG, rng, seed, h=None):
    sc = np.zeros(len(Ste))
    for k in range(K):
        nb = rng.choice(NEG, min(len(NEG), max(20 * len(lab), 20_000)), replace=False)
        ib = np.concatenate([lab, nb])
        sc += fit_predict(Str[ib], np.r_[np.ones(len(lab)), np.zeros(len(nb))], Ste, seed * 10 + k, balanced=False, hp=h) / K
    return sc


def bbe(kU, kL, nU, nL, delta=0.1):
    keys = np.unique(np.concatenate([kU, kL]))[::-1]
    qU = np.searchsorted(np.sort(-kU), -keys, side="right") / nU
    qL = np.searchsorted(np.sort(-kL), -keys, side="right") / nL
    cU, cL = np.sqrt(np.log(4 / delta) / (2 * nU)), np.sqrt(np.log(4 / delta) / (2 * nL))
    ub = (qU + cU) / np.maximum(qL - cL, 1e-12)
    ub[qL - cL <= 0] = np.inf
    ok = qL > 0
    j = int(np.argmin(ub)) if np.isfinite(ub).any() else int(np.flatnonzero(ok)[np.argmin(qU[ok] / qL[ok])])
    return min(1.0, qU[j] / max(qL[j], 1e-12))


rows = []
OUT = f"{R}/main_grid_{VAR}{'_tuned' if TUNED else ''}{SUF}.csv"


def rerank(score, mask, excl):
    """Hard demotion of the accounts in mask below all others; also report how many test mules are demoted and
    how many true positives in the top 1% are lost relative to the unfiltered ranking."""
    keep = ~np.isin(te.acct_idx.values, excl)
    res = evaluate(np.where(mask, score - 10.0, score), excl)
    base = evaluate(score, excl)
    extra = dict(demoted_frac=float(mask[keep].mean()), demoted_mules=int(yte[keep][mask[keep]].sum()),
                 lost_tp_at_1pct=int(base["all"]["tp_at_1pct"] - res["all"]["tp_at_1pct"]))
    return res, extra


def rankpct(x):
    return (np.argsort(np.argsort(x)) + 1) / len(x)


def rerankers(info, sc_bag, sc_nv, excl, seed):
    """E4/E5 re-rankers. They use their own RNG so the PU methods' random draws are unchanged."""
    core_te = lab_te >= 0
    log("Naive+InvFL-filter", info, *rerank(sc_nv, core_te, excl))
    for lam in (0.1, 0.3):            # soft demotion on the rank scale; penalties fixed in advance, never tuned on test labels
        log(f"BaggingPU+InvFL-soft{lam}", info, evaluate(rankpct(sc_bag) - lam * core_te, excl))
    rr = np.random.default_rng(10_000 + seed * 100 + int(100 * info["c"]) + 7 * info["delay_days"])
    rnd = np.zeros(len(core_te), bool); rnd[rr.choice(len(core_te), int(core_te.sum()), replace=False)] = True
    log("BaggingPU+Random-demotion", info, *rerank(sc_bag, rnd, excl))
    for nm, (_, tem, _) in OTHER.items():
        log(f"BaggingPU+{nm}-filter", info, *rerank(sc_bag, tem, excl))


def log(model, info, res, extra=None):
    for split, r in res.items():
        rows.append(dict(model=model, eval=split, variant=VAR, **info, **(extra or {}), **r))
    print(f"{model:22s} d={info['delay_days']} c={info['c']} s={info['seed']} nL={info['n_labelled']} "
          f"AUPRC={res['all']['auprc']:.4f} new={res['new']['auprc']:.4f} R@1%={res['all']['recall_at_1pct']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)


pos0, neg0 = C[ytr[C] == 1], C[ytr[C] == 0]
excl0 = tr.acct_idx.values[pos0]
DONE, ORACLE_DONE = set(), set()
if "resume" in sys.argv and os.path.exists(OUT):       # continue an interrupted run: keep finished scenarios
    old = pd.read_csv(OUT)
    k = ["delay_days", "c", "seed"]
    fin = old[old.model == "Random-RN"][k].drop_duplicates()   # Random-RN is logged last in a scenario
    DONE = set(map(tuple, fin.values))
    ORACLE_DONE = set(old[old.model == "OracleBag"].seed)
    keep = old.model.eq("OracleBag") | old.set_index(k).index.isin(list(DONE))
    rows = old[keep].to_dict("records")
    print("resume:", len(DONE), "scenarios done", flush=True)
for seed in range(NSEED):
    if seed in ORACLE_DONE:
        continue
    rng = np.random.default_rng(seed)
    log("OracleBag", dict(delay_days=0, c=1.0, seed=seed, n_labelled=len(pos0)), evaluate(bag(pos0, neg0, rng, seed, hp("BaggingPU", 1.0)), excl0))

for delay, c, seed in SCEN:
    if (delay, c, seed) in DONE:
        continue
    t1 = time.time()
    s, lab, rng, disc = scenario(delay, c, seed)
    U = C[s[C] == 0]
    nL, nU = len(lab), len(U)
    excl = tr.acct_idx.values[lab]
    # priors from a 2-fold OOF naive score
    fold = rng.integers(0, 2, len(s)); z = np.zeros(len(s))
    for k in range(2):
        trn = C[fold[C] != k]; L = trn[s[trn] == 1]; Uk = sample(trn[s[trn] == 0], rng, NEG_SUB)
        i = np.concatenate([L, Uk]); tst = C[fold[C] == k]
        z[tst] = fit_predict(Str[i], s[i], Str[tst], seed * 10 + k, raw=True)
        wk = len(Uk) / max(1, len(L))
    p = 1 / (1 + np.exp(-z)); p_un = p / (p + (1 - p) * wk)
    N = len(C)
    info = dict(delay_days=delay, c=c, seed=seed, n_labelled=nL, discovered_frac=disc, pi_true=float(ytr[C].mean()),
                pi_EN=float(min(1.0, nL / (p_un[lab].mean() * N))),
                pi_BBE=float((nL + bbe(z[U], z[lab], nU, nL) * nU) / N))
    # Naive
    Us = sample(U, rng, NEG_SUB)
    i = np.concatenate([lab, Us])
    sc_nv = fit_predict(Str[i], s[i], Ste, seed, hp=hp("Naive", c))
    log("Naive", info, evaluate(sc_nv, excl))
    sc_bag = bag(lab, U, rng, seed, hp("BaggingPU", c))
    log("BaggingPU", info, evaluate(sc_bag, excl))
    log("BaggingPU+InvFL-filter", info, *rerank(sc_bag, lab_te >= 0, excl))
    rerankers(info, sc_bag, sc_nv, excl, seed)
    # Spy
    spies = rng.choice(lab, max(1, int(0.15 * nL)), replace=False)
    Lr = np.setdiff1d(lab, spies)
    i = np.concatenate([Lr, spies, Us]); yy = np.r_[np.ones(len(Lr)), np.zeros(len(spies) + len(Us))]
    m_sc = fit_predict(Str[i], yy, Str[np.concatenate([spies, U])], seed, hp=hp("Spy2step", c))
    thr = np.quantile(m_sc[:len(spies)], 0.05); pu = m_sc[len(spies):]
    RN = U[pu < thr]
    if len(RN) < 1000:
        RN = U[pu < np.quantile(pu, 0.5)]
    log("Spy2step", info, evaluate(bag(lab, RN, rng, seed, hp("Spy2step", c)), excl), dict(neg_posrate=float(ytr[RN].mean())))
    # inverted FLOPTICS
    RNf = U[~core[U]]
    log("InvFL-hard", info, evaluate(bag(lab, RNf, rng, seed, hp("InvFL-hard", c)), excl), dict(neg_posrate=float(ytr[RNf].mean())))
    RNr = rng.choice(U, len(RNf), replace=False)
    log("Random-RN", info, evaluate(bag(lab, RNr, rng, seed, hp("Random-RN", c)), excl), dict(neg_posrate=float(ytr[RNr].mean())))
    print(f"   scenario time {time.time() - t1:.0f}s  pi_EN={info['pi_EN']:.4f} pi_BBE={info['pi_BBE']:.4f} true={info['pi_true']:.4f}", flush=True)
print("done", time.time() - t0)
