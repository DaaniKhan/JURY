"""
robustness_tanimoto.py — Phase-8 supplementary script (2 of 3).

Defends the locked methodological choice (config.py 282-288): ECFP passes through the
kNN probe under the UNIFORM cosine metric applied to every source, NOT under its native
Tanimoto similarity. The check (config.ECFP_KNN_TANIMOTO_CHECK) answers one question:

    Does swapping ECFP's kNN similarity from cosine to Tanimoto change the kNN
    SOURCE RANKING?

If it does not, the "cosine for all sources" instrument is shown not to distort ECFP.

WHAT IS COMPARED
  Two per-dataset 11-source kNN average-rank vectors that differ in EXACTLY one column:
    cosine ranking : all 11 sources scored by cosine-kNN
                     predictions/knn/{ds}/{src}__full__seedNA.npz
    tanimoto ranking: 10 neural sources unchanged (cosine); ECFP REPLACED by Tanimoto-kNN
                     predictions_tanimoto/knn_tanimoto/{ds}/ECFP__full__seedNA.npz
  kNN is deterministic, takes all train points (no sweep, no seed, no eligibility), so the
  Tanimoto ECFP cell exists for every dataset the cosine ECFP cell does — coverage matches.

HEADLINE STATISTICS (two complementary framings of the same swap)
  * tau-b( cosine avg-rank vector , tanimoto avg-rank vector ) + paired-bootstrap CI.
    Reported with tau_excludes_one (instability) AND tau_ci_includes_one (invariance
    supported). This is the document's requested number; the 10 fixed sources keep it high
    by construction, so it is reported ALONGSIDE the ECFP-specific number below.
  * ECFP avg rank under cosine vs Tanimoto, delta = tanimoto - cosine (rank 1 = best, so
    delta>0 means Tanimoto demoted ECFP) + paired-bootstrap CI; invariance <=> CI includes 0.
    This is the literal Methods claim "does not change ECFP's ranking."

REUSE (never re-implement)
  * Per-(dataset,source) metric POINTS via metrics.run UNCHANGED on each tree (locked
    metric implementations + alignment). Floors are computed but UNUSED — ranking needs
    only raw points + metric direction.
  * Within-dataset ranks via stats._rank_within_dataset (== aggregate._rank_slice); average
    ranks via stats._avg_ranks; tau via stats.kendall_tau_b (snaps perfect agreement to
    exactly 1.0); CIs via stats._percentile_ci; deterministic paired RNG via
    stats._slice_rng (hashed from BOOTSTRAP_SEED, order-/worker-invariant).

SCOPE = overall only. metric_basis = 'primary' (each dataset at its task's primary metric,
pooled across tasks, F6.1) is the HEADLINE; every specific metric present is also emitted as
robustness-of-the-robustness (is_headline=False). No per-ADMET-category breakdown (a single
-source invariance check per category is underpowered). No normalization, no Friedman/Nemenyi,
no plotting.

OUTPUTS (under stats/)
  robustness_tanimoto.parquet              one row per metric_basis (scope=overall):
                                           tau + CI + both flags; ECFP cosine/tanimoto avg
                                           rank + delta + CI + delta_includes_zero; N counts.
  robustness_tanimoto_per_dataset.parquet  audit: per (metric_basis, dataset, source)
                                           cosine_point/cosine_rank + tani_point/tani_rank;
                                           re-aggregates to every headline number exactly.
  robustness_tanimoto_qa.json              N + dropped datasets per basis, source count vs 11,
                                           unexpected-source flag, consistency-guard result,
                                           determinism, plain-language verdict.
  stats/_tanimoto_metrics/{cosine,tanimoto}/   isolated metrics.run artifacts per tree.

Run:
    python robustness_tanimoto.py --cosine_dir predictions/knn --tanimoto_dir predictions_tanimoto
    python robustness_tanimoto.py --self_test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config
import metrics
import stats

EXPECTED_SOURCE_KEYS = set(config.MODEL_KEYS) | {config.ECFP_KEY}
ECFP = config.ECFP_KEY

FORBIDDEN_COLS = {"friedman_chi2", "cd_value", "nemenyi", "norm_score", "normalized_gap"}


# ──────────────────────────────────────────────────────────────────────────────
# POINTS  (frozen metrics.run on each tree -> embedding-row point lookups)
# ──────────────────────────────────────────────────────────────────────────────

def _points(predictions_dir, data_dir, metrics_out, B, workers, allow_incomplete):
    """Run frozen metrics.run on one tree; return its embedding rows (is_floor=False).
    Only the `point` column + (dataset, source, metric, task_type) keys are consumed."""
    metrics_out = Path(metrics_out)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)   # metrics.run doesn't mkdir its own
    df = metrics.run(Path(predictions_dir), data_dir, metrics_out, workers, B,
                     allow_incomplete)
    return df[~df["is_floor"]].copy()


def _point_map(emb: pd.DataFrame) -> dict:
    """(dataset, source, metric) -> point. Asserts a single point per key (no dup cells)."""
    m = {}
    for d, s, met, pt in zip(emb["dataset"], emb["source"], emb["metric"], emb["point"]):
        key = (d, s, met)
        if key in m:
            raise RuntimeError(f"duplicate metric point for {key}")
        m[key] = float(pt)
    return m


def _dataset_task(emb: pd.DataFrame) -> dict:
    t = {}
    for d, task in zip(emb["dataset"], emb["task_type"]):
        if d in t and t[d] != task:
            raise RuntimeError(f"task_type drift for dataset {d}")
        t[d] = task
    return t


# ──────────────────────────────────────────────────────────────────────────────
# PER-BASIS ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────

def _metric_for(basis: str, task: str):
    """Metric used to score a dataset under this basis: the dataset's primary metric for
    basis='primary', else the named metric (only if its task matches)."""
    if basis == "primary":
        return config.PRIMARY_METRIC[task]
    # specific metric: defined only on its own task (auroc/auprc->clf, mae/...->reg)
    if basis in (config.PRIMARY_METRIC[task], config.SECONDARY_METRIC[task]) or \
       basis in config.TERTIARY_METRICS[task]:
        return basis
    return None


def analyse_basis(basis, sources, cos_map, tan_map, ds_task, B):
    """Build cosine & tanimoto rank matrices over the common-N datasets for one basis and
    return (headline_row, per_dataset_rows, dropped_datasets). Tanimoto differs from cosine
    ONLY in ECFP's column; both are re-ranked within each dataset from points."""
    ecfp_j = sources.index(ECFP)
    cos_rows_pt, tan_rows_pt, kept, dropped = [], [], [], []

    # candidate datasets = those whose task supports this basis' metric
    cand = sorted({d for d in ds_task if _metric_for(basis, ds_task[d]) is not None})
    for d in cand:
        met = _metric_for(basis, ds_task[d])
        cos_pts = np.array([cos_map.get((d, s, met), np.nan) for s in sources], float)
        ecfp_tani = tan_map.get((d, ECFP, met), np.nan)
        tan_pts = cos_pts.copy()
        tan_pts[ecfp_j] = ecfp_tani
        # common-N: every cosine source finite AND the swapped ECFP-tanimoto point finite
        if np.isfinite(cos_pts).all() and np.isfinite(ecfp_tani):
            kept.append(d); cos_rows_pt.append(cos_pts); tan_rows_pt.append(tan_pts)
        else:
            dropped.append(d)

    N = len(kept)
    if N == 0:
        return None, [], dropped

    hib = {d: bool(stats.higher_is_better(_metric_for(basis, ds_task[d]))) for d in kept}
    cos_rank = np.vstack([stats._rank_within_dataset(cos_rows_pt[i], hib[kept[i]]) for i in range(N)])
    tan_rank = np.vstack([stats._rank_within_dataset(tan_rows_pt[i], hib[kept[i]]) for i in range(N)])

    R_cos = stats._avg_ranks(cos_rank)
    R_tan = stats._avg_ranks(tan_rank)
    tau_pt = stats.kendall_tau_b(R_cos, R_tan)
    ecfp_delta_pt = float(R_tan[ecfp_j] - R_cos[ecfp_j])
    n_changed = int(np.sum(cos_rank[:, ecfp_j] != tan_rank[:, ecfp_j]))

    # ── paired dataset bootstrap (one resample feeds tau AND ECFP delta) ──
    rng = stats._slice_rng("tanimoto", "ALL", basis, "paired")
    boot_tau = np.empty(B); boot_delta = np.empty(B)
    idx = rng.integers(0, N, size=(B, N))
    for b in range(B):
        rows = idx[b]
        rc = cos_rank[rows].mean(axis=0)
        rt = tan_rank[rows].mean(axis=0)
        boot_tau[b] = stats.kendall_tau_b(rc, rt)
        boot_delta[b] = rt[ecfp_j] - rc[ecfp_j]
    tau_lo, tau_hi, tau_nv = stats._percentile_ci(boot_tau)
    d_lo, d_hi, d_nv = stats._percentile_ci(boot_delta)

    row = dict(
        scope="overall", metric_basis=basis,
        is_headline=bool(basis == "primary"),
        n_datasets=int(N), n_sources=len(sources),
        tau=float(tau_pt), tau_ci_lo=tau_lo, tau_ci_hi=tau_hi,
        tau_excludes_one=bool(np.isfinite(tau_hi) and tau_hi < 1.0),
        tau_ci_includes_one=bool(np.isfinite(tau_lo) and np.isfinite(tau_hi)
                                 and tau_lo <= 1.0 <= tau_hi),
        ecfp_avg_rank_cosine=float(R_cos[ecfp_j]),
        ecfp_avg_rank_tanimoto=float(R_tan[ecfp_j]),
        ecfp_delta_rank=ecfp_delta_pt,
        ecfp_delta_ci_lo=d_lo, ecfp_delta_ci_hi=d_hi,
        delta_includes_zero=bool(np.isfinite(d_lo) and np.isfinite(d_hi)
                                 and d_lo <= 0.0 <= d_hi),
        n_datasets_ecfp_rank_changed=n_changed,
        boot_n_valid_tau=tau_nv, boot_n_valid_delta=d_nv,
    )

    per_ds = []
    for i, d in enumerate(kept):
        met = _metric_for(basis, ds_task[d])
        for j, s in enumerate(sources):
            per_ds.append(dict(
                scope="overall", metric_basis=basis, dataset=d, source=s, metric=met,
                cosine_point=float(cos_rows_pt[i][j]), cosine_rank=float(cos_rank[i, j]),
                tani_point=float(tan_rows_pt[i][j]), tani_rank=float(tan_rank[i, j]),
                is_ecfp=bool(s == ECFP)))
    return row, per_ds, dropped


# ──────────────────────────────────────────────────────────────────────────────
# CONSISTENCY GUARD  (my cosine kNN per-dataset ranks reproduce the frozen substrate)
# ──────────────────────────────────────────────────────────────────────────────

def consistency_guard(substrate_path, per_ds_primary, ds_task):
    """Optional: assert my cosine within-dataset kNN ranks at each dataset's PRIMARY metric
    match aggregated_per_dataset.parquet's frozen `rank` (probe=knn, sweep_token=full). Each
    dataset's ranks are self-contained across sources, so comparing on the analysed subset is
    valid. Skipped+flagged if the substrate is absent."""
    p = Path(substrate_path)
    if not p.exists():
        return dict(checked=False, reason=f"substrate not found: {p}")
    sub = pd.read_parquet(p)
    sub = sub[(sub["probe"] == "knn") & (sub["sweep_token"] == "full")]
    smap = {(d, s, m): r for d, s, m, r in
            zip(sub["dataset"], sub["source"], sub["metric"], sub["rank"])}
    max_diff, n = 0.0, 0
    for r in per_ds_primary:
        d, s, met = r["dataset"], r["source"], r["metric"]
        key = (d, s, met)
        if key not in smap:
            continue
        a, b = float(r["cosine_rank"]), float(smap[key])
        if np.isfinite(a) and np.isfinite(b):
            max_diff = max(max_diff, abs(a - b)); n += 1
    return dict(checked=True, max_abs_diff=float(max_diff), n_compared=int(n))


# ──────────────────────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────────────────────

def run(cosine_dir, tanimoto_dir, data_dir, out_dir, metrics_root, B, points_B,
        workers, allow_incomplete, substrate_path):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    mroot = Path(metrics_root); mroot.mkdir(parents=True, exist_ok=True)

    cos_emb = _points(cosine_dir, data_dir, mroot / "cosine" / "metrics_long.parquet",
                      points_B, workers, allow_incomplete)
    tan_emb = _points(tanimoto_dir, data_dir, mroot / "tanimoto" / "metrics_long.parquet",
                      points_B, workers, allow_incomplete)

    # cosine tree must be the cosine kNN probe; tanimoto tree the knn_tanimoto variant.
    cos_probes = set(cos_emb["probe"].unique())
    if cos_probes != {"knn"}:
        raise SystemExit(f"--cosine_dir must contain ONLY cosine knn cells; found {sorted(cos_probes)}. "
                         "Point it at predictions/knn (not the whole predictions tree).")
    tan_probes = set(tan_emb["probe"].unique())
    if tan_probes != {"knn_tanimoto"}:
        raise SystemExit(f"--tanimoto_dir must contain ONLY knn_tanimoto cells; found {sorted(tan_probes)}.")
    unexpected_tan_src = sorted(set(tan_emb["source"].unique()) - {ECFP})
    if unexpected_tan_src:
        raise SystemExit(f"tanimoto tree carries non-ECFP sources {unexpected_tan_src} "
                         "(Tanimoto kNN is ECFP-only).")

    sources = sorted(set(cos_emb["source"].unique()))
    if ECFP not in sources:
        raise SystemExit("cosine kNN tree has no ECFP source — nothing to compare.")
    cos_map = _point_map(cos_emb)
    tan_map = _point_map(tan_emb)
    ds_task = _dataset_task(cos_emb)

    # bases: primary (headline) + every specific metric present in the cosine tree
    specific = sorted(set(cos_emb["metric"].unique()))
    bases = ["primary"] + specific

    head_rows, per_ds_rows, dropped_by_basis = [], [], {}
    for basis in bases:
        row, pds, dropped = analyse_basis(basis, sources, cos_map, tan_map, ds_task, B)
        if row is not None:
            head_rows.append(row); per_ds_rows += pds
        dropped_by_basis[basis] = dropped

    head = pd.DataFrame(head_rows)
    per_ds = pd.DataFrame(per_ds_rows)

    leaked = (set(head.columns) | set(per_ds.columns)) & FORBIDDEN_COLS
    if leaked:
        raise RuntimeError(f"forbidden columns leaked: {sorted(leaked)}")

    if not head.empty:
        head = head.sort_values(["scope", "metric_basis"], kind="stable").reset_index(drop=True)
    if not per_ds.empty:
        per_ds = per_ds.sort_values(["metric_basis", "dataset", "source"],
                                    kind="stable").reset_index(drop=True)

    primary_pds = [r for r in per_ds_rows if r["metric_basis"] == "primary"]
    guard = consistency_guard(substrate_path, primary_pds, ds_task)

    head.to_parquet(out_dir / "robustness_tanimoto.parquet", index=False)
    per_ds.to_parquet(out_dir / "robustness_tanimoto_per_dataset.parquet", index=False)

    hp = head[head["metric_basis"] == "primary"]
    verdict = None
    if not hp.empty:
        r = hp.iloc[0]
        verdict = ("ECFP ranking invariant to cosine->Tanimoto"
                   if (r["delta_includes_zero"] and r["tau_ci_includes_one"])
                   else "ECFP ranking sensitive to cosine->Tanimoto (see delta CI)")
    qa = dict(
        scope="overall_only", headline_basis="primary",
        bootstrap_B=int(B), points_bootstrap_B=int(points_B),
        sources=sources, n_sources=len(sources),
        expected_source_keys=sorted(EXPECTED_SOURCE_KEYS),
        sources_complete=bool(set(sources) == EXPECTED_SOURCE_KEYS),
        bases=bases,
        n_datasets_per_basis={b: int((per_ds["metric_basis"] == b).sum() // len(sources))
                              if not per_ds.empty else 0 for b in bases},
        dropped_datasets_per_basis={b: dropped_by_basis[b] for b in bases},
        consistency_guard=guard,
        headline=None if hp.empty else dict(
            tau=float(hp.iloc[0]["tau"]),
            tau_ci=[float(hp.iloc[0]["tau_ci_lo"]), float(hp.iloc[0]["tau_ci_hi"])],
            tau_ci_includes_one=bool(hp.iloc[0]["tau_ci_includes_one"]),
            ecfp_delta_rank=float(hp.iloc[0]["ecfp_delta_rank"]),
            ecfp_delta_ci=[float(hp.iloc[0]["ecfp_delta_ci_lo"]), float(hp.iloc[0]["ecfp_delta_ci_hi"])],
            delta_includes_zero=bool(hp.iloc[0]["delta_includes_zero"]),
            n_datasets=int(hp.iloc[0]["n_datasets"]),
            n_datasets_ecfp_rank_changed=int(hp.iloc[0]["n_datasets_ecfp_rank_changed"]),
            verdict=verdict),
        determinism="hashed paired bootstrap; stable sorts; output independent of run/order.",
    )
    with open(out_dir / "robustness_tanimoto_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)

    print(f"[tanimoto] sources={len(sources)}/{len(EXPECTED_SOURCE_KEYS)} bases={len(bases)} "
          f"B={B}")
    if not hp.empty:
        r = hp.iloc[0]
        print(f"[tanimoto] HEADLINE primary N={int(r['n_datasets'])}: "
              f"tau-b={r['tau']:.4f} CI[{r['tau_ci_lo']:.4f},{r['tau_ci_hi']:.4f}] "
              f"includes_one={r['tau_ci_includes_one']}")
        print(f"[tanimoto]   ECFP rank cosine={r['ecfp_avg_rank_cosine']:.3f} "
              f"tanimoto={r['ecfp_avg_rank_tanimoto']:.3f} "
              f"Δ={r['ecfp_delta_rank']:+.3f} CI[{r['ecfp_delta_ci_lo']:+.3f},{r['ecfp_delta_ci_hi']:+.3f}] "
              f"includes_zero={r['delta_includes_zero']} (changed {int(r['n_datasets_ecfp_rank_changed'])}/{int(r['n_datasets'])})")
        print(f"[tanimoto]   verdict: {verdict}")
    if guard["checked"]:
        print(f"[tanimoto] consistency guard: max|Δrank|={guard['max_abs_diff']:.2e} (n={guard['n_compared']})")
    else:
        print(f"[tanimoto] consistency guard skipped ({guard['reason']})")
    print(f"[tanimoto] wrote stats/robustness_tanimoto* (+ _tanimoto_metrics/)")
    return head, per_ds, qa


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST  (synthetic cosine + tanimoto trees via the REAL writer; no real data)
# ──────────────────────────────────────────────────────────────────────────────

def _write_knn_cell(tree, probe, dataset, source_key, task, scores, labels):
    import probe_engine as pe
    idx = np.arange(len(labels), dtype=np.int64)
    meta = dict(probe=probe, dataset=dataset, source=source_key, task_type=task,
                sweep_token="full", seed_token="seedNA", sweep_value="full", seed="NA",
                n_total_test=int(len(labels)), n_dropped_test=0, n_valid_train=64,
                category=config.category_for(dataset))
    path = pe.prediction_path(tree, probe, dataset, source_key, "full", "seedNA")
    pe.save_predictions(path, scores, labels, idx, meta)


def _make_synth(root: Path, ecfp_tani_mode: str):
    """11 sources × (clf+reg) datasets cosine kNN, plus ECFP tanimoto cells.
    ecfp_tani_mode='identical' -> Tanimoto ECFP == cosine ECFP (perfect invariance);
    'degraded' -> Tanimoto ECFP near-chance (ECFP demoted)."""
    rng = np.random.default_rng(11)
    cos = root / "predictions" / "knn"
    tani = root / "predictions_tanimoto"
    data = root / "data"
    sources = sorted(EXPECTED_SOURCE_KEYS)            # 10 models + ECFP
    clf_ds = ["ames", "herg", "dili"]
    reg_ds = ["caco2_reg", "logp"]
    n = 60

    def lab(task):
        if task == "classification":
            y = (rng.random(n) < 0.5).astype(float); y[0], y[1] = 0.0, 1.0; return y
        return rng.normal(size=n)

    layout = [(d, "classification") for d in clf_ds] + [(d, "regression") for d in reg_ds]
    for d, task in layout:
        (data / d).mkdir(parents=True, exist_ok=True)
        y = lab(task)
        pd.DataFrame({config.LABEL_COL: y}).to_csv(data / d / "test.csv", index=False)
        # give each source a distinct skill so the 11-source ranking is non-degenerate
        for rank_i, s in enumerate(sources):
            skill = 0.15 + 0.06 * rank_i                # spread of separability
            if task == "classification":
                sc = np.clip(0.5 + skill * (y - 0.5) + 0.05 * rng.normal(size=n), 0, 1)
            else:
                sc = y + (1.2 - 0.08 * rank_i) * rng.normal(size=n)   # less noise = better MAE
            _write_knn_cell(cos, "knn", d, s, task, sc, y)
            if s == ECFP:
                cos_ecfp = sc
        # tanimoto ECFP cell
        if ecfp_tani_mode == "identical":
            tani_sc = cos_ecfp.copy()
        else:  # degraded: near-chance
            if task == "classification":
                tani_sc = np.clip(0.5 + 0.01 * (y - 0.5) + 0.25 * rng.normal(size=n), 0, 1)
            else:
                tani_sc = y + 6.0 * rng.normal(size=n)
        _write_knn_cell(tani, "knn_tanimoto", d, ECFP, task, tani_sc, y)
    return cos, tani, data, sources


def _write_fake_substrate(path, per_ds_primary):
    """Build a minimal aggregated_per_dataset.parquet carrying the cosine ranks we computed,
    so the consistency guard plumbing (column reads + diff) is exercised end-to-end."""
    rows = []
    for r in per_ds_primary:
        rows.append(dict(dataset=r["dataset"], source=r["source"], metric=r["metric"],
                         probe="knn", sweep_token="full", rank=r["cosine_rank"],
                         is_headline=True, task_type="NA"))
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(path, index=False)


def self_test():
    import tempfile
    fails = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)

        # ---- scenario 1: identical -> perfect invariance ----
        cos, tani, data, sources = _make_synth(root / "id", "identical")
        out = root / "id" / "stats"
        head, per_ds, qa = run(cos, tani, data, out, out / "_m",
                               B=200, points_B=16, workers=1, allow_incomplete=False,
                               substrate_path=root / "id" / "missing.parquet")
        h = head[head["metric_basis"] == "primary"].iloc[0]
        if h["tau"] != 1.0:
            fails.append(f"identical: tau != 1.0 ({h['tau']})")
        if not h["tau_ci_includes_one"]:
            fails.append("identical: tau CI excludes 1")
        if h["ecfp_delta_rank"] != 0.0:
            fails.append(f"identical: ECFP Δrank != 0 ({h['ecfp_delta_rank']})")
        if not h["delta_includes_zero"]:
            fails.append("identical: Δ CI excludes 0")
        if int(h["n_datasets_ecfp_rank_changed"]) != 0:
            fails.append(f"identical: n_changed != 0 ({h['n_datasets_ecfp_rank_changed']})")
        if int(h["n_sources"]) != 11:
            fails.append(f"identical: n_sources != 11 ({h['n_sources']})")

        # ---- scenario 2: degraded -> ECFP demoted, ranking moves ----
        cos2, tani2, data2, _ = _make_synth(root / "dg", "degraded")
        out2 = root / "dg" / "stats"
        head2, per_ds2, qa2 = run(cos2, tani2, data2, out2, out2 / "_m",
                                  B=200, points_B=16, workers=1, allow_incomplete=False,
                                  substrate_path=root / "dg" / "missing.parquet")
        h2 = head2[head2["metric_basis"] == "primary"].iloc[0]
        if not (h2["ecfp_delta_rank"] > 0):
            fails.append(f"degraded: ECFP Δrank not >0 ({h2['ecfp_delta_rank']})")
        if not (h2["tau"] < 1.0):
            fails.append(f"degraded: tau not <1 ({h2['tau']})")
        if int(h2["n_datasets_ecfp_rank_changed"]) <= 0:
            fails.append("degraded: n_changed not >0")

        # ---- membership re-aggregates to headline numbers (degraded primary) ----
        pp = per_ds2[per_ds2["metric_basis"] == "primary"]
        srcs = sorted(pp["source"].unique())
        ecfp_j = srcs.index(ECFP)
        cos_mat = pp.pivot(index="dataset", columns="source", values="cosine_rank")[srcs].to_numpy()
        tan_mat = pp.pivot(index="dataset", columns="source", values="tani_rank")[srcs].to_numpy()
        Rc, Rt = cos_mat.mean(0), tan_mat.mean(0)
        if not np.isclose(stats.kendall_tau_b(Rc, Rt), h2["tau"], atol=1e-12):
            fails.append("per-dataset audit tau mismatch")
        if not np.isclose(Rt[ecfp_j] - Rc[ecfp_j], h2["ecfp_delta_rank"], atol=1e-12):
            fails.append("per-dataset audit Δrank mismatch")
        if not np.isclose(Rc[ecfp_j], h2["ecfp_avg_rank_cosine"], atol=1e-12):
            fails.append("per-dataset audit cosine avg-rank mismatch")

        # ---- specific bases present, single-task, is_headline False ----
        for b in ["auroc", "mae"]:
            rb = head2[head2["metric_basis"] == b]
            if rb.empty:
                fails.append(f"specific basis {b} missing"); continue
            if bool(rb.iloc[0]["is_headline"]):
                fails.append(f"specific basis {b} marked headline")
            mb = per_ds2[(per_ds2["metric_basis"] == b)]
            tasks = set(mb["metric"].unique())
            if b == "auroc" and tasks != {"auroc"}:
                fails.append("auroc basis metric drift")
            if b == "mae" and tasks != {"mae"}:
                fails.append("mae basis metric drift")

        # ---- consistency guard plumbing (build a substrate from our cosine ranks) ----
        sub_path = root / "guard" / "aggregated_per_dataset.parquet"
        _write_fake_substrate(sub_path, [r for r in per_ds2.to_dict("records")
                                         if r["metric_basis"] == "primary"])
        g_out = root / "guard" / "stats"
        _, _, qg = run(cos2, tani2, data2, g_out, g_out / "_m",
                       B=50, points_B=16, workers=1, allow_incomplete=False,
                       substrate_path=sub_path)
        guard = qg["consistency_guard"]
        if not guard["checked"]:
            fails.append("guard not checked when substrate present")
        elif guard["max_abs_diff"] > 1e-9:
            fails.append(f"guard max|Δ| not ~0 ({guard['max_abs_diff']})")

        # ---- determinism ----
        out3 = root / "dg" / "stats_rerun"
        head3, per_ds3, _ = run(cos2, tani2, data2, out3, out3 / "_m",
                                B=200, points_B=16, workers=1, allow_incomplete=False,
                                substrate_path=root / "dg" / "missing.parquet")
        if not head2.equals(head3):
            fails.append("headline not deterministic")
        if not per_ds2.equals(per_ds3):
            fails.append("per-dataset not deterministic")

        # ---- no forbidden columns ----
        leaked = (set(head2.columns) | set(per_ds2.columns)) & FORBIDDEN_COLS
        if leaked:
            fails.append(f"forbidden columns: {sorted(leaked)}")

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails[:20]:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED: perfect-invariance (tau=1, Δ=0), degraded-sensitivity (Δ>0, tau<1), "
          "per-dataset audit identity, specific-basis scoping, consistency-guard plumbing, "
          "determinism, no-forbidden-columns.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Phase-8 supplement (2/3): ECFP cosine-kNN vs Tanimoto-kNN ranking "
                    "invariance (tau-b + ECFP Δrank, paired bootstrap).")
    p.add_argument("--cosine_dir", default=str(Path(config.PREDICTIONS_DIR) / "knn"),
                   help="Cosine kNN predictions subtree (predictions/knn).")
    p.add_argument("--tanimoto_dir", default="predictions_tanimoto",
                   help="Tanimoto kNN tree (run_probes --knn_tanimoto).")
    p.add_argument("--data_dir", default=str(config.DATA_DIR),
                   help="Root with {dataset}/test.csv — used only for (unused) RANDOM floors.")
    p.add_argument("--out_dir", default=str(config.STATS_DIR))
    p.add_argument("--metrics_root",
                   default=str(Path(config.STATS_DIR) / "_tanimoto_metrics"),
                   help="Where metrics.run writes the cosine/ and tanimoto/ point tables.")
    p.add_argument("--substrate", default="aggregated_per_dataset.parquet",
                   help="Optional Phase-5 substrate for the cosine-rank consistency guard.")
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B,
                   help="Dataset-level paired bootstrap replicates for tau / Δrank CIs.")
    p.add_argument("--points_bootstrap_B", type=int, default=50,
                   help="metrics.run bootstrap for the POINT pass (CIs unused here; points "
                        "are B-independent). Small by default to save compute.")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--allow_incomplete", action="store_true",
                   help="Pass through to metrics.run (dry-runs only).")
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test(); return
    run(args.cosine_dir, args.tanimoto_dir, args.data_dir, args.out_dir, args.metrics_root,
        args.bootstrap_B, args.points_bootstrap_B, args.workers, args.allow_incomplete,
        args.substrate)


if __name__ == "__main__":
    main()