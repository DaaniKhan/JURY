"""
curves_extended.py — Phase-8 supplementary script (1 of 3).

DESCRIPTIVE large-subset k / shot curves from the extended-sweep predictions tree
(predictions_extended/). Numbers only; Phase-7 plots.py draws. NO Friedman, NO
Nemenyi, NO Kendall tau / W, NO ranking — this is a descriptive panel, by contract.

WHY THIS EXISTS
  config.SWEEP_EXTENDED tails (k>32, shots>per-task ceiling) are run ONLY on the
  datasets large enough to support them (run_probes._shots_eligible / k<=n_train).
  Eligibility therefore SHRINKS the contributing dataset set as the sweep grows, so
  every curve point is annotated with the number of datasets behind it. The panel
  shows whether finer k / larger shot budgets keep tracking the labels on the subset
  that can support them.

WHAT IT READS  (all frozen, unchanged)
  predictions_extended/{kmeans,mlp}/{dataset}/{source_key}__{sweep}__{seed}.npz
      written under the BASE probe identity (run_probes cells_for_pair, extended
      branch) -> metrics.parse_path reads them directly, no variant shim needed.
  data/{dataset}/test.csv  (only via metrics.run, for the analytic RANDOM floor).

HOW IT COMPUTES  (reuse, never re-implement)
  * Per-cell metric points + per-cell test-set bootstrap CIs + analytic RANDOM floors
    are produced by metrics.run UNCHANGED (locked seed-average-before-point semantics,
    locked floors). We do not re-implement a single metric.
  * Skill-score normalization is computed per row with aggregate.perfect_value and the
    aggregate.py skill-score formula  norm = (point - floor) / (perfect - floor)  --
    applied row-wise so the eligibility-ragged extended tree (a source may be absent at
    high k via the engine's k<=n_valid_train guard) cannot trip aggregate.build_substrate's
    cross-source integrity assertion. The arithmetic is identical to aggregate.py; only
    the integrity gate (inappropriate for a ragged descriptive panel) is omitted.
  * Each curve point aggregates over the datasets ELIGIBLE AT THAT POINT (per-point set,
    by design) with the same sd convention as aggregate._agg_block.

OUTPUTS  (under stats/)
  curves_extended.parquet              tidy curve table: one row per
                                       (metric_basis, probe, sweep_kind, sweep_value,
                                       source); raw + normalized descriptive stats with
                                       three honest dataset counts.
  curves_extended_membership.parquet   full audit: one row per
                                       (metric_basis, probe, sweep_kind, sweep_value,
                                       source, dataset) -> point, norm_score, finiteness.
                                       Re-aggregating this table reproduces every curve
                                       row exactly (asserted in --self_test).
  curves_extended_qa.json              sources present vs expected, per-(probe,sweep)
                                       points + n_datasets range, ragged-source gaps,
                                       determinism + "no ranking columns" guard.
  stats/_extended_metrics/             metrics.run artifacts for the extended tree
                                       (isolated so its fixed-name sidecars never collide
                                       with the headline metrics_long / Phase-6 stats).

HEADLINE SPACE = normalized (skill score); raw retained for transparency. metric_basis
'primary' is normalized-only and task-POOLED (clf AUROC-skill datasets UNION reg
MAE-skill datasets) -- raw AUROC and MAE cannot be averaged across tasks. Scope is
OVERALL only (high-k/high-shot subsets are too small to break out per ADMET category
honestly). Primary-region continuation (k<=32 / shots<=ceiling) is left to Phase-7
plots.py, which overlays the already-normalized Phase-5 substrate on the SAME skill
scale -- not restitched here.

Run:
    python curves_extended.py --predictions_dir predictions_extended --data_dir ./data
    python curves_extended.py --self_test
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
import aggregate
import stats

# Only the two swept probes have extended panels (run_probes.EXTENDED_PROBES). Any other
# probe directory under the extended tree is unexpected and surfaced in QA, never silently
# folded in.
EXTENDED_PROBES = ("kmeans", "mlp")

# On-disk source keys we expect (metrics_long.source carries the KEY, not the HF name).
EXPECTED_SOURCE_KEYS = set(config.MODEL_KEYS) | {config.ECFP_KEY}

# Columns that must NEVER appear in this descriptive panel (contract guard).
FORBIDDEN_COLS = {"rank", "average_rank", "tau", "mean_tau", "kendall_w",
                  "friedman_chi2", "cd_value", "nemenyi", "p_value"}


# ──────────────────────────────────────────────────────────────────────────────
# NORMALIZATION  (row-wise skill score; identical arithmetic to aggregate.py, no gate)
# ──────────────────────────────────────────────────────────────────────────────

def attach_norm(emb: pd.DataFrame, floors: pd.DataFrame) -> pd.DataFrame:
    """Attach floor/perfect and the skill-score norm to each embedding row.
    floor per (dataset, metric) from the RANDOM __floor__ rows; perfect from
    aggregate.perfect_value. Degenerate (perfect == floor) -> norm NaN (kept, flagged).
    Mirrors aggregate.build_substrate 107-133 row-wise (no cross-source assertion)."""
    floor_map = {(d, m): p for d, m, p in
                 zip(floors["dataset"], floors["metric"], floors["point"])}
    keys = list(zip(emb["dataset"], emb["metric"]))
    missing = sorted({k for k in keys if k not in floor_map})
    if missing:
        raise RuntimeError(f"missing RANDOM floor for (dataset,metric): {missing[:10]}")

    emb = emb.copy()
    emb["floor"] = [floor_map[k] for k in keys]
    emb["perfect"] = emb["metric"].map(aggregate.perfect_value).astype(float)
    denom = emb["perfect"].to_numpy() - emb["floor"].to_numpy()
    degenerate = denom == 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        emb["norm_score"] = np.where(degenerate, np.nan,
                                     (emb["point"].to_numpy() - emb["floor"].to_numpy()) / denom)
    emb["norm_degenerate"] = degenerate
    return emb


# ──────────────────────────────────────────────────────────────────────────────
# DESCRIPTIVE AGGREGATION  (per-point dataset set; aggregate.py sd convention)
# ──────────────────────────────────────────────────────────────────────────────

def _descr(vals: np.ndarray) -> dict:
    """mean/sd/min/max over FINITE entries, with aggregate._agg_block's sd convention:
    ddof=1 when >1 finite, 0.0 when exactly 1, NaN when 0. n = finite count."""
    v = np.asarray(vals, dtype=float)
    fin = np.isfinite(v)
    n = int(fin.sum())
    if n == 0:
        return dict(n=0, mean=np.nan, sd=np.nan, min=np.nan, max=np.nan)
    vf = v[fin]
    sd = float(np.std(vf, ddof=1)) if n > 1 else 0.0
    return dict(n=n, mean=float(vf.mean()), sd=sd, min=float(vf.min()), max=float(vf.max()))


def _sweep_kind(sweep_token: str) -> str:
    if sweep_token.startswith("k"):
        return "k"
    if sweep_token.startswith("shots"):
        return "shots"
    raise ValueError(f"unexpected sweep_token in extended tree: {sweep_token!r}")


def build_curves(emb: pd.DataFrame):
    """Return (curves_df, membership_df) from normalized embedding rows.

    Specific-metric bases: one basis per computed metric (single task by nature); raw +
    norm descriptive stats. metric_basis='primary': each dataset at its task's primary
    metric, pooled across tasks, normalized ONLY (raw cross-task pooling is undefined)."""
    emb = emb.copy()
    emb["sweep_kind"] = emb["sweep_token"].map(_sweep_kind)

    curve_rows, member_rows = [], []

    # ---- (A) specific metrics ---------------------------------------------------
    for metric, gm in emb.groupby("metric", sort=True):
        tier = stats._metric_tier_for_basis(metric)
        hib = bool(config.METRIC_HIGHER_IS_BETTER[metric])
        task_scope = _single_task_scope(gm)            # asserts single task
        _emit_basis(metric, tier, task_scope, hib, gm, raw=True,
                    curve_rows=curve_rows, member_rows=member_rows)

    # ---- (B) primary (task-pooled, normalized-only) -----------------------------
    prim = emb[emb["metric"].to_numpy()
               == emb["task_type"].map(config.PRIMARY_METRIC).to_numpy()]
    if not prim.empty:
        _emit_basis("primary", "primary", "pooled", None, prim, raw=False,
                    curve_rows=curve_rows, member_rows=member_rows)

    curves = pd.DataFrame(curve_rows)
    members = pd.DataFrame(member_rows)
    if not curves.empty:
        curves = curves.sort_values(
            ["metric_basis", "probe", "sweep_kind", "sweep_value_int", "source"],
            kind="stable").reset_index(drop=True)
    if not members.empty:
        members = members.sort_values(
            ["metric_basis", "probe", "sweep_kind", "sweep_value_int", "source", "dataset"],
            kind="stable").reset_index(drop=True)
    return curves, members


def _single_task_scope(g: pd.DataFrame) -> str:
    tasks = set(g["task_type"].unique().tolist())
    if tasks == {"classification"}:
        return "classification"
    if tasks == {"regression"}:
        return "regression"
    raise RuntimeError(f"specific-metric slice spans multiple tasks {tasks} — "
                       "metric/task registry drift")


def _emit_basis(metric_basis, tier, task_scope, hib, block, raw,
                curve_rows, member_rows):
    """One metric_basis -> curve rows over (probe, sweep_kind, sweep_value, source) and
    the matching membership rows. raw=False blanks raw stats (pooled primary)."""
    gcols = ["probe", "sweep_kind", "sweep_value_int", "source"]
    for (probe, sweep_kind, sweep_value, source), cell in block.groupby(gcols, sort=True):
        pts = cell["point"].to_numpy(dtype=float)
        nrm = cell["norm_score"].to_numpy(dtype=float)
        d_pt = _descr(pts) if raw else dict(n=0, mean=np.nan, sd=np.nan, min=np.nan, max=np.nan)
        d_nm = _descr(nrm)
        curve_rows.append(dict(
            metric_basis=metric_basis, metric_tier=tier, probe=probe,
            sweep_kind=sweep_kind, sweep_value_int=int(sweep_value), source=source,
            task_scope=task_scope, higher_is_better=hib,
            n_datasets_eligible=int(cell["dataset"].nunique()),
            n_datasets_point=int(d_pt["n"]) if raw else None,
            n_datasets_norm=int(d_nm["n"]),
            mean_point=d_pt["mean"], sd_point=d_pt["sd"],
            min_point=d_pt["min"], max_point=d_pt["max"],
            mean_norm=d_nm["mean"], sd_norm=d_nm["sd"],
            min_norm=d_nm["min"], max_norm=d_nm["max"],
            raw_defined=bool(raw),
        ))
        for _, r in cell.iterrows():
            pt = float(r["point"]); nm = float(r["norm_score"])
            member_rows.append(dict(
                metric_basis=metric_basis, probe=probe, sweep_kind=sweep_kind,
                sweep_value_int=int(sweep_value), source=source, dataset=r["dataset"],
                task_type=r["task_type"], point=pt, norm_score=nm,
                point_finite=bool(np.isfinite(pt)), norm_finite=bool(np.isfinite(nm)),
                norm_degenerate=bool(r["norm_degenerate"]),
            ))


# ──────────────────────────────────────────────────────────────────────────────
# QA
# ──────────────────────────────────────────────────────────────────────────────

def build_qa(emb, curves, members, B, predictions_dir, extra_probes):
    src_present = sorted(emb["source"].unique().tolist())
    # ragged-source gaps: within a (metric_basis, probe, sweep_kind, sweep_value) POINT the
    # datasets eligible are the union over sources; a source covering FEWER datasets than that
    # union is a real per-source drop (the engine's k<=n_valid_train guard at high k). The
    # signal is per-source dataset UNDER-COVERAGE at a point — not whole-source absence, since
    # a partly-dropped source still appears at the point via its surviving datasets.
    gaps = []
    if not members.empty:
        for (mb, probe, sk, sv), g in members.groupby(
                ["metric_basis", "probe", "sweep_kind", "sweep_value_int"], sort=True):
            point_datasets = set(g["dataset"].unique())          # union eligible at this point
            for src, gs in g.groupby("source", sort=True):
                missing_ds = sorted(point_datasets - set(gs["dataset"].unique()))
                if missing_ds:
                    gaps.append(dict(metric_basis=mb, probe=probe, sweep_kind=sk,
                                     sweep_value_int=int(sv), source=src,
                                     n_datasets=int(gs["dataset"].nunique()),
                                     n_datasets_point_union=len(point_datasets),
                                     missing_datasets=missing_ds))
    # per (probe, sweep) summary of points + n_datasets range
    sweep_summary = []
    if not curves.empty:
        for (probe, sk), g in curves.groupby(["probe", "sweep_kind"], sort=True):
            sweep_summary.append(dict(
                probe=probe, sweep_kind=sk,
                sweep_values=sorted(g["sweep_value_int"].unique().tolist()),
                n_datasets_norm_min=int(g["n_datasets_norm"].min()),
                n_datasets_norm_max=int(g["n_datasets_norm"].max())))
    forbidden_hit = sorted((set(curves.columns) | set(members.columns)) & FORBIDDEN_COLS)
    return dict(
        predictions_dir=str(predictions_dir),
        scope="overall_only",
        headline_space="normalized_skill_score",
        bootstrap_B=int(B),
        n_curve_rows=int(len(curves)),
        n_membership_rows=int(len(members)),
        n_datasets_total=int(emb["dataset"].nunique()),
        datasets=sorted(emb["dataset"].unique().tolist()),
        sources_present=src_present,
        n_sources_present=len(src_present),
        expected_source_keys=sorted(EXPECTED_SOURCE_KEYS),
        sources_complete=bool(set(src_present) == EXPECTED_SOURCE_KEYS),
        probes_present=sorted(emb["probe"].unique().tolist()),
        unexpected_probe_dirs=sorted(extra_probes),
        metric_bases=sorted(curves["metric_basis"].unique().tolist()) if not curves.empty else [],
        sweep_summary=sweep_summary,
        ragged_source_gaps=gaps,
        ranking_columns_present=forbidden_hit,        # must be [] by contract
        determinism="pure groupby aggregation over deterministic metrics.run output; "
                    "stable sorts; independent of run/order.",
    )


# ──────────────────────────────────────────────────────────────────────────────
# DRIVER
# ──────────────────────────────────────────────────────────────────────────────

def run(predictions_dir, data_dir, out_dir, metrics_out, B, workers, allow_incomplete):
    predictions_dir = Path(predictions_dir)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    metrics_out = Path(metrics_out); metrics_out.parent.mkdir(parents=True, exist_ok=True)

    # 1) metrics + floors via the FROZEN engine (writes its own long + sidecars).
    df_long = metrics.run(predictions_dir, data_dir, metrics_out, workers, B, allow_incomplete)

    # 2) split embedding rows / floor rows; restrict to the extended probes.
    floors = df_long[df_long["is_floor"]]
    emb_all = df_long[~df_long["is_floor"]]
    extra_probes = set(emb_all["probe"].unique()) - set(EXTENDED_PROBES)
    emb = emb_all[emb_all["probe"].isin(EXTENDED_PROBES)].copy()
    if emb.empty:
        raise SystemExit(f"no extended-probe predictions under {predictions_dir} "
                         f"(probes found: {sorted(emb_all['probe'].unique())})")

    # 3) normalize row-wise, 4) build descriptive curves + membership audit.
    emb = attach_norm(emb, floors)
    curves, members = build_curves(emb)

    # 5) contract guard: this panel carries no ranking/instability columns, ever.
    leaked = (set(curves.columns) | set(members.columns)) & FORBIDDEN_COLS
    if leaked:
        raise RuntimeError(f"ranking columns leaked into descriptive panel: {sorted(leaked)}")

    # nullable int for the raw-undefined (primary) n_datasets_point
    if not curves.empty:
        curves["n_datasets_point"] = curves["n_datasets_point"].astype("Int64")

    curves.to_parquet(out_dir / "curves_extended.parquet", index=False)
    members.to_parquet(out_dir / "curves_extended_membership.parquet", index=False)
    qa = build_qa(emb, curves, members, B, predictions_dir, extra_probes)
    with open(out_dir / "curves_extended_qa.json", "w") as f:
        json.dump(qa, f, indent=2, default=str)

    print(f"[curves_extended] datasets={qa['n_datasets_total']} "
          f"sources={qa['n_sources_present']}/{len(EXPECTED_SOURCE_KEYS)} "
          f"curve_rows={len(curves)} membership_rows={len(members)}")
    print(f"[curves_extended] bases={qa['metric_bases']}")
    for s in qa["sweep_summary"]:
        print(f"[curves_extended]   {s['probe']}/{s['sweep_kind']} "
              f"values={s['sweep_values']} n_datasets∈[{s['n_datasets_norm_min']},{s['n_datasets_norm_max']}]")
    if qa["ragged_source_gaps"]:
        print(f"[curves_extended] {len(qa['ragged_source_gaps'])} ragged-source gap(s) "
              f"(per-source k>n_valid_train) — see QA.")
    if qa["unexpected_probe_dirs"]:
        print(f"[curves_extended] WARNING unexpected probe dirs ignored: {qa['unexpected_probe_dirs']}")
    print(f"[curves_extended] wrote stats/curves_extended* (+ _extended_metrics/)")
    return curves, members, qa


# ──────────────────────────────────────────────────────────────────────────────
# SELF-TEST  (synthetic predictions_extended/ tree; no real data) — built from the
# REAL writer probe_engine.save_predictions so the npz schema is byte-faithful.
# ──────────────────────────────────────────────────────────────────────────────

def _write_cell(tree, probe, dataset, source_key, sweep_tok, seed_tok, task,
                scores, labels, indices, *, k=None):
    import probe_engine as pe
    meta = dict(probe=probe, dataset=dataset, source=source_key, task_type=task,
                sweep_token=sweep_tok, seed_token=seed_tok,
                sweep_value=int(sweep_tok[1:]) if sweep_tok.startswith("k")
                else int(sweep_tok[len("shots"):]),
                seed="NA" if seed_tok == "seedNA" else int(seed_tok[len("seed"):]),
                n_total_test=int(len(labels)), n_dropped_test=0,
                n_valid_train=64, category=config.category_for(dataset))
    if probe == "kmeans":                       # diagnostics metrics.process_pair reads
        kk = int(k)
        meta.update({
            "diag__k": kk, "diag__seed": int(seed_tok[len("seed"):]),
            "diag__cluster_train_sizes": [max(1, 64 // kk)] * kk,
            "diag__cluster_readouts": [float(labels.mean())] * kk,
            "diag__n_empty_clusters": 0, "diag__empty_cluster_fraction": 0.0,
            "diag__n_underfilled_clusters": 0, "diag__underfilled_cluster_fraction": 0.0,
            "diag__underfilled_threshold": config.KMEANS_UNDERFILLED_THRESHOLD,
            "diag__n_fallback_test": 0, "diag__kmeans_inertia": 1.0, "diag__kmeans_n_iter": 3,
        })
    path = pe.prediction_path(tree, probe, dataset, source_key, sweep_tok, seed_tok)
    pe.save_predictions(path, scores, labels, indices, meta)


def _make_synth_tree(root: Path):
    """Two clf + one reg dataset; 3 source keys; kmeans k∈{64,128}, mlp shots
    (clf {256,512} / reg {128,256}); 5 seeds each. One source dropped at k=128 on
    one dataset to exercise ragged tolerance. Also writes data/{ds}/test.csv floors."""
    import probe_engine as pe
    rng = np.random.default_rng(7)
    tree = root / "predictions_extended"
    data = root / "data"
    srcs = ["ECFP", config.MODEL_KEYS[0], config.MODEL_KEYS[1]]
    clf_ds = ["ames", "herg"]            # real stems -> real ADMET category
    reg_ds = ["caco2_reg"]
    n_test = 50

    def labels_for(task):
        if task == "classification":
            y = (rng.random(n_test) < 0.5).astype(float); y[0], y[1] = 0.0, 1.0
            return y
        return rng.normal(size=n_test)

    layout = {}                          # (ds, task) -> labels (shared across cells)
    for ds in clf_ds:
        layout[(ds, "classification")] = labels_for("classification")
    for ds in reg_ds:
        layout[(ds, "regression")] = labels_for("regression")

    for (ds, task), y in layout.items():
        (data / ds).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({config.LABEL_COL: y}).to_csv(data / ds / "test.csv", index=False)
        idx = np.arange(n_test, dtype=np.int64)
        km_shots = (256, 512) if task == "classification" else None
        mlp_shots = (256, 512) if task == "classification" else (128, 256)
        for src in srcs:
            # kmeans extended k
            for kk in (64, 128):
                if kk == 128 and src == srcs[2] and ds == clf_ds[0]:
                    continue                          # ragged: drop one source at k=128
                for seed in range(5):
                    if task == "classification":
                        sc = np.clip(0.5 + 0.3 * (y - 0.5) + 0.05 * rng.normal(size=n_test), 0, 1)
                    else:
                        sc = y + 0.2 * rng.normal(size=n_test)
                    _write_cell(tree, "kmeans", ds, src, f"k{kk}", f"seed{seed}", task,
                                sc, y, idx, k=kk)
            # mlp extended shots
            for sh in mlp_shots:
                for seed in range(5):
                    if task == "classification":
                        sc = np.clip(0.5 + 0.35 * (y - 0.5) + 0.05 * rng.normal(size=n_test), 0, 1)
                    else:
                        sc = y + 0.15 * rng.normal(size=n_test)
                    _write_cell(tree, "mlp", ds, src, f"shots{sh}", f"seed{seed}", task,
                                sc, y, idx)
    return tree, data


def self_test():
    import tempfile
    fails = []
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        tree, data = _make_synth_tree(root)
        out_dir = root / "stats"
        m_out = out_dir / "_extended_metrics" / "metrics_extended_long.parquet"

        curves, members, qa = run(tree, data, out_dir, m_out,
                                  B=64, workers=1, allow_incomplete=False)

        # 1) no ranking columns
        if qa["ranking_columns_present"]:
            fails.append(f"ranking columns present: {qa['ranking_columns_present']}")

        # 2) membership re-aggregates to the curve rows EXACTLY (norm headline)
        for _, cr in curves.iterrows():
            sub = members[(members["metric_basis"] == cr["metric_basis"]) &
                          (members["probe"] == cr["probe"]) &
                          (members["sweep_kind"] == cr["sweep_kind"]) &
                          (members["sweep_value_int"] == cr["sweep_value_int"]) &
                          (members["source"] == cr["source"])]
            d = _descr(sub["norm_score"].to_numpy())
            if d["n"] != int(cr["n_datasets_norm"]):
                fails.append(f"n_datasets_norm mismatch {cr['metric_basis']}/{cr['probe']}/"
                             f"{cr['sweep_value_int']}/{cr['source']}: {d['n']} vs {cr['n_datasets_norm']}")
            if d["n"] > 0 and not np.isclose(d["mean"], cr["mean_norm"], rtol=0, atol=1e-12):
                fails.append(f"mean_norm mismatch {cr['metric_basis']}/{cr['probe']}/"
                             f"{cr['sweep_value_int']}/{cr['source']}")
            if int(cr["n_datasets_eligible"]) != int(sub["dataset"].nunique()):
                fails.append("n_datasets_eligible mismatch")

        # 3) primary basis: pooled, normalized-only, raw blank
        prim = curves[curves["metric_basis"] == "primary"]
        if prim.empty:
            fails.append("primary basis missing")
        else:
            if not (prim["task_scope"] == "pooled").all():
                fails.append("primary not pooled")
            if prim["raw_defined"].any():
                fails.append("primary raw_defined should be False")
            if prim["mean_point"].notna().any():
                fails.append("primary mean_point should be NaN")
            # pooled count == clf datasets (auroc) + reg datasets (mae) eligible at the point
            pm = members[members["metric_basis"] == "primary"]
            tasks = set(pm["task_type"].unique())
            if tasks != {"classification", "regression"}:
                fails.append(f"primary membership tasks {tasks} (expected both)")

        # 4) specific-metric primary-tier sanity: auroc on clf only, mae on reg only
        au = members[members["metric_basis"] == "auroc"]
        if not au.empty and set(au["task_type"].unique()) != {"classification"}:
            fails.append("auroc spans non-clf datasets")
        ma = members[members["metric_basis"] == "mae"]
        if not ma.empty and set(ma["task_type"].unique()) != {"regression"}:
            fails.append("mae spans non-reg datasets")

        # 5) normalization arithmetic matches aggregate skill score independently
        long = pd.read_parquet(m_out)
        emb = long[~long["is_floor"] & long["probe"].isin(EXTENDED_PROBES)].copy()
        floors = long[long["is_floor"]]
        fmap = {(d, m): p for d, m, p in zip(floors["dataset"], floors["metric"], floors["point"])}
        chk = 0
        for _, r in emb.iterrows():
            fl = fmap[(r["dataset"], r["metric"])]
            pf = aggregate.perfect_value(r["metric"])
            exp = np.nan if pf == fl else (r["point"] - fl) / (pf - fl)
            got = members[(members["probe"] == r["probe"]) &
                          (members["sweep_value_int"] == r["sweep_value_int"]) &
                          (members["source"] == r["source"]) &
                          (members["dataset"] == r["dataset"]) &
                          (members["metric_basis"] == r["metric"])]
            if got.empty:
                continue
            g = float(got["norm_score"].iloc[0])
            if not ((np.isnan(exp) and np.isnan(g)) or np.isclose(exp, g, atol=1e-12)):
                fails.append(f"norm mismatch {r['dataset']}/{r['metric']}: {exp} vs {g}"); 
            chk += 1
        if chk == 0:
            fails.append("normalization cross-check ran on 0 rows")

        # 6) ragged tolerance: at kmeans k=128 the dropped source is absent for ONE clf
        #    dataset; that under-coverage must be FLAGGED in QA gaps (not silently averaged),
        #    while peer sources keep full coverage, and nothing crashed.
        k128 = members[(members["probe"] == "kmeans") & (members["sweep_value_int"] == 128) &
                       (members["metric_basis"] == "auroc")]
        if k128.empty:
            fails.append("kmeans k=128 auroc membership missing")
        gap_hits = [g for g in qa["ragged_source_gaps"]
                    if g["probe"] == "kmeans" and g["sweep_value_int"] == 128]
        if not gap_hits:
            fails.append("ragged-source gap at kmeans k=128 not flagged in QA")
        else:
            for g in gap_hits:                      # flagged-missing must truly be absent
                if g["metric_basis"] == "auroc":
                    present_ds = set(k128[k128["source"] == g["source"]]["dataset"])
                    if set(g["missing_datasets"]) & present_ds:
                        fails.append("flagged missing dataset actually present in membership")

        # 7) determinism: a second run yields identical curve + membership parquets
        out2 = root / "stats2"
        m_out2 = out2 / "_extended_metrics" / "metrics_extended_long.parquet"
        c2, m2, _ = run(tree, data, out2, m_out2, B=64, workers=1, allow_incomplete=False)
        if not curves.equals(c2):
            fails.append("curves not deterministic across runs")
        if not members.equals(m2):
            fails.append("membership not deterministic across runs")

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails[:20]:
            print("  ", f)
        sys.exit(1)
    print("SELF-TEST PASSED: membership↔curve identity, primary pooling, per-task metric "
          "scoping, skill-score normalization vs aggregate, ragged-source tolerance, "
          "no-ranking guard, determinism.")


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Phase-8 supplement (1/3): descriptive extended k/shot curves "
                    "(numbers only; no ranking).")
    p.add_argument("--predictions_dir", default="predictions_extended",
                   help="Extended-sweep predictions tree (run_probes --extended).")
    p.add_argument("--data_dir", default=str(config.DATA_DIR),
                   help="Root with {dataset}/test.csv — used only for RANDOM floors.")
    p.add_argument("--out_dir", default=str(config.STATS_DIR))
    p.add_argument("--metrics_out",
                   default=str(Path(config.STATS_DIR) / "_extended_metrics" /
                               "metrics_extended_long.parquet"),
                   help="Where metrics.run writes the extended long table + sidecars "
                        "(isolated from headline metrics_long / Phase-6 stats).")
    p.add_argument("--bootstrap_B", type=int, default=config.BOOTSTRAP_B)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--allow_incomplete", action="store_true",
                   help="Pass through to metrics.run (dry-runs only; real runs need all seeds).")
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test(); return
    run(args.predictions_dir, args.data_dir, args.out_dir, args.metrics_out,
        args.bootstrap_B, args.workers, args.allow_incomplete)


if __name__ == "__main__":
    main()