"""
run_probes.py — Phase 3 orchestrator for the frozen-representation benchmark.

Drives the validated single-cell engine (probe_engine.py) across the full grid and
produces the complete predictions/ tree. It computes NOTHING itself: no metrics, no
bootstrap, no aggregation, no RANDOM, no seed-averaging, no embedding re-extraction.
Every value is produced by run_cell_prepared; this script only decides WHICH cells to
run, loads each (dataset, source) once, and parallelizes across pairs.

Design (locked with the user):
  * Unit of work = one (dataset, source) PAIR. The pair's embeddings are loaded once
    (probe_engine.load_dataset_source) and ALL its cells — kNN, Ridge, the k×seed
    k-means grid, the shots×seed MLP grid — run on that one in-memory copy
    (lever 2: load-reuse; lever 3: torch stays warm across the pair's MLP cells).
  * Parallelism across pairs via a process pool (lever 1). Output is independent of
    worker count: every cell is independent and seeded, so the predictions/ tree is
    byte-identical whether run on 1 worker or 64. Workers exist only for speed.
  * Sources = the 11 EMBEDDING sources (10 models + ECFP). RANDOM is NEVER run here;
    it is an eval-time chance-floor injected in Phase 4.
  * Seeds (5) apply to k-means and MLP only; kNN/Ridge are deterministic (one cell).
  * Sweeps come from config (K_SWEEP_PRIMARY; per-task shot_sweep_for) — this script
    never invents sweep points. CPU by default (k-means dominates cost; GPU would only
    touch the tiny MLP and serialize many CPU workers).
  * Robust to partial failure: a bad pair/cell is logged and skipped, the run
    continues, and the process exits non-zero if ANYTHING is missing at the end.
  * Resumable: --skip_existing skips finished cells (and whole finished pairs without
    loading); atomic writes in the engine guarantee no half-written .npz.

Thread-oversubscription guard: BLAS/OpenMP threads are pinned so that
threads_per_worker = cpu_count // workers (workers=1 -> all cores for fast Ridge/
k-means BLAS; workers=N -> 1..k each, so N processes don't each spawn cpu_count
threads and thrash). Set before the pool spawns; spawned children inherit it.

python run_probes.py --workers 10 --dry_run

python run_probes.py --workers 40 --skip_existing --cpus 50

python run_probes.py --verify

python run_probes.py --mlp_full --cpus 50 --workers 40   # MLP on the full train set

"""

from __future__ import annotations

# ── Thread caps FIRST (before numpy/sklearn/torch import in this process or spawned
#    children). main() hard-assigns the derived cap (cpus // workers) into the BLAS env
#    right before the pool spawns, so the derived value is authoritative and any
#    inherited env is overwritten. The safe default for an un-orchestrated import (e.g.
#    --dry_run) is single-threaded.
import os
# NOTE: BLAS/OpenMP thread caps are NOT forced here. Pinning at module import would
# also pin the parent process — and therefore the in-process --workers 1 path — to a
# single thread, crippling the BLAS-heavy probes (Ridge solve, k-means) precisely when
# we want them to use every core. Instead, main() sets the caps to
# cpus // workers RIGHT BEFORE the process pool is created: spawned children
# re-import numpy/sklearn fresh and inherit the capped env, while --workers 1 (no pool,
# runs in the uncapped parent) is free to use all cores. Outputs are identical at any
# thread count; this only affects speed.

import argparse
import json
import math
import platform
import socket
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from itertools import product
from multiprocessing import get_context
from pathlib import Path

import pandas as pd

import config
import probe_engine as pe


# ──────────────────────────────────────────────────────────────────────────────
# CELL ENUMERATION  (single source of truth for "what cells exist" — used by the
# planner, the per-pair runner, and reconciliation, so they can never disagree)
# ──────────────────────────────────────────────────────────────────────────────

def enumerate_cells(probes, task_type: str):
    """Yield (probe, sweep_value, seed) for the selected probes at this task type.
    kNN/Ridge: one deterministic cell. k-means: K_SWEEP_PRIMARY × SEEDS.
    MLP: shot_sweep_for(task_type) × SEEDS."""
    for probe in probes:
        swept = config.PROBE_SPEC[probe]["swept"]
        if swept is None:                       # knn, ridge — deterministic
            yield (probe, None, None)
        elif swept == "k":                      # kmeans
            for k, seed in product(config.K_SWEEP_PRIMARY, config.SEEDS):
                yield (probe, k, seed)
        elif swept == "shots":                  # mlp
            for sh, seed in product(config.shot_sweep_for(task_type), config.SEEDS):
                yield (probe, sh, seed)
        else:
            raise ValueError(f"Unknown sweep kind '{swept}' for probe '{probe}'.")


def cell_out_path(out_dir, probe, dataset, source_key, sweep_value, seed) -> Path:
    """Resolve a cell's .npz path using the engine's own token/path builders, so the
    orchestrator's notion of a cell's location can never drift from the engine's."""
    sweep_tok = pe.sweep_token(probe, sweep_value)
    seed_tok = pe.seed_token(probe, seed)
    return pe.prediction_path(out_dir, probe, dataset, source_key, sweep_tok, seed_tok)


# ──────────────────────────────────────────────────────────────────────────────
# RUN MODES  (non-headline runs are ISOLATED, additive variants of the headline grid;
# they share this one cell-enumeration path so planner/runner/reconcile can never
# disagree — exactly as the headline does. The headline path is behaviourally
# unchanged: mode='headline' reproduces enumerate_cells() one-for-one.)
# ──────────────────────────────────────────────────────────────────────────────
#
#   headline : the validated grid (4 probes), tree = predictions/.
#   lambda   : ridge re-fit at each supplementary λ, ALL sources, tree =
#              predictions_lambda/ridge_lam{tag}/ (isolated per λ via the engine's
#              disk identity).                                       [F8 strand b1]
#   tanimoto : Tanimoto-kernel kNN, ECFP source ONLY, tree =
#              predictions_tanimoto/knn_tanimoto/.                   [F8 strand c]
#   extended : k-means k>32 and MLP shots>primary-ceiling on the large-dataset
#              subset (per-dataset eligibility), BASE probe identity, tree =
#              predictions_extended/.                                [F8 strand b2]
#   mlpfull  : MLP trained on the FULL training set (no shot budget), ALL sources,
#              BASE probe identity, token 'full', tree = predictions_mlpfull/. Becomes
#              the headline MLP operating point in Phase B (merged into the headline
#              metrics); the few-shot MLP grid is unchanged and demoted to §3.

# Extended sweep tails derived from config (NOT hand-set): the SWEEP_EXTENDED points
# strictly above EACH task's own primary ceiling, so every probe's curve continues
# without a gap. k (k-means, task-agnostic): {64,128,256,512}. MLP shots are per-task
# because the primary shot ceilings are themselves per-task (clf bound by 2·min-minority
# -> 128; reg bound by min train size -> 64): clf {256,512}; reg {128,256,512}.
EXTENDED_K = tuple(k for k in config.SWEEP_EXTENDED if k > max(config.K_SWEEP_PRIMARY))
EXTENDED_SHOTS_CLF = tuple(s for s in config.SWEEP_EXTENDED
                           if s > max(config.SHOT_SWEEP_CLASSIFICATION))
EXTENDED_SHOTS_REG = tuple(s for s in config.SWEEP_EXTENDED
                           if s > max(config.SHOT_SWEEP_REGRESSION))
EXTENDED_PROBES = ("kmeans", "mlp")          # only the swept probes have extended panels

MODE_TREE = {
    "headline": str(config.PREDICTIONS_DIR),
    "lambda": "predictions_lambda",
    "tanimoto": "predictions_tanimoto",
    "extended": "predictions_extended",
    "mlpfull": "predictions_mlpfull",
}


@dataclass
class CellDesc:
    """One cell to run. `base_probe` drives every config/token lookup (so variants
    reuse the validated probe machinery); `disk_probe` is the on-disk identity
    (== base_probe for the headline, extended, and mlpfull runs, a distinct label for the
    λ/Tanimoto variants). ridge_lambda/knn_tanimoto are passed straight to the engine."""
    base_probe: str
    sweep_value: object
    seed: object
    disk_probe: str
    ridge_lambda: object = None
    knn_tanimoto: bool = False

    def variant_kwargs(self) -> dict:
        kw = {}
        if self.ridge_lambda is not None:
            kw["ridge_lambda"] = self.ridge_lambda
        if self.knn_tanimoto:
            kw["knn_tanimoto"] = True
        return kw


@dataclass(frozen=True)
class RunCfg:
    """Immutable, picklable run configuration threaded into every worker spec so
    planner, runner, and reconcile enumerate identically."""
    mode: str
    probes: tuple
    lambdas: tuple = ()
    extended_k: tuple = ()
    extended_shots_clf: tuple = ()
    extended_shots_reg: tuple = ()


def _shots_eligible(n_shots: int, task: str, n_train, minority) -> bool:
    """Per-dataset MLP extended-shot eligibility (mirrors the engine's shot invariant):
    classification needs each class to supply its even-split quota, i.e. minority >=
    ceil(n_shots/2); regression needs n_train >= n_shots."""
    if task == "classification":
        return minority is not None and minority >= math.ceil(n_shots / 2)
    return n_train is not None and n_train >= n_shots


def cells_for_pair(cfg: RunCfg, task_type, n_train, minority) -> list:
    """The cells one (dataset, source) pair runs under `cfg`. Single source of truth.
    Returns [] when the dataset is un-runnable (task_type None)."""
    if task_type is None:
        return []
    if cfg.mode == "headline":
        return [CellDesc(p, sv, seed, p)
                for (p, sv, seed) in enumerate_cells(cfg.probes, task_type)]
    if cfg.mode == "lambda":
        return [CellDesc("ridge", None, None, f"ridge_lam{pe._lam_tag(L)}", ridge_lambda=L)
                for L in cfg.lambdas]
    if cfg.mode == "tanimoto":
        return [CellDesc("knn", None, None, "knn_tanimoto", knn_tanimoto=True)]
    if cfg.mode == "mlpfull":
        # MLP on the full training set: one cell per seed (stochastic init), for
        # every runnable (dataset, source) pair. The full-train point has no shot
        # budget, so no shot/minority eligibility applies — task-None pairs already
        # returned [] above.
        return [CellDesc("mlp", "full", s, "mlp") for s in config.SEEDS]
    if cfg.mode == "extended":
        out = []
        if "kmeans" in cfg.probes:
            for k in cfg.extended_k:
                if n_train is not None and k <= n_train:
                    out += [CellDesc("kmeans", k, s, "kmeans") for s in config.SEEDS]
        if "mlp" in cfg.probes:
            shot_tail = (cfg.extended_shots_clf if task_type == "classification"
                         else cfg.extended_shots_reg)
            for sh in shot_tail:
                if _shots_eligible(sh, task_type, n_train, minority):
                    out += [CellDesc("mlp", sh, s, "mlp") for s in config.SEEDS]
        return out
    raise ValueError(f"unknown run mode {cfg.mode!r}")


def desc_out_path(out_dir, desc: CellDesc, dataset, source_key) -> Path:
    sweep_tok = pe.sweep_token(desc.base_probe, desc.sweep_value)
    seed_tok = pe.seed_token(desc.base_probe, desc.seed)
    return pe.prediction_path(out_dir, desc.disk_probe, dataset, source_key, sweep_tok, seed_tok)


def expected_paths_for_pair(cfg, out_dir, dataset, source_key, task_type, n_train, minority):
    return [desc_out_path(out_dir, d, dataset, source_key)
            for d in cells_for_pair(cfg, task_type, n_train, minority)]


# ──────────────────────────────────────────────────────────────────────────────
# PER-DATASET PEEK  (task type + size are properties of the DATASET, not the source,
# so we read each train.csv ONCE — not once per pair)
# ──────────────────────────────────────────────────────────────────────────────

def peek_dataset(data_dir, dataset: str) -> dict:
    """Read only the label column of train.csv ONCE per dataset and return
    dict(task, n_train, minority). task=None if the CSV is absent/unreadable (the
    pair is then un-runnable and surfaced in reconciliation). `minority` is the
    smallest class count for classification (used for MLP extended-shot eligibility),
    None for regression."""
    csv = pe._csv_path(Path(data_dir), dataset, "train")
    if not csv.exists():
        return dict(task=None, n_train=None, minority=None)
    try:
        col = pd.read_csv(csv, usecols=[config.LABEL_COL])[config.LABEL_COL]
    except Exception:
        return dict(task=None, n_train=None, minority=None)
    task = config.detect_task_type(set(col.unique().tolist()))
    minority = None
    if task == "classification":
        vc = col.value_counts()
        minority = int(vc.min()) if len(vc) else 0
    return dict(task=task, n_train=int(len(col)), minority=minority)


def caches_present(cache_dir, dataset: str, source_key: str) -> bool:
    return (pe._cache_path(Path(cache_dir), dataset, source_key, "train").exists()
            and pe._cache_path(Path(cache_dir), dataset, source_key, "test").exists())


# ──────────────────────────────────────────────────────────────────────────────
# WORKER  (top-level + picklable for the spawn context; runs ONE pair)
# ──────────────────────────────────────────────────────────────────────────────

def _worker_init(threads_per_worker: int):
    """Run once per worker process: pin torch's thread budget to match the BLAS env
    so a worker never spawns more threads than its share."""
    try:
        import torch
        torch.set_num_threads(max(1, threads_per_worker))
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass  # can only be set once per process; ignore if already fixed
    except Exception:
        pass  # torch only needed for MLP cells; non-MLP runs don't require it


def run_pair(spec: dict) -> dict:
    """Execute every selected cell for one (dataset, source) pair. Loads embeddings
    ONCE, then loops cells on the in-memory arrays. Never raises: load- and cell-level
    failures are captured and returned so the pool keeps going."""
    t0 = time.perf_counter()
    dataset = spec["dataset"]; source = spec["source"]
    out_dir = spec["out_dir"]; cfg = spec["cfg"]
    n_train = spec["n_train"]; minority = spec["minority"]
    res = {"dataset": dataset, "source": source, "source_key": spec["source_key"],
           "written": 0, "skipped": 0, "failed": 0, "load_failed": False,
           "errors": [], "elapsed": 0.0}

    # Fast path: if every expected cell already exists, skip the pair WITHOUT loading.
    task_peek = spec["task_type"]
    if spec["skip_existing"] and task_peek is not None:
        exp = expected_paths_for_pair(cfg, out_dir, dataset, spec["source_key"],
                                      task_peek, n_train, minority)
        if exp and all(p.exists() for p in exp):
            res["skipped"] = len(exp)
            res["elapsed"] = time.perf_counter() - t0
            return res

    # Load the pair once.
    try:
        source_key, train, test, task_type = pe.load_dataset_source(
            spec["data_dir"], spec["cache_dir"], dataset, source)
    except Exception:
        res["load_failed"] = True
        res["errors"].append({"probe": "-", "sweep": "-", "seed": "-",
                              "stage": "LOAD", "error": traceback.format_exc()})
        res["elapsed"] = time.perf_counter() - t0
        return res

    if task_peek is not None and task_peek != task_type:
        # Peek (full CSV) disagreed with the loaded (valid-rows) task type — possible
        # only if drops removed a whole class. Authoritative = loaded; record a note.
        res["errors"].append({"probe": "-", "sweep": "-", "seed": "-", "stage": "WARN",
                              "error": f"peek task {task_peek} != loaded {task_type}"})

    # Run cells on the in-memory arrays. Eligibility (extended) uses the dataset-level
    # peek (n_train/minority); the loaded task_type is authoritative for enumeration.
    for desc in cells_for_pair(cfg, task_type, n_train, minority):
        out_path = desc_out_path(out_dir, desc, dataset, source_key)
        if spec["skip_existing"] and out_path.exists():
            res["skipped"] += 1
            continue
        try:
            pe.run_cell_prepared(
                desc.base_probe, dataset, source_key, train, test, task_type,
                out_dir=out_dir, sweep_value=desc.sweep_value, seed=desc.seed,
                device=spec["device"], skip_existing=False, **desc.variant_kwargs())
            res["written"] += 1
        except Exception:
            res["failed"] += 1
            res["errors"].append({"probe": desc.disk_probe, "sweep": desc.sweep_value,
                                  "seed": desc.seed, "stage": "CELL",
                                  "error": traceback.format_exc()})

    res["elapsed"] = time.perf_counter() - t0
    return res


# ──────────────────────────────────────────────────────────────────────────────
# PLANNING  (build the pair list + the full expected-cell universe)
# ──────────────────────────────────────────────────────────────────────────────

def build_plan(cfg, datasets, sources, data_dir, cache_dir, out_dir):
    """Return (pairs, absent, expected_total, unreadable). `pairs` are the runnable
    pairs (present caches); absent/unreadable pairs are surfaced for reconciliation.
    Task/size/minority are peeked once per dataset and carried so the worker can
    enumerate extended eligibility without re-reading the CSV."""
    dmeta = {}                       # dataset -> dict(task, n_train, minority)
    for d in datasets:
        dmeta[d] = peek_dataset(data_dir, d)

    pairs, absent, expected_total = [], [], 0
    for d in datasets:
        m = dmeta[d]
        task, n_rows, minority = m["task"], m["n_train"], m["minority"]
        for s in sources:
            source_key = pe.normalize_source(s)   # also rejects RANDOM defensively
            n_cells = len(expected_paths_for_pair(cfg, out_dir, d, source_key, task,
                                                  n_rows, minority))
            expected_total += n_cells
            present = caches_present(cache_dir, d, source_key)
            entry = {"dataset": d, "source": s, "source_key": source_key,
                     "task_type": task, "n_train": n_rows, "minority": minority,
                     "n_cells": n_cells, "present": present}
            (pairs if (present and task is not None) else absent).append(entry)

    # LPT: dispatch the heaviest pairs first (k-means cost grows with n_train) to
    # minimize makespan / avoid a long tail of huge jobs.
    pairs.sort(key=lambda e: (e["n_train"] or 0), reverse=True)
    unreadable = [d for d, m in dmeta.items() if m["task"] is None]
    return pairs, absent, expected_total, unreadable


# ──────────────────────────────────────────────────────────────────────────────
# RECONCILIATION  (expected-vs-disk; the audit that makes silent gaps impossible)
# ──────────────────────────────────────────────────────────────────────────────

def reconcile(cfg, datasets, sources, out_dir, data_dir):
    """Recompute the full expected .npz set for this run mode and diff against disk.
    Returns (n_expected, n_present, missing_paths)."""
    expected, missing = [], []
    for d in datasets:
        m = peek_dataset(data_dir, d)
        if m["task"] is None:
            continue
        for s in sources:
            sk = pe.normalize_source(s)
            for p in expected_paths_for_pair(cfg, out_dir, d, sk, m["task"],
                                             m["n_train"], m["minority"]):
                expected.append(p)
                if not p.exists():
                    missing.append(p)
    return len(expected), len(expected) - len(missing), missing


# ──────────────────────────────────────────────────────────────────────────────
# MANIFEST
# ──────────────────────────────────────────────────────────────────────────────

def config_snapshot(cfg=None):
    snap = {
        "embedding_sources": list(config.EMBEDDING_SOURCES),
        "probes": list(config.PROBES),
        "seeds": list(config.SEEDS),
        "k_sweep_primary": list(config.K_SWEEP_PRIMARY),
        "shot_sweep_classification": list(config.SHOT_SWEEP_CLASSIFICATION),
        "shot_sweep_regression": list(config.SHOT_SWEEP_REGRESSION),
        "ridge_lambda": config.RIDGE_LAMBDA,
        "kmeans_n_init": config.KMEANS_N_INIT,
        "kmeans_underfilled_threshold": config.KMEANS_UNDERFILLED_THRESHOLD,
        "mlp": {"hidden": config.MLP_HIDDEN_DIM, "epochs": config.MLP_N_EPOCHS,
                "lr": config.MLP_LR, "weight_decay": config.MLP_WEIGHT_DECAY},
        "bootstrap": {"B": config.BOOTSTRAP_B, "ci": config.BOOTSTRAP_CI,
                      "seed": config.BOOTSTRAP_SEED},
    }
    if cfg is not None:
        snap["run_mode"] = cfg.mode
        snap["mode_probes"] = list(cfg.probes)
        snap["ridge_lambdas"] = list(cfg.lambdas)
        snap["extended_k"] = list(cfg.extended_k)
        snap["extended_shots_clf"] = list(cfg.extended_shots_clf)
        snap["extended_shots_reg"] = list(cfg.extended_shots_reg)
    return snap


def write_manifest(out_dir, payload):
    mdir = Path(out_dir) / "_manifest"
    mdir.mkdir(parents=True, exist_ok=True)
    with open(mdir / "run_manifest.json", "w") as f:
        json.dump(payload, f, indent=2, default=str)
    return mdir / "run_manifest.json"


def write_errors(out_dir, error_rows):
    mdir = Path(out_dir) / "_manifest"
    mdir.mkdir(parents=True, exist_ok=True)
    path = mdir / "errors.csv"
    if error_rows:
        pd.DataFrame(error_rows).to_csv(path, index=False)
    return path


# ──────────────────────────────────────────────────────────────────────────────
# CLI / MAIN
# ──────────────────────────────────────────────────────────────────────────────

def build_argparser():
    p = argparse.ArgumentParser(
        description="Phase 3 orchestrator (+ isolated additive modes). Default "
                    "mode runs the validated 4-probe grid into predictions/.")
    p.add_argument("--data_dir", default=str(config.DATA_DIR))
    p.add_argument("--cache_dir", default=str(config.EMBEDDINGS_CACHE_DIR))
    p.add_argument("--out_dir", default=None,
                   help="Output tree. Default depends on mode: predictions/ (headline), "
                        "predictions_lambda/ , predictions_tanimoto/ , predictions_extended/ .")
    p.add_argument("--workers", type=int, default=1,
                   help="Parallel worker processes (manual). threads_per_worker = "
                        "cpus // workers, so no BLAS oversubscription.")
    p.add_argument("--cpus", type=int, default=None,
                   help="Total CPUs available to this run (set equal to SLURM "
                        "--cpus-per-task). Authoritative for threads_per_worker = "
                        "cpus // workers. If omitted, falls back to the process CPU "
                        "affinity (sched_getaffinity), then os.cpu_count(). Pass it "
                        "explicitly under a scheduler: os.cpu_count() reports the "
                        "node's physical cores, not your cgroup allocation.")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"],
                   help="MLP device. CPU recommended (k-means dominates; GPU only "
                        "touches the tiny MLP and would serialize CPU workers).")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip cells whose .npz already exists; skip finished pairs "
                        "without loading. Use to resume after interruption.")
    p.add_argument("--probes", nargs="+", default=None,
                   choices=list(config.PROBES),
                   help="Subset of probes (headline: default all four; --extended: "
                        "subset of {kmeans,mlp}). Not used by --ridge_lambda / "
                        "--knn_tanimoto (those fix the probe).")
    p.add_argument("--datasets", nargs="+", default=None,
                   help="Subset of dataset stems (default: all 73 from config).")
    p.add_argument("--sources", nargs="+", default=None,
                   help="Subset of sources (default: 11 embedding sources; RANDOM "
                        "is never allowed; --knn_tanimoto forces ECFP only).")
    # ---- isolated additive modes (mutually exclusive; separate trees) ----
    p.add_argument("--ridge_lambda", nargs="+", type=float, default=None,
                   help="SUPPLEMENTARY: ridge λ-sensitivity. Re-fit ridge at each given "
                        "L2 penalty across all sources into predictions_lambda/.")
    p.add_argument("--knn_tanimoto", action="store_true",
                   help="SUPPLEMENTARY: Tanimoto-kernel kNN on the ECFP source into "
                        "predictions_tanimoto/.")
    p.add_argument("--extended", action="store_true",
                   help="SUPPLEMENTARY: extended large-subset sweeps — k-means k>32 and "
                        "MLP shots>ceiling (per-dataset eligibility) into predictions_extended/.")
    p.add_argument("--mlp_full", action="store_true",
                   help="MLP trained on the FULL training set (no shot budget), all "
                        "sources, into predictions_mlpfull/. Becomes the headline MLP "
                        "point in Phase B; the few-shot MLP grid is unchanged.")
    p.add_argument("--dry_run", action="store_true",
                   help="Enumerate + count + write plan manifest; run nothing.")
    p.add_argument("--verify", action="store_true",
                   help="Reconcile expected-vs-disk only; run nothing.")
    return p


def resolve_mode(args):
    """Resolve the (mutually exclusive) run mode into (datasets, sources, RunCfg,
    out_dir). The headline mode reproduces the validated grid exactly; each non-headline
    mode fixes its probe(s)/source(s) and routes to an isolated tree."""
    on = [name for name, v in (("extended", args.extended),
                               ("lambda", args.ridge_lambda is not None),
                               ("tanimoto", args.knn_tanimoto),
                               ("mlpfull", args.mlp_full)) if v]
    if len(on) > 1:
        raise SystemExit(f"Non-headline modes are mutually exclusive; got {on}.")
    mode = on[0] if on else "headline"

    datasets = args.datasets if args.datasets else sorted(config.DATASET_CATEGORY)
    lambdas = ()

    if mode == "headline":
        probes = tuple(args.probes) if args.probes else tuple(config.PROBES)
        sources = args.sources if args.sources else list(config.EMBEDDING_SOURCES)
    elif mode == "lambda":
        if args.probes:
            raise SystemExit("--probes is not used with --ridge_lambda (ridge only).")
        probes = ("ridge",)
        sources = args.sources if args.sources else list(config.EMBEDDING_SOURCES)
        lambdas = tuple(float(L) for L in args.ridge_lambda)
        if any(L <= 0 for L in lambdas):
            raise SystemExit("ridge λ must be positive.")
    elif mode == "tanimoto":
        if args.probes:
            raise SystemExit("--probes is not used with --knn_tanimoto (knn only).")
        probes = ("knn",)
        if args.sources and (set(args.sources) - {config.ECFP_SOURCE, config.ECFP_KEY}):
            raise SystemExit("--knn_tanimoto runs on the ECFP source only.")
        sources = [config.ECFP_SOURCE]
    elif mode == "extended":
        req = tuple(args.probes) if args.probes else EXTENDED_PROBES
        probes = tuple(p for p in req if p in EXTENDED_PROBES)
        if not probes:
            raise SystemExit(f"--extended supports only {EXTENDED_PROBES}.")
        sources = args.sources if args.sources else list(config.EMBEDDING_SOURCES)
    elif mode == "mlpfull":
        if args.probes:
            raise SystemExit("--probes is not used with --mlp_full (mlp only).")
        probes = ("mlp",)
        sources = args.sources if args.sources else list(config.EMBEDDING_SOURCES)
    else:
        raise SystemExit(f"unknown mode {mode!r}")

    for s in sources:                               # defensive RANDOM rejection
        if s in (config.RANDOM_SOURCE, config.RANDOM_KEY):
            raise SystemExit("RANDOM is not a runnable source (injected in Phase 4).")

    out_dir = args.out_dir if args.out_dir is not None else MODE_TREE[mode]
    cfg = RunCfg(mode=mode, probes=probes, lambdas=lambdas,
                 extended_k=EXTENDED_K if mode == "extended" else (),
                 extended_shots_clf=EXTENDED_SHOTS_CLF if mode == "extended" else (),
                 extended_shots_reg=EXTENDED_SHOTS_REG if mode == "extended" else ())
    return datasets, sources, cfg, out_dir


def main():
    args = build_argparser().parse_args()
    datasets, sources, cfg, out_dir = resolve_mode(args)

    # ---- verify-only ----
    if args.verify:
        n_exp, n_pres, missing = reconcile(cfg, datasets, sources, out_dir, args.data_dir)
        print(f"[verify] mode={cfg.mode} out_dir={out_dir} "
              f"expected={n_exp} present={n_pres} missing={len(missing)}")
        for m in missing[:25]:
            print("   MISSING", m)
        if len(missing) > 25:
            print(f"   ... and {len(missing)-25} more")
        sys.exit(0 if not missing else 1)

    # ---- plan ----
    t_start = time.perf_counter()
    pairs, absent, expected_total, unreadable = build_plan(
        cfg, datasets, sources, args.data_dir, args.cache_dir, out_dir)
    # CPU budget for thread pinning. Priority: explicit --cpus (authoritative under a
    # scheduler) > process CPU affinity (respects cpuset cgroups) > os.cpu_count()
    # (node physical cores; ignores cgroup allocation, so a bare fallback under SLURM
    # over-counts and oversubscribes). Outputs are thread-count independent; this only
    # affects speed.
    if args.cpus is not None:
        if args.cpus < 1:
            raise SystemExit("--cpus must be >= 1.")
        cpu = args.cpus
        cpu_source = "arg"
    elif hasattr(os, "sched_getaffinity"):
        cpu = len(os.sched_getaffinity(0)) or 1
        cpu_source = "affinity"
    else:
        cpu = os.cpu_count() or 1
        cpu_source = "cpu_count"
    threads_per_worker = max(1, cpu // max(1, args.workers))

    plan = {
        "phase": "3-orchestrator",
        "run_mode": cfg.mode, "out_dir": out_dir,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(), "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": cpu, "cpu_source": cpu_source, "workers": args.workers,
        "threads_per_worker": threads_per_worker, "device": args.device,
        "skip_existing": args.skip_existing,
        "n_datasets": len(datasets), "n_sources": len(sources),
        "probes": list(cfg.probes),
        "n_pairs_runnable": len(pairs), "n_pairs_absent": len(absent),
        "expected_cells_total": expected_total,
        "absent_pairs": [(e["dataset"], e["source"]) for e in absent],
        "unreadable_datasets": unreadable,
        "config": config_snapshot(cfg),
    }
    write_manifest(out_dir, plan)

    print(f"[plan] mode={cfg.mode} out_dir={out_dir} datasets={len(datasets)} "
          f"sources={len(sources)} probes={list(cfg.probes)}")
    print(f"[plan] runnable pairs={len(pairs)}  absent pairs={len(absent)}  "
          f"expected cells={expected_total}")
    print(f"[plan] cpu={cpu}({cpu_source}) workers={args.workers} threads/worker={threads_per_worker} "
          f"device={args.device} skip_existing={args.skip_existing}")
    if unreadable:
        print(f"[plan] WARNING: {len(unreadable)} dataset(s) have no readable "
              f"train.csv (contribute 0 cells): {unreadable[:8]}")
    if absent:
        print(f"[plan] WARNING: {len(absent)} pairs have no caches (will be missing). "
              f"e.g. {[(e['dataset'], e['source']) for e in absent[:5]]}")
    if args.dry_run:
        print("[dry_run] no compute performed; plan manifest written.")
        sys.exit(0)

    # ---- pin BLAS threads for spawned children, then dispatch ----
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = str(threads_per_worker)

    specs = [{"dataset": e["dataset"], "source": e["source"], "source_key": e["source_key"],
              "task_type": e["task_type"], "n_train": e["n_train"], "minority": e["minority"],
              "data_dir": args.data_dir, "cache_dir": args.cache_dir, "out_dir": out_dir,
              "cfg": cfg, "device": args.device, "skip_existing": args.skip_existing}
             for e in pairs]

    results = []
    n = len(specs)
    if args.workers == 1:
        for i, spec in enumerate(specs, 1):
            r = run_pair(spec); results.append(r)
            print(f"[{i}/{n}] {r['dataset']}/{r['source']}  "
                  f"w={r['written']} s={r['skipped']} f={r['failed']} "
                  f"{'LOADFAIL ' if r['load_failed'] else ''}({r['elapsed']:.1f}s)")
    else:
        ctx = get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx,
                                 initializer=_worker_init,
                                 initargs=(threads_per_worker,)) as ex:
            futs = {ex.submit(run_pair, spec): spec for spec in specs}
            for i, fut in enumerate(as_completed(futs), 1):
                r = fut.result(); results.append(r)
                print(f"[{i}/{n}] {r['dataset']}/{r['source']}  "
                      f"w={r['written']} s={r['skipped']} f={r['failed']} "
                      f"{'LOADFAIL ' if r['load_failed'] else ''}({r['elapsed']:.1f}s)")

    # ---- aggregate, log errors, reconcile ----
    tot_written = sum(r["written"] for r in results)
    tot_skipped = sum(r["skipped"] for r in results)
    tot_failed = sum(r["failed"] for r in results)
    n_loadfail = sum(1 for r in results if r["load_failed"])
    error_rows = []
    for r in results:
        for e in r["errors"]:
            error_rows.append({"dataset": r["dataset"], "source": r["source"], **e})
    err_path = write_errors(out_dir, error_rows)

    n_exp, n_pres, missing = reconcile(cfg, datasets, sources, out_dir, args.data_dir)

    summary = dict(plan)
    summary.update({
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": round(time.perf_counter() - t_start, 1),
        "written": tot_written, "skipped": tot_skipped, "failed_cells": tot_failed,
        "load_failed_pairs": n_loadfail, "n_errors_logged": len(error_rows),
        "reconcile_expected": n_exp, "reconcile_present": n_pres,
        "reconcile_missing": len(missing),
    })
    write_manifest(out_dir, summary)

    print("=" * 70)
    print(f"written={tot_written} skipped={tot_skipped} failed_cells={tot_failed} "
          f"load_failed_pairs={n_loadfail}")
    print(f"reconcile: expected={n_exp} present={n_pres} missing={len(missing)}")
    print(f"wall={summary['wall_seconds']}s  manifest+errors in {out_dir}/_manifest/")
    if error_rows:
        print(f"errors logged to {err_path}")

    # Exit non-zero if anything is incomplete — silent gaps must never pass.
    sys.exit(0 if (not missing and tot_failed == 0 and n_loadfail == 0) else 1)


if __name__ == "__main__":
    main()