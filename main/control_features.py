#!/usr/bin/env python3
"""
control_features.py - reviewer point 3, Step 1: cache the control feature sources.
(v2: adds --workers, per-unit progress flushing, an incremental summary and a watchdog.)

Writes RDKit-derived feature vectors for every train+test molecule of every dataset into
the EXACT cache schema used by the neural extractors and by ecfp_embeddings.py, so the new
sources can later flow through the four probes unchanged:

    {out_cache_dir}/{dataset}/{source_key}/{split}.pt
        {'embeddings':    torch.Tensor (N_valid, D) float32,
         'valid_indices': list[int]   # ascending raw-CSV row indices kept
         'n_total':       int}        # total rows in the split CSV (pre-drop)

SOURCES (keys; decisions of 2026-11-10)
    DESC6       6 RDKit descriptors, in this order:
                  MolWt, HeavyAtomCount, MolLogP (Wildman-Crippen logP; NOT BioByte cLogP),
                  rdMolDescriptors.CalcTPSA, CalcNumHBD, CalcNumHBA
    RDKITDESC   every 2D descriptor the INSTALLED RDKit exposes (Descriptors._descList /
                descList), no filtering. The name list + order are frozen in a manifest;
                a later run with a different list or RDKit version hard-fails (never mixes).
    MORGANC_R1  Morgan COUNT fingerprint, radius 1, 2048 folded dims
    MORGANC_R2  Morgan COUNT fingerprint, radius 2, 2048 folded dims
    MORGANC_R3  Morgan COUNT fingerprint, radius 3, 2048 folded dims

NEVER OVERWRITES ANYTHING
    * Writes only inside --out_cache_dir (default embeddings_cache_controls). It refuses to
      run if that directory equals, contains, or is inside --cache_dir, --data_dir, or the
      config defaults (data/, embeddings_cache/). data_dir and cache_dir are read-only.
    * A cache file that already exists is NEVER touched: it is reported as status 'exists'
      and skipped (no overwrite flag exists).
    * New files are written to a uniquely named temp file, verified by reloading it exactly
      as probe_engine.load_split will, and only then published with os.link, which fails if
      the destination exists. (If hard links are unsupported by the filesystem, a guarded
      rename is used after an existence check; a tiny race window is possible only there.)
    * Summary / manifest files carry a UTC microsecond timestamp and are created in
      exclusive mode ('x').

PARALLELISM (--workers N, default 1)
    Unit of work = one (dataset, split). Units are dispatched heaviest-first. Workers are
    separate spawned processes with ONE private pipe each (no shared queue/lock), so killing
    or losing one worker cannot block the others. Each worker preloads embedding_utils.py and builds the
    sources before reporting ready. BLAS/OpenMP threads are pinned to 1 per worker.
    Output is independent of the worker count (every source/dataset/split file is computed
    by the same code on the same input).

NOT GETTING STUCK / OUTPUT FLUSHING
    * Every finished unit prints one progress line with flush=True; stdout is line-buffered
      and PYTHONUNBUFFERED=1 is set for the workers.
    * The summary CSV is written INCREMENTALLY: opened at the start, one flush + fsync after
      every unit. A killed or hung run keeps everything finished so far.
    * With >1 worker (or --unit_timeout > 0) a supervisor prints a heartbeat every
      --heartbeat seconds listing running units and their elapsed time.
    * --unit_timeout SEC (default 0 = off): a worker whose unit exceeds SEC seconds is
      terminated, the unit is recorded as error 'timeout...', and a replacement worker is
      started. A worker that crashes is handled the same way ('worker died (exitcode=...)').
    * Every run is RESUMABLE: re-running skips existing cache files ('exists'), so a failed
      or timed-out unit is retried on the next run without touching finished work.
    * Limits: with --workers 1 and --unit_timeout 0 the run is in-process, so a hang inside
      RDKit cannot be interrupted (progress lines still flush); use --unit_timeout to get the
      watchdog (it runs one worker process).

DROP RULES (per source, per molecule; recorded, never imputed)
    empty/non-string SMILES, RDKit parse failure, a descriptor/fingerprint exception, any
    non-finite value, or a value that overflows when cast to float32. Each source carries
    its own valid_indices (drop sets need not match across sources).

OUTPUTS
    {out}/{dataset}/{source}/{split}.pt
    {out}/_manifest/features_{source}.json        frozen feature spec (names, params, RDKit version)
    {out}/_manifest/run_{UTC}_summary.csv         one row per dataset x split x source (incremental)
    {out}/_manifest/run_{UTC}_manifest.json       args, versions, counts, status totals, aborted flag
                                                  (written at the end; absent if the process was killed)

CHECKS
    * n_total must equal the split CSV length AND any sibling cache's n_total in --cache_dir
      (hard fail for that dataset/split on drift).
    * MORGANC_R2 is compared with the existing ECFP cache (read-only): (count > 0) should
      equal the ECFP bit on molecules valid in both. Mismatches are REPORTED, not corrected.
    * Startup: asserts every RDKit function exists and runs a smoke molecule through every source.

USAGE
    python control_features.py --self_test
    python control_features.py --dry_run
    python control_features.py --workers 8 --unit_timeout 3600 --heartbeat 60
    python control_features.py --data_dir data --cache_dir embeddings_cache \\
        --out_cache_dir embeddings_cache_controls --workers 8
    python control_features.py --sources DESC6 RDKITDESC --datasets bbb_cns logp

EXIT CODE  0 = every dataset/split processed without error; 1 = any error (see summary CSV).

REQUIRES  rdkit, torch, numpy, pandas, and embedding_utils.py importable (its MolecularDataset is reused
          so row order / n_total come from the same loader as the neural extractor).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import os
import platform
import sys
import tempfile
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone
from multiprocessing import get_context
from multiprocessing.connection import wait as mp_wait
from pathlib import Path

import numpy as np
import torch

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

import config

RDLogger.DisableLog("rdApp.*")

SPLITS = ("train", "test")
SOURCE_KEYS = ("DESC6", "RDKITDESC", "MORGANC_R1", "MORGANC_R2", "MORGANC_R3")
MORGAN_RADII = {"MORGANC_R1": 1, "MORGANC_R2": 2, "MORGANC_R3": 3}
FP_SIZE = 2048                      # decision 5; equals config.ECFP_N_BITS (checked below)
DEFAULT_OUT = "embeddings_cache_controls"
SMOKE_SMILES = "CC(=O)Oc1ccccc1C(=O)O"   # aspirin
READY_TIMEOUT_S = 900.0             # a worker must finish importing + building sources by then

SUMMARY_FIELDS = ["dataset", "split", "source", "status", "n_total", "n_valid", "n_dropped",
                  "drop_reasons", "dropped_indices", "neural_check", "ecfp_check",
                  "ecfp_n_compared", "ecfp_n_mismatch", "error"]

if FP_SIZE != config.ECFP_N_BITS:
    raise SystemExit(f"FP_SIZE {FP_SIZE} != config.ECFP_N_BITS {config.ECFP_N_BITS}")
_RESERVED = set(config.MODEL_KEYS) | {config.ECFP_KEY, config.RANDOM_KEY}
if not set(SOURCE_KEYS).isdisjoint(_RESERVED):
    raise SystemExit("a control source key collides with an existing source key")


# ----------------------------------------------------------------------------
# SAFETY HELPERS (no overwrite)
# ----------------------------------------------------------------------------

def _is_rel(a: Path, b: Path) -> bool:
    try:
        a.relative_to(b)
        return True
    except ValueError:
        return False


def check_output_tree(out_cache: Path, cache_dir: Path, data_dir: Path) -> None:
    """Refuse to run if the output tree could touch any existing data tree."""
    o = out_cache.resolve()
    others = {
        "--cache_dir": cache_dir.resolve(),
        "--data_dir": data_dir.resolve(),
        "config.EMBEDDINGS_CACHE_DIR": Path(config.EMBEDDINGS_CACHE_DIR).resolve(),
        "config.DATA_DIR": Path(config.DATA_DIR).resolve(),
    }
    for name, p in others.items():
        if o == p or _is_rel(o, p) or _is_rel(p, o):
            raise SystemExit(f"output dir {o} equals/contains/is inside {name} ({p}); "
                             f"refusing to run (existing data must never be touched)")


def assert_under(path: Path, root: Path) -> None:
    if not _is_rel(path.resolve(), root.resolve()):
        raise AssertionError(f"write path {path} is outside the output tree {root}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(root: Path) -> dict:
    """{relative path: sha256} for every file under root (empty if root is absent)."""
    root = Path(root)
    if not root.exists():
        return {}
    return {str(p.relative_to(root)): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()}


# ----------------------------------------------------------------------------
# FEATURE SOURCES
# ----------------------------------------------------------------------------

class Drop(Exception):
    """A molecule that cannot be featurised for one source; .reason is recorded."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class DescSource:
    def __init__(self, key: str, funcs: list, extra: dict):
        self.key = key
        self.funcs = funcs
        self.names = [n for n, _ in funcs]
        self.dim = len(funcs)
        self.extra = extra

    def spec(self) -> dict:
        return {"key": self.key, "kind": "rdkit_descriptors", "dim": self.dim,
                "names": list(self.names), "rdkit_version": rdBase.rdkitVersion, **self.extra}

    def featurise(self, mol) -> np.ndarray:
        vals = np.empty(self.dim, dtype=np.float64)
        for i, (name, fn) in enumerate(self.funcs):
            try:
                v = fn(mol)
            except Exception as e:
                raise Drop(f"exception:{name}:{type(e).__name__}")
            try:
                vals[i] = float(v)
            except Exception:
                raise Drop(f"nonnumeric:{name}")
        bad = ~np.isfinite(vals)
        if bad.any():
            raise Drop(f"nonfinite:{self.names[int(np.argmax(bad))]}")
        with np.errstate(over="ignore", invalid="ignore"):
            v32 = vals.astype(np.float32)
        bad32 = ~np.isfinite(v32)
        if bad32.any():
            raise Drop(f"float32_overflow:{self.names[int(np.argmax(bad32))]}")
        return v32


class MorganCountSource:
    def __init__(self, key: str, radius: int, nbits: int):
        self.key = key
        self.radius = radius
        self.dim = nbits
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)
        if not hasattr(self.gen, "GetCountFingerprintAsNumPy"):
            raise SystemExit("this RDKit Morgan generator has no GetCountFingerprintAsNumPy")

    def spec(self) -> dict:
        return {"key": self.key, "kind": "morgan_count", "dim": self.dim, "radius": self.radius,
                "fpSize": self.dim, "call": "GetMorganGenerator(radius, fpSize).GetCountFingerprintAsNumPy",
                "rdkit_version": rdBase.rdkitVersion}

    def featurise(self, mol) -> np.ndarray:
        try:
            arr = self.gen.GetCountFingerprintAsNumPy(mol)
        except Exception as e:
            raise Drop(f"exception:{type(e).__name__}")
        v32 = np.asarray(arr, dtype=np.float32)
        if v32.shape != (self.dim,) or not np.isfinite(v32).all() or (v32 < 0).any():
            raise Drop("invalid_count_vector")
        return v32


def get_desc_list():
    for attr in ("_descList", "descList"):
        lst = getattr(Descriptors, attr, None)
        if lst:
            lst = list(lst)
            if all(isinstance(t, tuple) and len(t) == 2 and isinstance(t[0], str) and callable(t[1])
                   for t in lst):
                names = [t[0] for t in lst]
                if len(set(names)) != len(names):
                    raise SystemExit("duplicate descriptor names in the RDKit descriptor list")
                return attr, lst
    raise SystemExit("could not find a usable RDKit descriptor list (Descriptors._descList/descList)")


def desc6_funcs():
    spec = [("MolWt", Descriptors, "MolWt"),
            ("HeavyAtomCount", Descriptors, "HeavyAtomCount"),
            ("MolLogP", Descriptors, "MolLogP"),
            ("TPSA", rdMolDescriptors, "CalcTPSA"),
            ("NumHBD", rdMolDescriptors, "CalcNumHBD"),
            ("NumHBA", rdMolDescriptors, "CalcNumHBA")]
    funcs, described = [], []
    for name, mod, attr in spec:
        fn = getattr(mod, attr, None)
        if not callable(fn):
            raise SystemExit(f"RDKit function {mod.__name__}.{attr} not found")
        funcs.append((name, fn))
        described.append(f"{mod.__name__}.{attr}")
    return funcs, described


def build_sources(keys) -> list:
    """Instantiate the requested sources and smoke-test each on one molecule."""
    sources = []
    for k in keys:
        if k == "DESC6":
            funcs, described = desc6_funcs()
            sources.append(DescSource(k, funcs, {"functions": described}))
        elif k == "RDKITDESC":
            attr, lst = get_desc_list()
            sources.append(DescSource(k, lst, {"descriptor_list_attr": f"Descriptors.{attr}"}))
        elif k in MORGAN_RADII:
            sources.append(MorganCountSource(k, MORGAN_RADII[k], FP_SIZE))
        else:
            raise SystemExit(f"unknown source key {k!r}; valid: {list(SOURCE_KEYS)}")
    mol = Chem.MolFromSmiles(SMOKE_SMILES)
    if mol is None:
        raise SystemExit("smoke molecule failed to parse")
    for s in sources:
        try:
            v = s.featurise(mol)
        except Drop as d:
            raise SystemExit(f"smoke test failed for {s.key}: {d.reason}")
        if v.shape != (s.dim,) or v.dtype != np.float32 or not np.isfinite(v).all():
            raise SystemExit(f"smoke test produced an invalid vector for {s.key}")
    return sources


def sync_feature_manifest(out_cache: Path, src, write: bool) -> None:
    """Freeze each source's feature spec; hard-fail if an existing spec differs."""
    path = out_cache / "_manifest" / f"features_{src.key}.json"
    spec = json.loads(json.dumps(src.spec()))        # normalise to JSON-native types
    if path.exists():
        with open(path) as f:
            prev = json.load(f)
        if prev != spec:
            raise SystemExit(f"{path} exists with a DIFFERENT feature spec (RDKit version, "
                             f"descriptor list or parameters changed). Refusing to mix caches.")
        return
    if not write:
        return
    assert_under(path, out_cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        json.dump(spec, f, indent=2)


# ----------------------------------------------------------------------------
# CACHE WRITE (verified, never overwrites)
# ----------------------------------------------------------------------------

def assert_cell_valid(emb: np.ndarray, valid: list, n_total: int, dim: int) -> None:
    assert emb.dtype == np.float32, f"dtype {emb.dtype}"
    assert emb.ndim == 2 and emb.shape == (len(valid), dim), f"shape {emb.shape}"
    assert np.isfinite(emb).all(), "non-finite values"
    assert all(b > a for a, b in zip(valid, valid[1:])), "valid_indices not strictly ascending"
    assert valid[0] >= 0 and valid[-1] < n_total, "valid_indices out of range"


def verify_cache_file(path: Path, emb: np.ndarray, valid: list, n_total: int, dim: int) -> None:
    c = torch.load(path, map_location="cpu", weights_only=True)
    assert set(c.keys()) == {"embeddings", "valid_indices", "n_total"}, "key set drift"
    assert isinstance(c["n_total"], int) and c["n_total"] == n_total, "n_total"
    assert all(isinstance(i, int) for i in c["valid_indices"]), "valid_indices not python ints"
    assert c["valid_indices"] == valid, "valid_indices mismatch"
    assert c["embeddings"].dtype == torch.float32, "embeddings dtype"
    assert tuple(c["embeddings"].shape) == (len(valid), dim), "embeddings shape"
    assert torch.equal(c["embeddings"], torch.from_numpy(emb)), "embeddings round-trip mismatch"


def save_no_overwrite(payload: dict, final: Path, verify) -> None:
    """Write to a temp file, verify it, then publish WITHOUT ever replacing an existing file."""
    final = Path(final)
    if final.exists():
        raise FileExistsError(f"refusing to overwrite existing file: {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.parent / f"{final.name}.tmp{os.getpid()}_{uuid.uuid4().hex[:8]}"
    try:
        with open(tmp, "xb") as f:
            torch.save(payload, f)
        verify(tmp)
        try:
            os.link(tmp, final)                 # fails if `final` exists: never overwrites
        except FileExistsError:
            raise FileExistsError(f"refusing to overwrite existing file: {final}")
        except OSError:                         # hard links unsupported on this filesystem
            if final.exists():
                raise FileExistsError(f"refusing to overwrite existing file: {final}")
            os.rename(tmp, final)
    finally:
        if tmp.exists():
            os.unlink(tmp)
    verify(final)


def write_cache(final: Path, out_cache: Path, emb: np.ndarray, valid: list,
                n_total: int, dim: int) -> None:
    assert_under(final, out_cache)
    payload = {"embeddings": torch.from_numpy(emb),
               "valid_indices": [int(i) for i in valid],
               "n_total": int(n_total)}
    save_no_overwrite(payload, final, lambda p: verify_cache_file(p, emb, valid, n_total, dim))


# ----------------------------------------------------------------------------
# CHECKS AGAINST THE EXISTING (READ-ONLY) CACHE TREE
# ----------------------------------------------------------------------------

def sibling_check(cache_dir: Path, dataset: str, split: str, n_total: int) -> str:
    ds_dir = cache_dir / dataset
    if not ds_dir.is_dir():
        return "none_present"
    for sd in sorted(ds_dir.iterdir()):
        if not sd.is_dir():
            continue
        f = sd / f"{split}.pt"
        if f.exists():
            c = torch.load(f, map_location="cpu", weights_only=True)
            n = int(c["n_total"])
            if n != n_total:
                raise AssertionError(f"n_total drift {dataset}/{split}: new={n_total} vs {sd.name}={n}")
            return f"{sd.name}:{n}"
    return "none_present"


def ecfp_consistency(cache_dir: Path, dataset: str, split: str, emb: np.ndarray, valid: list):
    """(status, n_compared, n_mismatch): (count > 0) vs existing ECFP bits on common rows."""
    p = cache_dir / dataset / config.ECFP_KEY / f"{split}.pt"
    if not p.exists():
        return "no_ecfp_cache", 0, 0
    c = torch.load(p, map_location="cpu", weights_only=True)
    e_vi = np.asarray(c["valid_indices"], dtype=np.int64)
    e_emb = c["embeddings"].numpy()
    n_vi = np.asarray(valid, dtype=np.int64)
    if e_emb.shape[1] != emb.shape[1]:
        return "dim_mismatch", 0, 0
    common = np.intersect1d(n_vi, e_vi)
    if common.size == 0:
        return "no_common_rows", 0, 0
    a = emb[np.searchsorted(n_vi, common)] > 0
    b = e_emb[np.searchsorted(e_vi, common)] > 0.5
    mism = int((a != b).any(axis=1).sum())
    return ("ok" if mism == 0 else "MISMATCH"), int(common.size), mism


# ----------------------------------------------------------------------------
# PER-SPLIT PROCESSING
# ----------------------------------------------------------------------------

def parse_all(sequences: list):
    mols, reasons = [], {}
    for i, smi in enumerate(sequences):
        if not isinstance(smi, str) or smi.strip() == "":
            mols.append(None)
            reasons[i] = "empty_or_nonstring"
            continue
        try:
            m = Chem.MolFromSmiles(smi)
        except Exception as e:
            m = None
            reasons[i] = f"parse_exception:{type(e).__name__}"
        if m is None:
            reasons.setdefault(i, "unparseable")
        mols.append(m)
    return mols, reasons


def featurise_all(src, mols: list, parse_reasons: dict, n_total: int, dim: int):
    rows, valid, drops = [], [], []
    for i, mol in enumerate(mols):
        if mol is None:
            drops.append((i, parse_reasons[i]))
            continue
        try:
            rows.append(src.featurise(mol))
            valid.append(int(i))
        except Drop as d:
            drops.append((i, d.reason))
        except Exception as e:
            drops.append((i, f"exception:{type(e).__name__}"))
    if rows:
        emb = np.ascontiguousarray(np.vstack(rows), dtype=np.float32)
    else:
        emb = np.zeros((0, dim), dtype=np.float32)
    return emb, valid, drops


def _row(dataset, split, source, status, **kw) -> dict:
    r = {k: "" for k in SUMMARY_FIELDS}
    r.update(dataset=dataset, split=split, source=source, status=status)
    r.update(kw)
    return r


def process_split(dataset, split, sources, data_dir, cache_dir, out_cache) -> list:
    from embedding_utils import MolecularDataset        # lazy: heavy import (torch/transformers)
    ds = MolecularDataset(str(Path(data_dir) / dataset), split=split)
    sequences = ds.get_sequences()
    n_total = int(len(sequences))
    neural_check = sibling_check(cache_dir, dataset, split, n_total)

    out_rows, todo = [], []
    for src in sources:
        final = out_cache / dataset / src.key / f"{split}.pt"
        if final.exists():
            out_rows.append(_row(dataset, split, src.key, "exists", n_total=n_total,
                                 neural_check=neural_check))
        else:
            todo.append((src, final))
    if not todo:
        return out_rows

    mols, parse_reasons = parse_all(sequences)
    for src, final in todo:
        emb, valid, drops = featurise_all(src, mols, parse_reasons, n_total, src.dim)
        reasons = Counter(r for _, r in drops)
        common = dict(n_total=n_total, n_valid=len(valid), n_dropped=len(drops),
                      drop_reasons=";".join(f"{k}={v}" for k, v in sorted(reasons.items())),
                      dropped_indices=";".join(str(i) for i, _ in drops),
                      neural_check=neural_check)
        if not valid:
            out_rows.append(_row(dataset, split, src.key, "error", error="0 valid molecules; not written",
                                 **common))
            continue
        assert_cell_valid(emb, valid, n_total, src.dim)
        extra = {}
        if src.key == "MORGANC_R2":
            st, nc, nm = ecfp_consistency(cache_dir, dataset, split, emb, valid)
            extra = dict(ecfp_check=st, ecfp_n_compared=nc, ecfp_n_mismatch=nm)
        write_cache(final, out_cache, emb, valid, n_total, src.dim)
        row = _row(dataset, split, src.key, "ok", **common, **extra)
        row["_reasons"] = dict(reasons)
        out_rows.append(row)
    return out_rows


def execute_unit(unit, sources, data_dir, cache_dir, out_cache) -> list:
    """Run one (dataset, split) unit. Shared by the in-process path and the workers."""
    dataset, split = unit
    hook = os.environ.get("CONTROL_FEATURES_TEST_SLEEP")     # self-test hook for the watchdog
    if hook:
        name, _, secs = hook.partition(":")
        if name == dataset:
            time.sleep(float(secs))
    with contextlib.redirect_stdout(io.StringIO()):          # silence MolecularDataset prints
        return process_split(dataset, split, sources, Path(data_dir), Path(cache_dir), Path(out_cache))


# ----------------------------------------------------------------------------
# WORKERS + SUPERVISOR  (one private pipe per worker; no shared queue/lock)
# ----------------------------------------------------------------------------

def _worker_main(conn, source_keys, data_dir, cache_dir, out_cache) -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    try:
        torch.set_num_threads(1)
    except Exception:
        pass
    try:
        from embedding_utils import MolecularDataset  # noqa: F401  (preload so unit timing excludes the import)
        sources = build_sources(list(source_keys))
    except BaseException:
        try:
            conn.send(("fatal", traceback.format_exc()))
        finally:
            conn.close()
        return
    conn.send(("ready", None))
    while True:
        try:
            unit = conn.recv()
        except EOFError:
            break
        if unit is None:
            break
        try:
            rows = execute_unit(unit, sources, data_dir, cache_dir, out_cache)
            conn.send(("done", rows))
        except Exception:
            conn.send(("fail", traceback.format_exc().strip().splitlines()[-1]))
    conn.close()


class _W:
    def __init__(self, wid, proc, conn):
        self.wid = wid
        self.proc = proc
        self.conn = conn
        self.ready = False
        self.unit = None
        self.t_unit = 0.0
        self.t_spawn = time.perf_counter()


class Supervisor:
    """Dispatches units to worker processes, enforces --unit_timeout, replaces dead workers,
    and calls on_result(unit, rows, elapsed) in the parent for every unit exactly once."""

    def __init__(self, units, n_workers, source_keys, data_dir, cache_dir, out_cache,
                 unit_timeout, heartbeat, on_result, log):
        self.pending = list(units)
        self.total = len(units)
        self.remaining = len(units)
        self.n_workers = max(1, min(int(n_workers), len(units)))
        self.source_keys = tuple(source_keys)
        self.data_dir, self.cache_dir, self.out_cache = str(data_dir), str(cache_dir), str(out_cache)
        self.unit_timeout = float(unit_timeout)
        self.heartbeat = float(heartbeat)
        self.on_result = on_result
        self.log = log
        self.ctx = get_context("spawn")
        self.workers = {}
        self.next_wid = 0

    # -- lifecycle -----------------------------------------------------------
    def spawn(self) -> None:
        parent, child = self.ctx.Pipe(duplex=True)
        wid = self.next_wid
        self.next_wid += 1
        p = self.ctx.Process(target=_worker_main, daemon=True,
                             args=(child, self.source_keys, self.data_dir, self.cache_dir, self.out_cache))
        p.start()
        child.close()                                   # parent keeps only its end (EOF detection)
        self.workers[wid] = _W(wid, p, parent)

    def _finish(self, w, rows) -> None:
        unit, el = w.unit, time.perf_counter() - w.t_unit
        w.unit = None
        self.remaining -= 1
        self.on_result(unit, rows, el)

    def _drop_worker(self, w, reason: str) -> None:
        """The worker is dead or must be killed: reap it, account for its unit, replace it."""
        try:
            if w.proc.is_alive():
                w.proc.terminate()
            w.proc.join(timeout=10)
            if w.proc.is_alive():
                w.proc.kill()
                w.proc.join(timeout=10)
        finally:
            try:
                w.conn.close()
            except Exception:
                pass
        self.workers.pop(w.wid, None)
        if not w.ready:
            raise RuntimeError(f"worker {w.wid} failed before becoming ready ({reason}; "
                               f"exitcode={w.proc.exitcode})")
        if w.unit is not None:
            self._finish(w, [_row(w.unit[0], w.unit[1], "ALL", "error", error=reason)])
        if self.pending and len(self.workers) < self.n_workers:
            self.spawn()

    # -- main loop -------------------------------------------------------------
    def _assign(self) -> None:
        for w in list(self.workers.values()):
            if w.ready and w.unit is None and self.pending:
                unit = self.pending.pop(0)
                w.unit, w.t_unit = unit, time.perf_counter()
                try:
                    w.conn.send(unit)
                except (BrokenPipeError, OSError):
                    pass                                 # _watch() will see the dead worker

    def _watch(self) -> None:
        now = time.perf_counter()
        for w in list(self.workers.values()):
            if w.wid not in self.workers:
                continue
            if not w.ready:
                if not w.proc.is_alive():
                    self._drop_worker(w, "died during startup")
                elif now - w.t_spawn > READY_TIMEOUT_S:
                    self._drop_worker(w, f"not ready after {READY_TIMEOUT_S:.0f}s")
                continue
            if w.unit is not None:
                if not w.proc.is_alive():
                    self._drop_worker(w, f"worker died (exitcode={w.proc.exitcode})")
                elif self.unit_timeout > 0 and now - w.t_unit > self.unit_timeout:
                    self._drop_worker(w, f"timeout after {self.unit_timeout:.0f}s (worker terminated)")
            elif not w.proc.is_alive():
                self._drop_worker(w, "idle worker died")

    def _heartbeat(self, t0: float) -> None:
        now = time.perf_counter()
        running = [f"{w.unit[0]}/{w.unit[1]}({now - w.t_unit:.0f}s)"
                   for w in self.workers.values() if w.unit is not None]
        self.log(f"[heartbeat t={now - t0:.0f}s] finished={self.total - self.remaining}"
                 f"/{self.total} running={running} pending={len(self.pending)} "
                 f"workers={len(self.workers)}")

    def run(self) -> None:
        t0 = time.perf_counter()
        for _ in range(self.n_workers):
            self.spawn()
        last_hb = time.perf_counter()
        try:
            while self.remaining > 0:
                self._assign()
                conns = {w.conn: w for w in self.workers.values()}
                readable = mp_wait(list(conns), timeout=2.0) if conns else []
                for c in readable:
                    w = conns[c]
                    if w.wid not in self.workers:
                        continue
                    try:
                        kind, payload = c.recv()
                    except (EOFError, OSError):
                        self._drop_worker(w, "worker pipe closed (crash?)")
                        continue
                    if kind == "ready":
                        w.ready = True
                    elif kind == "fatal":
                        raise RuntimeError(f"worker {w.wid} failed to start:\n{payload}")
                    elif kind == "done":
                        self._finish(w, payload)
                    elif kind == "fail":
                        self._finish(w, [_row(w.unit[0], w.unit[1], "ALL", "error", error=payload)])
                self._watch()
                if time.perf_counter() - last_hb >= self.heartbeat:
                    self._heartbeat(t0)
                    last_hb = time.perf_counter()
        finally:
            self._shutdown()

    def _shutdown(self) -> None:
        for w in list(self.workers.values()):
            try:
                w.conn.send(None)
            except Exception:
                pass
        deadline = time.perf_counter() + 15.0
        for w in list(self.workers.values()):
            w.proc.join(timeout=max(0.1, deadline - time.perf_counter()))
            if w.proc.is_alive():
                w.proc.terminate()
                w.proc.join(timeout=5)
            if w.proc.is_alive():
                w.proc.kill()
            try:
                w.conn.close()
            except Exception:
                pass
        self.workers.clear()


def run_units_inprocess(units, sources, data_dir, cache_dir, out_cache, on_result) -> None:
    for u in units:
        t = time.perf_counter()
        try:
            rows = execute_unit(u, sources, data_dir, cache_dir, out_cache)
        except Exception:
            rows = [_row(u[0], u[1], "ALL", "error",
                         error=traceback.format_exc().strip().splitlines()[-1])]
        on_result(u, rows, time.perf_counter() - t)


# ----------------------------------------------------------------------------
# DISCOVERY + OUTPUT WRITERS + DRIVER
# ----------------------------------------------------------------------------

def discover_datasets(data_dir: Path, requested):
    found = sorted(d.name for d in data_dir.iterdir()
                   if d.is_dir() and (d / "train.csv").exists() and (d / "test.csv").exists())
    if requested:
        unknown = [d for d in requested if d not in found]
        if unknown:
            raise SystemExit(f"requested datasets not found in {data_dir}: {unknown}")
        return sorted(set(requested))
    expected = sorted(config.DATASET_CATEGORY)
    if found != expected:
        raise SystemExit(f"datasets in {data_dir} differ from config.DATASET_CATEGORY: "
                         f"missing={sorted(set(expected) - set(found))} "
                         f"extra={sorted(set(found) - set(expected))} "
                         f"(use --datasets to restrict explicitly)")
    return found


def get_units(datasets, data_dir: Path) -> list:
    """(dataset, split) units, heaviest first (CSV file size as the cost proxy)."""
    def size(u):
        try:
            return os.path.getsize(Path(data_dir) / u[0] / f"{u[1]}.csv")
        except OSError:
            return 0
    units = [(d, sp) for d in datasets for sp in SPLITS]
    units.sort(key=lambda u: (-size(u), u))
    return units


class SummaryWriter:
    """Incremental summary CSV: exclusive create, flush + fsync after every batch."""

    def __init__(self, path: Path):
        self.f = open(path, "x", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=SUMMARY_FIELDS, extrasaction="ignore")
        self.w.writeheader()
        self._sync()

    def _sync(self) -> None:
        self.f.flush()
        try:
            os.fsync(self.f.fileno())
        except OSError:
            pass

    def add(self, rows: list) -> None:
        self.w.writerows(rows)
        self._sync()

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass


def write_manifest(out_cache: Path, manifest: dict, stamp: str) -> None:
    mdir = out_cache / "_manifest"
    assert_under(mdir, out_cache)
    mdir.mkdir(parents=True, exist_ok=True)
    with open(mdir / f"run_{stamp}_manifest.json", "x") as f:
        json.dump(manifest, f, indent=2, default=str)


def run_pipeline(data_dir, cache_dir, out_cache, source_keys, datasets_requested, dry_run,
                 argv=None, quiet=False, workers=1, heartbeat=30.0, unit_timeout=0.0):
    log = (lambda s: None) if quiet else (lambda s: print(s, flush=True))
    data_dir, cache_dir, out_cache = Path(data_dir), Path(cache_dir), Path(out_cache)
    if workers < 1:
        raise SystemExit("--workers must be >= 1")
    if unit_timeout < 0 or heartbeat <= 0:
        raise SystemExit("--unit_timeout must be >= 0 and --heartbeat > 0")
    if not data_dir.is_dir():
        raise SystemExit(f"data_dir not found: {data_dir}")
    check_output_tree(out_cache, cache_dir, data_dir)
    sources = build_sources(list(source_keys))
    datasets = discover_datasets(data_dir, datasets_requested)
    for s in sources:
        sync_feature_manifest(out_cache, s, write=not dry_run)

    units = get_units(datasets, data_dir)
    n_workers = max(1, min(int(workers), len(units)))
    use_parallel = n_workers > 1 or unit_timeout > 0
    n_exist = sum(1 for d in datasets for sp in SPLITS for s in sources
                  if (out_cache / d / s.key / f"{sp}.pt").exists())
    try:
        n_cpu = len(os.sched_getaffinity(0))
    except AttributeError:
        n_cpu = os.cpu_count() or 1
    log("=" * 78)
    log(f"RDKit {rdBase.rdkitVersion} | out={out_cache} | datasets={len(datasets)} | "
        f"sources={[(s.key, s.dim) for s in sources]}")
    log(f"units={len(units)} cells={len(units) * len(sources)}  already existing "
        f"(will NOT be touched)={n_exist}")
    log(f"workers={n_workers} (cpus available={n_cpu}) mode={'supervised' if use_parallel else 'in-process'} "
        f"unit_timeout={unit_timeout:g}s heartbeat={heartbeat:g}s")
    if n_workers > n_cpu:
        log(f"[warning] workers ({n_workers}) > available CPUs ({n_cpu})")
    log("=" * 78)
    if dry_run:
        log("[dry_run] nothing written.")
        return 0, []

    if use_parallel:
        os.environ["PYTHONUNBUFFERED"] = "1"
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[v] = "1"

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")    # unique per run
    mdir = out_cache / "_manifest"
    assert_under(mdir, out_cache)
    mdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(mdir / f"run_{stamp}_summary.csv")

    t0 = time.perf_counter()
    rows_all = []
    reason_totals = {s.key: Counter() for s in sources}
    counters = {"done": 0, "errors": 0}

    def on_result(unit, rows, elapsed):
        writer.add(rows)                                   # incremental, flushed + fsynced
        rows_all.extend(rows)
        counters["done"] += 1
        counters["errors"] += sum(1 for r in rows if r["status"] == "error")
        for r in rows:
            if r["status"] == "ok":
                reason_totals[r["source"]].update(r.get("_reasons", {}))
        st = dict(Counter(r["status"] for r in rows))
        log(f"[{counters['done']}/{len(units)}] {unit[0]}/{unit[1]} {st} "
            f"({elapsed:.1f}s) t={time.perf_counter() - t0:.0f}s")

    aborted = None
    try:
        if use_parallel:
            Supervisor(units, n_workers, source_keys, data_dir, cache_dir, out_cache,
                       unit_timeout, heartbeat, on_result, log).run()
        else:
            run_units_inprocess(units, sources, data_dir, cache_dir, out_cache, on_result)
    except BaseException as e:
        aborted = f"{type(e).__name__}: {e}"
        raise
    finally:
        writer.close()
        status = Counter(r["status"] for r in rows_all)
        write_manifest(out_cache, dict(
            argv=argv, data_dir=str(data_dir), cache_dir=str(cache_dir), out_cache_dir=str(out_cache),
            sources=[s.spec() for s in sources], datasets=datasets, units_total=len(units),
            units_finished=counters["done"], status_counts=dict(status), aborted=aborted,
            workers=n_workers, unit_timeout=unit_timeout, heartbeat=heartbeat,
            wall_seconds=round(time.perf_counter() - t0, 1),
            versions=dict(rdkit=rdBase.rdkitVersion, python=platform.python_version(),
                          numpy=np.__version__, torch=torch.__version__),
        ), stamp)

    errors = counters["errors"]
    log("=" * 78)
    log(f"status counts: {dict(status)}   errors={errors}")
    log(f"existing files were not touched: {status.get('exists', 0)}")
    for s in sources:
        tot = [r for r in rows_all if r["source"] == s.key and r["status"] == "ok"]
        dropped = sum(int(r["n_dropped"]) for r in tot)
        log(f"  {s.key}: cells written={len(tot)} molecules dropped={dropped} "
            f"top reasons={reason_totals[s.key].most_common(5)}")
    mism = [r for r in rows_all if r.get("ecfp_check") == "MISMATCH"]
    log(f"MORGANC_R2 vs ECFP: mismatching cells={len(mism)}")
    log(f"summary + manifest in {mdir}")
    return (1 if errors else 0), rows_all


# ----------------------------------------------------------------------------
# SELF-TEST (temp dirs only)
# ----------------------------------------------------------------------------

def _compare_trees(a: Path, b: Path, fails: list, tag: str) -> None:
    def files(root):
        return sorted(str(p.relative_to(root)) for p in root.rglob("*.pt"))
    fa, fb = files(a), files(b)
    if fa != fb:
        fails.append(f"{tag}: file sets differ ({len(fa)} vs {len(fb)})")
        return
    for rel in fa:
        ca = torch.load(a / rel, map_location="cpu", weights_only=True)
        cb = torch.load(b / rel, map_location="cpu", weights_only=True)
        if not (torch.equal(ca["embeddings"], cb["embeddings"])
                and ca["valid_indices"] == cb["valid_indices"] and ca["n_total"] == cb["n_total"]):
            fails.append(f"{tag}: {rel} differs")


def self_test() -> int:
    import pandas as pd
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    old_hook = os.environ.pop("CONTROL_FEATURES_TEST_SLEEP", None)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        data, cache, out = tmp / "data", tmp / "cache", tmp / "out"
        toy = {
            "toy_a": (["CCO", "c1ccccc1", "CC(=O)O", "not_a_smiles", "C", "CCN", "c1ccncc1", "CCCC"],
                      ["CCCO", "c1ccc(C)cc1", "CC(C)O", "CCCN"]),
            "toy_b": (["CCO", "CCC", "c1ccccc1O", "CC(=O)N", "C1CCCCC1", "CCS"],
                      ["CCCC", "c1ccccc1N", "CCOC"]),
        }
        for ds, (tr, te) in toy.items():
            (data / ds).mkdir(parents=True)
            for sp, smi in (("train", tr), ("test", te)):
                pd.DataFrame({"smiles_standarized": smi, "label": [i % 2 for i in range(len(smi))]}) \
                    .to_csv(data / ds / f"{sp}.csv", index=False)
        # synthetic ECFP cache (bits) for toy_a to validate the (count>0)==bit assumption
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_SIZE)
        for sp, smi in (("train", toy["toy_a"][0]), ("test", toy["toy_a"][1])):
            vi, rr = [], []
            for i, s in enumerate(smi):
                m = Chem.MolFromSmiles(s)
                if m is not None:
                    vi.append(i)
                    rr.append(gen.GetFingerprintAsNumPy(m).astype(np.float32))
            p = cache / "toy_a" / config.ECFP_KEY / f"{sp}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"embeddings": torch.from_numpy(np.vstack(rr)), "valid_indices": vi,
                        "n_total": len(smi)}, p)

        snap_data, snap_cache = snapshot(data), snapshot(cache)
        names = ["toy_a", "toy_b"]

        # dry run writes nothing
        rc, _ = run_pipeline(data, cache, out, SOURCE_KEYS, names, True, quiet=True)
        check(rc == 0 and not out.exists(), "dry_run wrote something")

        # sequential run (in-process)
        rc, rows = run_pipeline(data, cache, out, SOURCE_KEYS, names, False, quiet=True)
        check(rc == 0, f"run returned {rc}: {[r for r in rows if r['status'] == 'error']}")
        by = {(r["dataset"], r["split"], r["source"]): r for r in rows}
        check(len(rows) == 2 * 2 * len(SOURCE_KEYS), f"row count {len(rows)}")
        r = by[("toy_a", "train", "DESC6")]
        check(r["status"] == "ok" and r["n_total"] == 8 and r["n_valid"] == 7 and r["n_dropped"] == 1,
              f"DESC6 toy_a/train row: {r}")
        for k in MORGAN_RADII:
            r = by[("toy_a", "train", k)]
            check(r["n_valid"] == 7 and r["n_dropped"] == 1, f"{k} counts: {r}")
        r = by[("toy_a", "train", "RDKITDESC")]
        check(1 <= r["n_valid"] <= 7, f"RDKITDESC valid count {r['n_valid']}")
        r = by[("toy_a", "train", "MORGANC_R2")]
        check(r["ecfp_check"] == "ok" and r["ecfp_n_mismatch"] == 0 and r["ecfp_n_compared"] == 7,
              f"count>0 vs ECFP bits: {r['ecfp_check']} compared={r['ecfp_n_compared']} "
              f"mismatch={r['ecfp_n_mismatch']}")

        # incremental summary CSV has every row
        sums = sorted((out / "_manifest").glob("run_*_summary.csv"))
        check(len(sums) == 1 and len(pd.read_csv(sums[0])) == len(rows), "summary CSV row count")

        # schema as the probe engine reads it
        c = torch.load(out / "toy_a" / "MORGANC_R1" / "train.pt", map_location="cpu", weights_only=True)
        check(set(c) == {"embeddings", "valid_indices", "n_total"}, "schema keys")
        check(c["embeddings"].dtype == torch.float32 and tuple(c["embeddings"].shape) == (7, FP_SIZE),
              "embedding dtype/shape")
        check(all(type(i) is int for i in c["valid_indices"]) and type(c["n_total"]) is int,
              "plain python ints")
        check(3 not in c["valid_indices"], "unparseable row (index 3) should be dropped")

        # nothing outside the output tree changed
        check(snapshot(data) == snap_data, "data dir changed")
        check(snapshot(cache) == snap_cache, "cache dir changed")

        # re-run: everything exists, no file changes
        snap_out = snapshot(out)
        rc, rows2 = run_pipeline(data, cache, out, SOURCE_KEYS, names, False, quiet=True)
        check(all(r["status"] == "exists" for r in rows2), "re-run should report 'exists' only")
        after = snapshot(out)
        check(all(after.get(k) == v for k, v in snap_out.items()), "an existing output file changed")

        # direct overwrite attempt must raise and leave the file untouched
        target = out / "toy_a" / "DESC6" / "train.pt"
        before = sha256_file(target)
        try:
            save_no_overwrite({"embeddings": torch.zeros(1, 6), "valid_indices": [0], "n_total": 1},
                              target, lambda p: None)
            check(False, "save_no_overwrite did not raise on an existing file")
        except FileExistsError:
            pass
        check(sha256_file(target) == before, "existing file modified by an overwrite attempt")
        check(not list(out.rglob("*.tmp*")), "temp file left behind")

        # output-tree guard
        for bad in (cache / "x", cache, data / "y", tmp):
            try:
                check_output_tree(bad, cache, data)
                check(False, f"check_output_tree accepted {bad}")
            except SystemExit:
                pass

        # drop logic on a non-finite descriptor
        ds_bad = DescSource("T", [("nanmaker", lambda m: float("nan") if m.GetNumAtoms() == 1 else 1.0)], {})
        try:
            ds_bad.featurise(Chem.MolFromSmiles("C"))
            check(False, "non-finite descriptor was not dropped")
        except Drop as d:
            check(d.reason == "nonfinite:nanmaker", f"drop reason {d.reason}")
        check(ds_bad.featurise(Chem.MolFromSmiles("CC")).tolist() == [1.0], "finite descriptor value")

        # feature-manifest guard: a changed spec must hard-fail
        mf = out / "_manifest" / "features_DESC6.json"
        check(mf.exists(), "feature manifest missing")
        spec = json.loads(mf.read_text())
        spec["names"] = spec["names"][:-1]
        alt = tmp / "alt_out" / "_manifest"
        alt.mkdir(parents=True)
        (alt / "features_DESC6.json").write_text(json.dumps(spec))
        try:
            sync_feature_manifest(tmp / "alt_out", build_sources(["DESC6"])[0], write=True)
            check(False, "changed feature spec was accepted")
        except SystemExit:
            pass

        # parallel run (2 spawned workers) must equal the sequential run
        out_par = tmp / "out_par"
        rc, rows_p = run_pipeline(data, cache, out_par, SOURCE_KEYS, names, False, quiet=True,
                                  workers=2, heartbeat=5.0)
        check(rc == 0, f"parallel run returned {rc}: {[r for r in rows_p if r['status'] == 'error']}")
        check(all(r["status"] == "ok" for r in rows_p) and len(rows_p) == len(rows),
              "parallel run statuses/rows differ")
        _compare_trees(out, out_par, fails, "parallel vs sequential")
        check(snapshot(data) == snap_data and snapshot(cache) == snap_cache, "inputs changed (parallel)")

        # watchdog: a hung unit (toy_b) is killed, recorded, others finish; then resume completes it
        out_wd = tmp / "out_wd"
        os.environ["CONTROL_FEATURES_TEST_SLEEP"] = "toy_b:600"
        try:
            rc, rows_w = run_pipeline(data, cache, out_wd, SOURCE_KEYS, names, False, quiet=True,
                                      workers=2, heartbeat=5.0, unit_timeout=8.0)
        finally:
            os.environ.pop("CONTROL_FEATURES_TEST_SLEEP", None)
        errs = [r for r in rows_w if r["status"] == "error"]
        check(rc == 1 and len(errs) == 2 and all("timeout" in r["error"] for r in errs),
              f"watchdog: rc={rc} errors={[(r['dataset'], r['split'], r['error']) for r in errs]}")
        check(all(r["status"] == "ok" for r in rows_w if r["dataset"] == "toy_a"),
              "watchdog: toy_a should still finish")
        check(not list((out_wd / "toy_b").rglob("*.pt")) if (out_wd / "toy_b").exists() else True,
              "watchdog: timed-out unit wrote files")
        snap_wd = snapshot(out_wd)
        rc, rows_r = run_pipeline(data, cache, out_wd, SOURCE_KEYS, names, False, quiet=True,
                                  workers=2, heartbeat=5.0)
        check(rc == 0, "resume run failed")
        check(all(r["status"] == "exists" for r in rows_r if r["dataset"] == "toy_a"),
              "resume: toy_a should be 'exists'")
        check(all(r["status"] == "ok" for r in rows_r if r["dataset"] == "toy_b"),
              "resume: toy_b should now be written")
        after_wd = snapshot(out_wd)
        check(all(after_wd.get(k) == v for k, v in snap_wd.items()), "resume modified an existing file")
        _compare_trees(out, out_wd, fails, "resumed vs sequential")
        check(not list(out_wd.rglob("*.tmp*")), "temp file left behind (watchdog)")

    if old_hook is not None:
        os.environ["CONTROL_FEATURES_TEST_SLEEP"] = old_hook
    if fails:
        print("SELF-TEST FAILED:")
        for f in fails:
            print("  ", f)
        return 1
    print("SELF-TEST PASSED (schema, drops, count>0 vs ECFP bits, no-overwrite, tree guard, manifest guard, "
          "parallel == sequential, watchdog + resume).")
    return 0


def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Reviewer point 3, Step 1: cache control feature sources.")
    ap.add_argument("--data_dir", default=str(config.DATA_DIR), help="read-only")
    ap.add_argument("--cache_dir", default=str(config.EMBEDDINGS_CACHE_DIR),
                    help="existing cache tree; read-only (n_total and ECFP cross-checks)")
    ap.add_argument("--out_cache_dir", default=DEFAULT_OUT,
                    help="NEW cache tree; files already present are never overwritten")
    ap.add_argument("--sources", nargs="+", default=None, choices=list(SOURCE_KEYS))
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--workers", type=int, default=1, help="worker processes (default 1)")
    ap.add_argument("--unit_timeout", type=float, default=0.0,
                    help="seconds; kill + record a unit that runs longer (0 = off). Uses a worker process.")
    ap.add_argument("--heartbeat", type=float, default=30.0,
                    help="seconds between heartbeat lines in supervised mode")
    ap.add_argument("--dry_run", action="store_true", help="preflight only; writes nothing")
    ap.add_argument("--self_test", action="store_true", help="temp dirs only")
    args = ap.parse_args()
    if args.self_test:
        sys.exit(self_test())
    rc, _ = run_pipeline(args.data_dir, args.cache_dir, args.out_cache_dir,
                         args.sources or list(SOURCE_KEYS), args.datasets, args.dry_run,
                         argv=sys.argv[1:], workers=args.workers, heartbeat=args.heartbeat,
                         unit_timeout=args.unit_timeout)
    sys.exit(rc)


if __name__ == "__main__":
    main()