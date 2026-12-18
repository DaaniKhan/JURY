#!/usr/bin/env python3
"""
extract_random_init.py - reviewer point 3, Step 4: randomly initialised control models.

Builds RANDOMLY INITIALISED copies of three pretrained models (same architecture, same
tokenizer, same pooling as the pretrained runs) and caches their embeddings for every
train+test molecule of every dataset, in the EXACT cache schema used by the neural
extractors, so they flow through the four probes unchanged:

    {out_cache_dir}/{dataset}/RANDINIT__{model key}__s{init seed}/{split}.pt
        {'embeddings':    torch.Tensor (N_valid, D) float32,
         'valid_indices': list[int]   # ascending raw-CSV row indices kept
         'n_total':       int}        # total rows in the split CSV (pre-drop)

MODELS (decision of 2026-11-10; MolEncoder replaces MoLFormer-XL after the feasibility run)
    fabikru/MolEncoder                        masked   (no remote code)
    jonghyunlee/MolGPT_pretrained-by-ZINC15   causal   (remote code)
    sagawa/ZINC-t5-v2                         seq2seq  (T5 encoder)
    (a MoLFormer-XL recipe remains selectable via --models but is not a default)
INIT SEEDS   --init_seeds (default 0 1 2).  3 per model.  (kmeans/MLP probe seeds are separate.)

WHAT "SAME ARCHITECTURE / TOKENIZER / POOLING" MEANS HERE
    * architecture : built from the pretrained model's own config (AutoConfig.from_pretrained)
                     with the library's default weight initialisation (no custom scheme).
    * tokenizer    : the pretrained tokenizer, loaded exactly as embedding_utils.py loads it.
    * pooling      : embedding_utils.py's extract_embedding is IMPORTED and called unchanged (pooler_output
                     if the model returns one, else attention-masked mean of the last hidden
                     state; for T5 the encoder's last hidden state, attention-masked mean).
    --feasibility verifies all three against the pretrained model (class, state_dict keys and
    shapes, tokenizer ids, pooling path, embedding dimension) before any real extraction.

BUILD ONCE PER (model, seed)
    The model is built once per (model, init seed) and reused for all datasets and splits, so
    one seed = one fixed set of weights. Initialisation runs on CPU under a fixed seed, in
    float32, then the model is moved to the extraction device. A SHA-256 of the weights is
    frozen in {out}/_manifest/randinit_{source key}.json on first build; later runs rebuild and
    must reproduce the same hash (else hard-fail for that pair). The extraction device is
    frozen too: a later run on a different device is refused unless --allow_device_change.

DEVICE   --device auto (default): cuda if available, else cpu. 'cuda' without CUDA is an error.

NEVER OVERWRITES ANYTHING
    * Writes only inside --out_cache_dir (default embeddings_cache_randinit). It refuses to run
      if that directory equals, contains, or is inside --cache_dir, --data_dir, the config
      defaults (data/, embeddings_cache/) or embeddings_cache_controls/.
    * A cache file that already exists is NEVER touched (status 'exists'; no overwrite flag).
    * New files: unique temp file -> verified by reloading with weights_only=True -> published
      with os.link (fails if the destination exists). Summary / manifest files carry a UTC
      microsecond timestamp and are created in exclusive mode ('x').
    * --cache_dir (pretrained caches) and --data_dir are read-only.

DROP RULES (per molecule; recorded, never imputed)
    an exception inside extract_embedding (same try/except as extract_embeddings.py), a
    non-1-D embedding, or any non-finite value. valid_indices therefore may differ from the
    pretrained cache; the difference is recorded in the summary (valid_symdiff_vs_pretrained).
    A CUDA out-of-memory error is NOT a drop: it fails the unit (nothing is written).

CHECKS
    n_total must equal the split CSV length AND the pretrained cache's n_total for the same
    model/dataset/split (read-only), else the unit errors.

FEASIBILITY (--feasibility) writes no cache. For each model it reports PASS/FAIL for:
    build; float32; finite + non-degenerate weights; same seed -> same weights hash and same
    embeddings; different seed -> different hash; same class / state_dict keys / shapes as the
    pretrained model; weights not identical to pretrained; tokenizer ids equal pretrained;
    pooling path equal pretrained; embedding dimension equal pretrained; finite embeddings;
    repeated forward passes identical (guards stochastic layers such as MoLFormer's random
    features); plus informational: ms per molecule, weight scale, whether embeddings vary.
    The report is written to {out}/_manifest/feasibility_{UTC}.json.

USAGE
    python extract_random_init.py --self_test
    python extract_random_init.py --dry_run
    python extract_random_init.py --feasibility
    python extract_random_init.py --data_dir data --cache_dir embeddings_cache \\
        --out_cache_dir embeddings_cache_randinit
    python extract_random_init.py --models sagawa/ZINC-t5-v2 --init_seeds 0     # one pair per process

    Different (model, seed) pairs touch disjoint files and manifests, so they may be run as
    separate processes in parallel.

EXIT CODE  0 = every requested unit ok/exists (feasibility: every hard check passed); 1 otherwise.

REQUIRES  torch, transformers, numpy, pandas; embedding_utils.py (MolecularDataset, extract_embedding,
          load_model_and_tokenizer), config.py and probe_engine.py (Step 2 versions) importable.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import random
import sys
import tempfile
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

import config

SPLITS = ("train", "test")
DEFAULT_OUT = "embeddings_cache_randinit"
CONTROLS_TREE = "embeddings_cache_controls"
DEFAULT_MODELS = ["fabikru/MolEncoder",
                  "jonghyunlee/MolGPT_pretrained-by-ZINC15",
                  "sagawa/ZINC-t5-v2"]
DEFAULT_INIT_SEEDS = [0, 1, 2]

# Build recipes. 'kind' selects the constructor; 'model_type' is what embedding_utils.py's loader reports
# for the pretrained model (and what extract_embedding branches on); 'remote_code' mirrors the
# trust_remote_code setting of the model's embedding_utils.py loader (MolEncoder's loader does not use it).
# The MoLFormer-XL recipe is kept but is NOT a default: its current hub code needs
# transformers.masking_utils, absent from the installed transformers (feasibility run 2026-11-10).
RECIPES = {
    "fabikru/MolEncoder": {
        "kind": "auto_model", "model_type": "masked", "remote_code": False, "config_kwargs": {}},
    "ibm-research/MoLFormer-XL-both-10pct": {
        "kind": "auto_model", "model_type": "masked", "remote_code": True,
        "config_kwargs": {"deterministic_eval": True}},
    "jonghyunlee/MolGPT_pretrained-by-ZINC15": {
        "kind": "causal_lm", "model_type": "causal", "remote_code": True, "config_kwargs": {}},
    "sagawa/ZINC-t5-v2": {
        "kind": "t5", "model_type": "seq2seq", "remote_code": True, "config_kwargs": {}},
}

SMOKE_SMILES = ["CC(=O)Oc1ccccc1C(=O)O",          # aspirin
                "CCO",                            # ethanol
                "c1ccccc1",                       # benzene
                "Cn1cnc2c1c(=O)n(C)c(=O)n2C",     # caffeine
                "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]     # ibuprofen

SUMMARY_FIELDS = ["model_key", "init_seed", "dataset", "split", "status", "n_total", "n_valid",
                  "n_dropped", "drop_reasons", "dropped_indices", "pretrained_n_total",
                  "pretrained_n_valid", "valid_symdiff_vs_pretrained", "seconds", "error"]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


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
        CONTROLS_TREE: Path(CONTROLS_TREE).resolve(),
    }
    for name, p in others.items():
        if o == p or _is_rel(o, p) or _is_rel(p, o):
            raise SystemExit(f"output dir {o} equals/contains/is inside {name} ({p}); "
                             f"refusing to run (existing data must never be touched)")


def assert_under(path: Path, root: Path) -> None:
    if not _is_rel(Path(path).resolve(), Path(root).resolve()):
        raise AssertionError(f"write path {path} is outside the output tree {root}")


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


def write_json_exclusive(path: Path, out_cache: Path, obj: dict) -> None:
    assert_under(path, out_cache)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        json.dump(obj, f, indent=2, default=str)


# ----------------------------------------------------------------------------
# DEVICE / SEEDING / MODEL BUILD
# ----------------------------------------------------------------------------

def resolve_device(requested: str) -> str:
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but CUDA is not available (use --device auto or cpu)")
        return "cuda"
    if requested == "cpu":
        return "cpu"
    raise SystemExit(f"unknown --device {requested!r}")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def assert_float32(model) -> None:
    bad = [n for n, t in list(model.named_parameters()) + list(model.named_buffers())
           if t.is_floating_point() and t.dtype != torch.float32]
    if bad:
        raise RuntimeError(f"non-float32 floating tensors in the random model: {bad[:5]}"
                           f" (+{max(0, len(bad) - 5)} more)")


def load_tokenizer(name: str):
    """Exactly the tokenizer loading of the embedding_utils.py loaders for these three models."""
    from transformers import AutoTokenizer
    if RECIPES[name]["kind"] == "t5":
        from transformers import T5Tokenizer
        try:
            return T5Tokenizer.from_pretrained(name, trust_remote_code=True)
        except Exception:
            return AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    return AutoTokenizer.from_pretrained(name, trust_remote_code=RECIPES[name]["remote_code"])


def build_random_model(name: str, seed: int):
    """Randomly initialise `name` on CPU in float32 under `seed`. Returns (model, cfg, info)."""
    from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, T5ForConditionalGeneration
    recipe = RECIPES[name]
    rc = recipe["remote_code"]
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=rc, **recipe["config_kwargs"])
    info = {}
    for k, v in recipe["config_kwargs"].items():
        had = hasattr(cfg, k)
        cur = getattr(cfg, k, None)
        info[f"config_{k}_attribute_present"] = bool(had)
        if cur != v:
            setattr(cfg, k, v)
            info[f"config_{k}_set_manually"] = True
        info[f"config_{k}_final"] = getattr(cfg, k, None)
    for attr in ("torch_dtype", "dtype"):           # so from_config cannot pick a non-float32 default
        if hasattr(cfg, attr):
            try:
                setattr(cfg, attr, torch.float32)
            except Exception:
                pass
    seed_everything(seed)
    if recipe["kind"] == "t5":
        model = T5ForConditionalGeneration(cfg)
    elif recipe["kind"] == "causal_lm":
        model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=rc)
    elif recipe["kind"] == "auto_model":
        model = AutoModel.from_config(cfg, trust_remote_code=rc)
    else:
        raise ValueError(f"unknown recipe kind {recipe['kind']!r}")
    model.eval()
    assert_float32(model)
    info["architecture_class"] = type(model).__name__
    return model, cfg, info


def weights_sha256(model) -> str:
    """SHA-256 over every state_dict tensor (sorted keys; key, shape, dtype, raw bytes)."""
    h = hashlib.sha256()
    sd = model.state_dict()
    for k in sorted(sd):
        t = sd[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def param_stats(model) -> dict:
    n, s, ss, finite = 0, 0.0, 0.0, True
    for p in model.parameters():
        t = p.detach().double()
        n += t.numel()
        s += float(t.sum())
        ss += float((t * t).sum())
    if not (math.isfinite(s) and math.isfinite(ss)):
        finite = False
        return {"n_params": n, "mean": float("nan"), "std": float("nan"), "finite": finite}
    mean = s / n if n else 0.0
    var = max(ss / n - mean * mean, 0.0) if n else 0.0
    return {"n_params": n, "mean": mean, "std": math.sqrt(var), "finite": finite}


# ----------------------------------------------------------------------------
# PER-(model, seed) MANIFEST (weights hash + device frozen on first build)
# ----------------------------------------------------------------------------

def model_manifest_path(out_cache: Path, source_key: str) -> Path:
    return Path(out_cache) / "_manifest" / f"randinit_{source_key}.json"


def _compare_manifest(prev: dict, record: dict, path: Path, allow_device_change: bool) -> None:
    if prev.get("model") != record["model"] or prev.get("init_seed") != record["init_seed"]:
        raise SystemExit(f"{path} belongs to a different (model, seed): {prev.get('model')}/"
                         f"{prev.get('init_seed')} vs {record['model']}/{record['init_seed']}")
    if prev.get("weight_sha256") != record["weight_sha256"]:
        raise SystemExit(f"{path}: rebuilt weights DIFFER from the frozen hash "
                         f"({prev.get('weight_sha256')} vs {record['weight_sha256']}). The random "
                         f"init is not reproducible here (torch/transformers version or code change?). "
                         f"Refusing to mix caches for this (model, seed).")
    if prev.get("device_effective") != record["device_effective"] and not allow_device_change:
        raise SystemExit(f"{path}: frozen extraction device is {prev.get('device_effective')!r} but this "
                         f"run uses {record['device_effective']!r}. Refusing (use --allow_device_change "
                         f"to override).")


def sync_model_manifest(out_cache: Path, source_key: str, record: dict,
                        allow_device_change: bool) -> dict:
    path = model_manifest_path(out_cache, source_key)
    if path.exists():
        with open(path) as f:
            prev = json.load(f)
        _compare_manifest(prev, record, path, allow_device_change)
        return prev
    try:
        write_json_exclusive(path, out_cache, record)
    except FileExistsError:                       # another process created it just now
        with open(path) as f:
            prev = json.load(f)
        _compare_manifest(prev, record, path, allow_device_change)
        return prev
    return record


# ----------------------------------------------------------------------------
# EXTRACTION
# ----------------------------------------------------------------------------

def extract_split(extract_fn, model, tokenizer, model_type, sequences, device,
                  progress_every: int, tag: str):
    """Embed every sequence one at a time (as extract_embeddings.py does).
    Returns (emb float32 (N_valid, D) or None, valid_indices, drops[(index, reason)])."""
    rows, valid, drops = [], [], []
    dim = None
    n = len(sequences)
    for i, seq in enumerate(sequences):
        try:
            e = extract_fn(model, tokenizer, seq, device, model_type)
            v = e.detach().float().cpu().numpy()
        except Exception as ex:
            if isinstance(ex, RuntimeError) and "out of memory" in str(ex).lower():
                raise                              # not a molecule problem: fail the unit
            drops.append((i, f"exception:{type(ex).__name__}"))
        else:
            if v.ndim != 1:
                drops.append((i, f"bad_ndim:{v.ndim}"))
            elif not np.isfinite(v).all():
                drops.append((i, "nonfinite"))
            else:
                if dim is None:
                    dim = int(v.shape[0])
                elif int(v.shape[0]) != dim:
                    raise RuntimeError(f"embedding dimension changed within a split: {dim} vs {v.shape[0]}")
                rows.append(v)
                valid.append(int(i))
        if progress_every > 0 and (i + 1) % progress_every == 0:
            print(f"      {tag} {i + 1}/{n}", flush=True)
    if not rows:
        return None, valid, drops
    return np.ascontiguousarray(np.vstack(rows), dtype=np.float32), valid, drops


class PretrainedRef:
    """Read-only view of the pretrained cache for one model: n_total and valid_indices per
    (dataset, split), loaded lazily and kept as small arrays."""

    def __init__(self, cache_dir: Path, model_key: str):
        self.cache_dir, self.model_key, self.store = Path(cache_dir), model_key, {}

    def get(self, dataset: str, split: str):
        k = (dataset, split)
        if k not in self.store:
            p = self.cache_dir / dataset / self.model_key / f"{split}.pt"
            if not p.exists():
                self.store[k] = None
            else:
                c = torch.load(p, map_location="cpu", weights_only=True)
                self.store[k] = {"n_total": int(c["n_total"]),
                                 "valid": np.asarray(c["valid_indices"], dtype=np.int64)}
                del c
        return self.store[k]


def load_sequences(data_dir: Path, dataset: str, split: str) -> list:
    from embedding_utils import MolecularDataset                      # lazy: heavy import
    with contextlib.redirect_stdout(io.StringIO()):       # silence MolecularDataset prints
        ds = MolecularDataset(str(Path(data_dir) / dataset), split=split)
    return ds.get_sequences()


def _row(**kw) -> dict:
    r = {k: "" for k in SUMMARY_FIELDS}
    r.update(kw)
    return r


def process_unit(extract_fn, model, tokenizer, model_type, device, data_dir: Path, out_cache: Path,
                 ref: PretrainedRef, model_key: str, source_key: str, seed: int,
                 dataset: str, split: str, progress_every: int) -> dict:
    base = dict(model_key=model_key, init_seed=seed, dataset=dataset, split=split)
    final = out_cache / dataset / source_key / f"{split}.pt"
    if final.exists():
        return _row(status="exists", **base)
    t0 = time.perf_counter()
    sequences = load_sequences(data_dir, dataset, split)
    n_total = int(len(sequences))
    pre = ref.get(dataset, split)
    if pre is not None and pre["n_total"] != n_total:
        raise AssertionError(f"n_total drift {dataset}/{split}: CSV={n_total} vs pretrained cache={pre['n_total']}")
    emb, valid, drops = extract_split(extract_fn, model, tokenizer, model_type, sequences, device,
                                      progress_every, f"{dataset}/{split}")
    reasons = Counter(r for _, r in drops)
    common = dict(n_total=n_total, n_valid=len(valid), n_dropped=len(drops),
                  drop_reasons=";".join(f"{k}={v}" for k, v in sorted(reasons.items())),
                  dropped_indices=";".join(str(i) for i, _ in drops),
                  pretrained_n_total=("" if pre is None else pre["n_total"]),
                  pretrained_n_valid=("" if pre is None else int(pre["valid"].size)),
                  valid_symdiff_vs_pretrained=("" if pre is None else
                                               int(np.setxor1d(np.asarray(valid, dtype=np.int64),
                                                               pre["valid"]).size)))
    if emb is None:
        return _row(status="error", error="0 valid molecules; not written",
                    seconds=round(time.perf_counter() - t0, 1), **base, **common)
    dim = int(emb.shape[1])
    assert_cell_valid(emb, valid, n_total, dim)
    write_cache(final, out_cache, emb, valid, n_total, dim)
    return _row(status="ok", seconds=round(time.perf_counter() - t0, 1), **base, **common)


class SummaryWriter:
    """Incremental summary CSV: exclusive create, flush + fsync after every row."""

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

    def add(self, row: dict) -> None:
        self.w.writerow(row)
        self._sync()

    def close(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass


# ----------------------------------------------------------------------------
# PREFLIGHT
# ----------------------------------------------------------------------------

def source_key_for(model_name: str, seed: int) -> str:
    return f"{config.RANDINIT_PREFIX}__{config.model_to_filename(model_name)}__s{seed}"


def check_registered(keys) -> None:
    """The keys must be accepted by the INSTALLED probe_engine (i.e. the Step 2 version)."""
    try:
        import probe_engine as pe
    except Exception as e:
        raise SystemExit(f"cannot import probe_engine ({type(e).__name__}: {e})")
    if not hasattr(pe, "is_control_source_key"):
        raise SystemExit("probe_engine.py has no is_control_source_key: the Step 2 version is not in place")
    for k in keys:
        if not pe.is_control_source_key(k):
            raise SystemExit(f"probe_engine rejects source key {k!r}")
        if pe.normalize_source(k) != k:
            raise SystemExit(f"probe_engine.normalize_source({k!r}) -> {pe.normalize_source(k)!r}")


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


def preflight(a, need_datasets: bool = True) -> dict:
    if not hasattr(config, "RANDINIT_PREFIX"):
        raise SystemExit("config.py has no RANDINIT_PREFIX: the Step 2 version is not in place")
    models = list(a.models)
    for m in models:
        if m not in RECIPES:
            raise SystemExit(f"no build recipe for {m!r}; recipes: {list(RECIPES)}")
        if m not in config.MODELS or config.model_to_filename(m) not in config.MODEL_KEYS:
            raise SystemExit(f"{m!r} is not in config.MODELS / MODEL_KEYS")
    from embedding_utils import MODEL_LOADERS
    for m in models:
        if m not in MODEL_LOADERS:
            raise SystemExit(f"{m!r} is not in embedding_utils.MODEL_LOADERS")
    seeds = list(a.init_seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 for s in seeds):
        raise SystemExit("--init_seeds must be unique non-negative integers")
    data_dir, cache_dir, out_cache = Path(a.data_dir), Path(a.cache_dir), Path(a.out_cache_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"data_dir not found: {data_dir}")
    if not cache_dir.is_dir():
        raise SystemExit(f"cache_dir not found: {cache_dir}")
    check_output_tree(out_cache, cache_dir, data_dir)
    keys = [source_key_for(m, s) for m in models for s in seeds]
    check_registered(keys)
    datasets = discover_datasets(data_dir, a.datasets) if need_datasets else []
    device = resolve_device(a.device)
    return dict(models=models, seeds=seeds, data_dir=data_dir, cache_dir=cache_dir,
                out_cache=out_cache, datasets=datasets, device=device, keys=keys)


# ----------------------------------------------------------------------------
# EXTRACTION DRIVER
# ----------------------------------------------------------------------------

def run_extraction(a) -> int:
    ctx = preflight(a)
    models, seeds, datasets = ctx["models"], ctx["seeds"], ctx["datasets"]
    data_dir, cache_dir, out_cache, device = ctx["data_dir"], ctx["cache_dir"], ctx["out_cache"], ctx["device"]

    n_cells = len(models) * len(seeds) * len(datasets) * len(SPLITS)
    n_exist = sum(1 for m in models for s in seeds for d in datasets for sp in SPLITS
                  if (out_cache / d / source_key_for(m, s) / f"{sp}.pt").exists())
    print("=" * 78, flush=True)
    print(f"out={out_cache} | models={len(models)} seeds={seeds} datasets={len(datasets)} "
          f"device={device}", flush=True)
    print(f"cells={n_cells} already existing (will NOT be touched)={n_exist}", flush=True)
    print("=" * 78, flush=True)
    if a.dry_run:
        print("[dry_run] nothing written.", flush=True)
        return 0

    from embedding_utils import extract_embedding
    stamp = utc_stamp()
    mdir = out_cache / "_manifest"
    assert_under(mdir, out_cache)
    mdir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(mdir / f"run_{stamp}_p{os.getpid()}_summary.csv")

    t0 = time.perf_counter()
    rows_all, aborted = [], None

    def record(row: dict) -> None:
        writer.add(row)
        rows_all.append(row)

    try:
        for name in models:
            mkey = config.model_to_filename(name)
            model_type = RECIPES[name]["model_type"]
            ref = PretrainedRef(cache_dir, mkey)
            tokenizer = None
            for seed in seeds:
                skey = source_key_for(name, seed)
                base = dict(model_key=mkey, init_seed=seed)
                todo = []
                for d in datasets:
                    for sp in SPLITS:
                        if (out_cache / d / skey / f"{sp}.pt").exists():
                            record(_row(status="exists", dataset=d, split=sp, **base))
                        else:
                            todo.append((d, sp))
                print(f"[{mkey} seed={seed}] todo={len(todo)} existing={len(datasets) * len(SPLITS) - len(todo)}",
                      flush=True)
                if not todo:
                    continue
                model = None
                try:
                    if tokenizer is None:
                        tokenizer = load_tokenizer(name)
                    tb = time.perf_counter()
                    model, cfg, info = build_random_model(name, seed)
                    sha = weights_sha256(model)
                    stats = param_stats(model)
                    if not stats["finite"] or not stats["std"] > 0:
                        raise RuntimeError(f"degenerate random weights: {stats}")
                    import transformers
                    record_m = dict(model=name, model_key=mkey, source_key=skey, init_seed=seed,
                                    weight_sha256=sha, device_effective=device, n_params=stats["n_params"],
                                    weight_mean=stats["mean"], weight_std=stats["std"],
                                    created_utc=stamp, model_type=model_type,
                                    versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                                                  python=platform.python_version()),
                                    build_info=info)
                    prev = sync_model_manifest(out_cache, skey, record_m, a.allow_device_change)
                    pv = prev.get("versions", {})
                    if pv and (pv.get("torch") != torch.__version__ or pv.get("transformers") != transformers.__version__):
                        print(f"  [warning] torch/transformers versions differ from the frozen manifest "
                              f"(hash still matches): {pv}", flush=True)
                    model.to(device)
                    model.eval()
                    print(f"  built {skey} in {time.perf_counter() - tb:.1f}s params={stats['n_params']:,} "
                          f"sha256={sha[:16]}", flush=True)
                except SystemExit as e:
                    for d, sp in todo:
                        record(_row(status="error", dataset=d, split=sp, error=f"manifest/hash guard: {e}", **base))
                    print(f"  [ERROR] {skey}: {e}", flush=True)
                    model = None
                    continue
                except Exception:
                    err = traceback.format_exc().strip().splitlines()[-1]
                    for d, sp in todo:
                        record(_row(status="error", dataset=d, split=sp, error=f"build failed: {err}", **base))
                    print(f"  [ERROR] build failed for {skey}: {err}", flush=True)
                    model = None
                    continue

                for k, (d, sp) in enumerate(todo, 1):
                    try:
                        row = process_unit(extract_embedding, model, tokenizer, model_type, device,
                                           data_dir, out_cache, ref, mkey, skey, seed, d, sp,
                                           a.progress_every)
                    except Exception:
                        row = _row(status="error", dataset=d, split=sp,
                                   error=traceback.format_exc().strip().splitlines()[-1], **base)
                    record(row)
                    print(f"  [{k}/{len(todo)}] {skey} {d}/{sp} {row['status']} "
                          f"valid={row.get('n_valid', '')}/{row.get('n_total', '')} "
                          f"({row.get('seconds', '')}s) t={time.perf_counter() - t0:.0f}s"
                          + (f" ERROR: {row['error']}" if row["status"] == "error" else ""), flush=True)

                del model
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
    except BaseException as e:
        aborted = f"{type(e).__name__}: {e}"
        raise
    finally:
        writer.close()
        status = Counter(r["status"] for r in rows_all)
        try:
            write_json_exclusive(mdir / f"run_{stamp}_p{os.getpid()}_manifest.json", out_cache, dict(
                argv=sys.argv[1:], data_dir=str(data_dir), cache_dir=str(cache_dir), out_cache_dir=str(out_cache),
                models=models, init_seeds=seeds, datasets=datasets, device=device,
                status_counts=dict(status), aborted=aborted,
                wall_seconds=round(time.perf_counter() - t0, 1),
                versions=dict(torch=torch.__version__, python=platform.python_version(), numpy=np.__version__)))
        except Exception as e:                                  # never mask the real error
            print(f"[warning] could not write the run manifest: {e}", flush=True)

    errors = status.get("error", 0)
    print("=" * 78, flush=True)
    print(f"status counts: {dict(status)}   errors={errors}", flush=True)
    print(f"existing files were not touched: {status.get('exists', 0)}", flush=True)
    print(f"summary + manifests in {mdir}", flush=True)
    return 1 if errors else 0


# ----------------------------------------------------------------------------
# FEASIBILITY
# ----------------------------------------------------------------------------

def pooling_path(model, tokenizer, seq, device, model_type) -> str:
    """Which branch of embedding_utils.extract_embedding is taken for this model (mirrors its logic)."""
    if model_type == "seq2seq":
        return "seq2seq: encoder last hidden state, attention-masked mean"
    inputs = tokenizer(seq, return_tensors="pt", padding=False, truncation=True)
    inputs.pop("token_type_ids", None)
    input_ids = inputs["input_ids"].to(device)
    am = inputs.get("attention_mask")
    if am is not None:
        am = am.to(device)
    with torch.no_grad():
        out = model(input_ids, attention_mask=am, output_hidden_states=True)
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return "pooler_output"
    if hasattr(out, "hidden_states") and out.hidden_states is not None:
        return "attention-masked mean of hidden_states[-1]"
    if hasattr(out, "last_hidden_state"):
        return "attention-masked mean of last_hidden_state"
    if isinstance(out, tuple) and len(out) > 0:
        return "attention-masked mean of outputs[0]"
    return "UNKNOWN"


def embed_smoke(extract_fn, model, tokenizer, device, model_type) -> np.ndarray:
    return np.stack([extract_fn(model, tokenizer, s, device, model_type).detach().float().cpu().numpy()
                     for s in SMOKE_SMILES])


def arrays_close(a: np.ndarray, b: np.ndarray):
    if a.shape != b.shape:
        return False, float("inf")
    d = float(np.max(np.abs(a - b))) if a.size else 0.0
    scale = max(1.0, float(np.max(np.abs(a)))) if a.size else 1.0
    return d <= 1e-5 * scale, d


def compare_architectures(rand, pre) -> dict:
    sr, sp = rand.state_dict(), pre.state_dict()
    kr, kp = set(sr), set(sp)
    common = sorted(kr & kp)
    shape_mismatch = [k for k in common if tuple(sr[k].shape) != tuple(sp[k].shape)]
    dtype_mismatch = [k for k in common if sr[k].dtype != sp[k].dtype]
    eq_numel, tot_numel, eq_names = 0, 0, []
    for k in common:
        if k in shape_mismatch or not sr[k].is_floating_point() or not sp[k].is_floating_point():
            continue
        n = sr[k].numel()
        tot_numel += n
        if torch.equal(sr[k].cpu(), sp[k].cpu()):
            eq_numel += n
            eq_names.append(k)
    return dict(same_class=type(rand).__name__ == type(pre).__name__,
                class_random=type(rand).__name__, class_pretrained=type(pre).__name__,
                keys_only_random=sorted(kr - kp)[:10], keys_only_pretrained=sorted(kp - kr)[:10],
                shape_mismatch=shape_mismatch[:10], dtype_mismatch=dtype_mismatch[:10],
                identical_float_fraction=(eq_numel / tot_numel if tot_numel else None),
                identical_float_tensors=eq_names[:10], n_tensors=len(common))


def feasibility_one(name: str, seeds: list, device: str, extract_fn, load_pretrained) -> dict:
    res = dict(model=name, checks=[], info={})

    def chk(label, ok, detail="", hard=True):
        res["checks"].append(dict(check=label, ok=bool(ok), hard=hard, detail=str(detail)))
        print(f"    [{'PASS' if ok else ('FAIL' if hard else 'note')}] {label}: {detail}", flush=True)

    model_type = RECIPES[name]["model_type"]
    tok = load_tokenizer(name)
    m0, cfg, info = build_random_model(name, seeds[0])
    res["info"]["build_info"] = info
    chk("build_float32", True, info.get("architecture_class"))
    st = param_stats(m0)
    res["info"]["random_param_stats"] = st
    chk("weights_finite_nondegenerate", st["finite"] and st["std"] > 0,
        f"n_params={st['n_params']:,} mean={st['mean']:.3e} std={st['std']:.3e}")
    h0 = weights_sha256(m0)

    m0b, _, _ = build_random_model(name, seeds[0])
    h0b = weights_sha256(m0b)
    chk("same_seed_same_weights", h0 == h0b, f"seed={seeds[0]} sha256={h0[:16]} vs {h0b[:16]}")
    e0 = embed_smoke(extract_fn, m0, tok, "cpu", model_type)
    e0b = embed_smoke(extract_fn, m0b, tok, "cpu", model_type)
    ok, d = arrays_close(e0, e0b)
    chk("same_seed_same_embeddings_cpu", ok, f"max_abs_diff={d:.3e}")
    del m0b
    gc.collect()

    if len(seeds) >= 2:
        m1, _, _ = build_random_model(name, seeds[1])
        h1 = weights_sha256(m1)
        chk("different_seed_different_weights", h1 != h0, f"seeds {seeds[0]} vs {seeds[1]}")
        del m1
        gc.collect()
    else:
        chk("different_seed_different_weights", True, "skipped (only one seed given)", hard=False)

    pre_model, pre_tok, pre_type = load_pretrained(name)
    arch = compare_architectures(m0, pre_model)
    res["info"]["architecture_compare"] = arch
    chk("model_type_matches_pretrained_loader", pre_type == model_type, f"{model_type} vs {pre_type}")
    chk("same_class_as_pretrained", arch["same_class"], f"{arch['class_random']} vs {arch['class_pretrained']}")
    same_sd = (not arch["keys_only_random"] and not arch["keys_only_pretrained"]
               and not arch["shape_mismatch"] and not arch["dtype_mismatch"])
    chk("state_dict_keys_shapes_dtypes_match_pretrained", same_sd,
        f"tensors={arch['n_tensors']} only_random={arch['keys_only_random'][:3]} "
        f"only_pretrained={arch['keys_only_pretrained'][:3]} shape_mismatch={arch['shape_mismatch'][:3]}")
    frac = arch["identical_float_fraction"]
    chk("weights_not_identical_to_pretrained", frac is not None and frac <= 0.5,
        f"identical float fraction={frac} (tensors: {arch['identical_float_tensors'][:5]})")
    res["info"]["pretrained_param_stats"] = param_stats(pre_model)
    ids_r = [tok(s, truncation=True)["input_ids"] for s in SMOKE_SMILES]
    ids_p = [pre_tok(s, truncation=True)["input_ids"] for s in SMOKE_SMILES]
    chk("tokenizer_ids_match_pretrained", ids_r == ids_p, f"{len(SMOKE_SMILES)} smoke molecules")

    path_pre = pooling_path(pre_model, pre_tok, SMOKE_SMILES[0], "cpu", pre_type)
    path_rand = pooling_path(m0, tok, SMOKE_SMILES[0], "cpu", model_type)
    chk("pooling_path_matches_pretrained", path_pre == path_rand, f"random='{path_rand}' pretrained='{path_pre}'")
    res["info"]["pooling_path"] = path_rand
    e_pre = embed_smoke(extract_fn, pre_model, pre_tok, "cpu", pre_type)
    chk("embedding_dim_matches_pretrained", e0.shape == e_pre.shape, f"random={e0.shape} pretrained={e_pre.shape}")
    del pre_model
    gc.collect()

    m0.to(device)
    m0.eval()
    ea = embed_smoke(extract_fn, m0, tok, device, model_type)
    eb = embed_smoke(extract_fn, m0, tok, device, model_type)
    chk("embeddings_finite", bool(np.isfinite(ea).all()), f"device={device}")
    ok, d = arrays_close(ea, eb)
    chk("repeated_forward_identical", ok, f"max_abs_diff={d:.3e} (guards stochastic layers)")
    _, dcpu = arrays_close(e0, ea)
    chk("device_vs_cpu_embedding_difference", True, f"max_abs_diff={dcpu:.3e} (informational)", hard=False)
    spread = float(np.max(np.std(ea, axis=0))) if ea.shape[0] > 1 else float("nan")
    chk("embeddings_vary_across_molecules", spread > 0, f"max per-dim std across smoke molecules={spread:.3e}",
        hard=False)
    t = time.perf_counter()
    n = 0
    for _ in range(4):
        for s in SMOKE_SMILES:
            extract_fn(m0, tok, s, device, model_type)
            n += 1
    ms = 1000.0 * (time.perf_counter() - t) / max(1, n)
    res["info"]["ms_per_molecule"] = ms
    chk("time_per_molecule", True, f"{ms:.1f} ms on {device}", hard=False)
    del m0
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def run_feasibility(a) -> int:
    ctx = preflight(a, need_datasets=False)
    models, seeds, out_cache, device = ctx["models"], ctx["seeds"], ctx["out_cache"], ctx["device"]
    from embedding_utils import extract_embedding, load_model_and_tokenizer
    print("=" * 78, flush=True)
    print(f"FEASIBILITY | models={models} seeds={seeds[:2]} device={device}", flush=True)
    print("=" * 78, flush=True)
    import transformers
    report = dict(created_utc=utc_stamp(), device=device, seeds=seeds[:2], argv=sys.argv[1:],
                  versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                                python=platform.python_version()), models=[])
    n_fail = 0

    def load_pretrained(nm):
        with contextlib.redirect_stdout(io.StringIO()):
            return load_model_and_tokenizer(nm, "cpu", method=None)

    for name in models:
        print(f"\n  {name}", flush=True)
        try:
            res = feasibility_one(name, seeds, device, extract_embedding, load_pretrained)
        except Exception:
            tb = traceback.format_exc()
            print(f"    [FAIL] unhandled error:\n{tb}", flush=True)
            res = dict(model=name, checks=[dict(check="unhandled_error", ok=False, hard=True,
                                                detail=tb.strip().splitlines()[-1])], info={})
        failed = [c["check"] for c in res["checks"] if c["hard"] and not c["ok"]]
        res["feasible"] = not failed
        res["failed_checks"] = failed
        n_fail += 1 if failed else 0
        report["models"].append(res)
        gc.collect()
    print("\n" + "=" * 78, flush=True)
    for r in report["models"]:
        print(f"  {'FEASIBLE    ' if r['feasible'] else 'NOT FEASIBLE'} {r['model']}"
              + ("" if r["feasible"] else f"  failed: {r['failed_checks']}"), flush=True)
    path = Path(out_cache) / "_manifest" / f"feasibility_{report['created_utc']}.json"
    write_json_exclusive(path, out_cache, report)
    print(f"report: {path}", flush=True)
    return 1 if n_fail else 0


# ----------------------------------------------------------------------------
# SELF-TEST (temp dirs, tiny torch modules, fake embedding function; no transformers)
# ----------------------------------------------------------------------------

def self_test() -> int:
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # resolve_device
        check(resolve_device("cpu") == "cpu", "resolve_device cpu")
        check(resolve_device("auto") in ("cpu", "cuda"), "resolve_device auto")

        # seeded init reproducibility + hash
        def tiny(seed):
            seed_everything(seed)
            return torch.nn.Sequential(torch.nn.Linear(6, 5), torch.nn.ReLU(), torch.nn.Linear(5, 3)).eval()
        a1, a2, b1 = tiny(1), tiny(1), tiny(2)
        check(weights_sha256(a1) == weights_sha256(a2), "same seed must give the same hash")
        check(weights_sha256(a1) != weights_sha256(b1), "different seeds must give different hashes")
        check(param_stats(a1)["finite"] and param_stats(a1)["std"] > 0, "param_stats")
        assert_float32(a1)
        try:
            assert_float32(tiny(1).double())
            check(False, "assert_float32 accepted a float64 model")
        except RuntimeError:
            pass

        # extract_split: drops, ordering, OOM re-raise
        def fake(model, tok, seq, device, mt):
            if seq == "BAD":
                raise ValueError("boom")
            if seq == "NAN":
                return torch.full((4,), float("nan"))
            if seq == "TWO_D":
                return torch.zeros(2, 4)
            return torch.arange(4, dtype=torch.float32) + len(seq)
        emb, valid, drops = extract_split(fake, None, None, "masked",
                                          ["CC", "BAD", "CCC", "NAN", "TWO_D", "C"], "cpu", 0, "t")
        check(valid == [0, 2, 5] and emb.shape == (3, 4) and emb.dtype == np.float32, f"extract_split valid={valid}")
        check(dict(drops) == {1: "exception:ValueError", 3: "nonfinite", 4: "bad_ndim:2"}, f"drops={drops}")
        emb0, valid0, drops0 = extract_split(fake, None, None, "masked", ["BAD"], "cpu", 0, "t")
        check(emb0 is None and valid0 == [] and len(drops0) == 1, "all-dropped split")

        def oom(model, tok, seq, device, mt):
            raise RuntimeError("CUDA out of memory. Tried to allocate")
        try:
            extract_split(oom, None, None, "masked", ["CC"], "cpu", 0, "t")
            check(False, "OOM was swallowed as a drop")
        except RuntimeError:
            pass

        # cache write: schema, no overwrite
        out = tmp / "out"
        final = out / "ds" / "RANDINIT__m__s0" / "train.pt"
        write_cache(final, out, emb, valid, 6, 4)
        c = torch.load(final, map_location="cpu", weights_only=True)
        check(set(c) == {"embeddings", "valid_indices", "n_total"} and c["valid_indices"] == [0, 2, 5]
              and c["n_total"] == 6 and c["embeddings"].dtype == torch.float32, "cache schema")
        before = final.read_bytes()
        try:
            write_cache(final, out, emb, valid, 6, 4)
            check(False, "write_cache overwrote an existing file")
        except FileExistsError:
            pass
        check(final.read_bytes() == before, "existing cache file modified")
        check(not list(out.rglob("*.tmp*")), "temp file left behind")
        try:
            write_cache(tmp / "elsewhere" / "x.pt", out, emb, valid, 6, 4)
            check(False, "write outside the output tree accepted")
        except AssertionError:
            pass

        # per-(model, seed) manifest guard
        rec = dict(model="m", init_seed=0, weight_sha256="aa", device_effective="cpu")
        sync_model_manifest(out, "RANDINIT__m__s0", dict(rec), False)
        sync_model_manifest(out, "RANDINIT__m__s0", dict(rec), False)               # same -> ok
        for bad, msg in ((dict(rec, weight_sha256="bb"), "hash change"),
                         (dict(rec, device_effective="cuda"), "device change")):
            try:
                sync_model_manifest(out, "RANDINIT__m__s0", bad, False)
                check(False, f"{msg} was accepted")
            except SystemExit:
                pass
        sync_model_manifest(out, "RANDINIT__m__s0", dict(rec, device_effective="cuda"), True)   # override ok
        try:
            sync_model_manifest(out, "RANDINIT__m__s0", dict(rec, weight_sha256="bb"), True)    # hash never overridable
            check(False, "hash change accepted with --allow_device_change")
        except SystemExit:
            pass

        # output-tree guard
        cache_dir, data_dir = tmp / "cache", tmp / "data"
        cache_dir.mkdir()
        data_dir.mkdir()
        for bad in (cache_dir / "x", cache_dir, data_dir / "y", tmp):
            try:
                check_output_tree(bad, cache_dir, data_dir)
                check(False, f"check_output_tree accepted {bad}")
            except SystemExit:
                pass

        # summary writer is exclusive
        sw = SummaryWriter(tmp / "s.csv")
        sw.add(_row(status="ok", dataset="d"))
        sw.close()
        try:
            SummaryWriter(tmp / "s.csv")
            check(False, "SummaryWriter overwrote an existing summary")
        except FileExistsError:
            pass

        # key format round-trips through the installed probe_engine
        try:
            check_registered([source_key_for(m, s) for m in DEFAULT_MODELS for s in DEFAULT_INIT_SEEDS])
        except (SystemExit, AttributeError) as e:
            check(False, f"probe_engine key registration: {type(e).__name__}: {e}")

    if fails:
        print("SELF-TEST FAILED:")
        for f in fails:
            print("  ", f)
        return 1
    print("SELF-TEST PASSED (seeded init + hash, float32 guard, drop rules, OOM re-raise, cache schema, "
          "no-overwrite, manifest guard, tree guard, exclusive summary, probe_engine key registration).")
    return 0


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------

def main() -> None:
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Reviewer point 3, Step 4: random-init control embeddings.")
    ap.add_argument("--data_dir", default=str(config.DATA_DIR), help="read-only")
    ap.add_argument("--cache_dir", default=str(config.EMBEDDINGS_CACHE_DIR),
                    help="existing pretrained cache tree; read-only (n_total / valid_indices cross-check)")
    ap.add_argument("--out_cache_dir", default=DEFAULT_OUT,
                    help="NEW cache tree; files already present are never overwritten")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=list(RECIPES))
    ap.add_argument("--init_seeds", nargs="+", type=int, default=list(DEFAULT_INIT_SEEDS))
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--allow_device_change", action="store_true",
                    help="allow resuming a (model, seed) on a different device than its frozen one")
    ap.add_argument("--progress_every", type=int, default=2000,
                    help="print a progress line every N molecules within a split (0 = off)")
    ap.add_argument("--feasibility", action="store_true", help="build + check the models; writes no cache")
    ap.add_argument("--dry_run", action="store_true", help="preflight only; writes nothing")
    ap.add_argument("--self_test", action="store_true", help="temp dirs only; no transformers needed")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(self_test())
    if a.feasibility and a.dry_run:
        raise SystemExit("--feasibility and --dry_run are mutually exclusive")
    sys.exit(run_feasibility(a) if a.feasibility else run_extraction(a))


if __name__ == "__main__":
    main()