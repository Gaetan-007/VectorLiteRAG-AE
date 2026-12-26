#!/usr/bin/env bash
# DeepResearch (DR) replay environment for VectorLiteRAG — separate from env.sh.
# Uses THIS repo's own faiss already installed into the uv .venv (no PYTHONPATH
# faiss trick needed), and points at the real DR assets on this machine.
# Usage:  source tools/sr1/env_dr.sh   (then run "$VLITE_PY" tools/sr1/<script>.py ...)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SP="$HERE/.venv/lib/python3.10/site-packages"

# faiss (installed in the venv) links libmkl_rt from .venv/lib; nvidia wheel CUDA
# libs help too. faiss itself is found via the venv site-packages (import faiss).
NVLIBS="$(find "$SP/nvidia" -name lib -type d 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="$HERE/.venv/lib:${NVLIBS}${LD_LIBRARY_PATH:-}"
export MKL_THREADING_LAYER=GNU        # avoid libgomp/libiomp5 double-OpenMP clash

# repo root on PYTHONPATH so replay.py can `from vliterag.vlite_engine import VLiteEngine`
# (tools/sr1/ is auto-added as the script dir, so trace_loader imports directly).
export PYTHONPATH="$HERE:${PYTHONPATH:-}"

export VLITE_PY="$HERE/.venv/bin/python"
export VLITE_ROOT="$HERE"

# --- DR assets (verified present on this machine 2026-08-05) ---
# DR retrieves against the SAME wiki-25 IVF-Flat(IP) index/encoder as Search-R1.
export SR1_INDEX="${SR1_INDEX:-${DATA_DIR:-$HERE/data/wiki-25-corpus}/e5_IVF4096,Flat.index}"
export SR1_CORPUS="${SR1_CORPUS:-${DATA_DIR:-$HERE/data/wiki-25-corpus}/wiki-25-chunk-256.jsonl}"
# AGInf-Mem-new's DR encoder: multilingual-e5-large (mean-pool, L2-norm). NOTE the
# harness still prepends "query: " in encode(); docs are discarded so this only
# affects which clusters the partition heat profiles, not the injected context/SLO.
export SR1_E5="${SR1_E5:-${MODEL_DIR:-$HERE/models}/multilingual-e5-large}"
export SR1_LLM="${SR1_LLM:-${MODEL_DIR:-$HERE/models}/Qwen3-4B}"
export DR_TRACE="${DR_TRACE:-${TRACE_DIR:-$HERE/data/traces}/deep_research/records_success_trunc.json}"
