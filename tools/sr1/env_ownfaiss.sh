#!/usr/bin/env bash
# Environment using THIS REPO's own custom-built faiss (not HedraRAG's).
# Usage: source tools/sr1/env_ownfaiss.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SP="$HERE/.venv/lib/python3.10/site-packages"
CUDAENV="$HERE/.cudaenv"

# nvidia wheel libs (torch runtime) + MKL symlink + the CUDA-toolkit runtime libs
# that the custom faiss .so links against (cudart/cublas 12.9, MKL from .cudaenv)
NVLIBS="$(find "$SP/nvidia" -name lib -type d 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="$HERE/.venv/lib:$CUDAENV/lib:$CUDAENV/targets/x86_64-linux/lib:${NVLIBS}${LD_LIBRARY_PATH:-}"

# THIS repo's custom faiss (has set_gpu_index / register_callback / cacheflow)
export VLITE_FAISS_PY="$HERE/faiss/build/faiss/python/build/lib"
export PYTHONPATH="$VLITE_FAISS_PY:$HERE:${PYTHONPATH:-}"

export VLITE_PY="$HERE/.venv/bin/python"
export VLITE_ROOT="$HERE"

export SR1_INDEX="${SR1_INDEX:-${DATA_DIR:-$HERE/data/wiki-25-corpus}/e5_IVF4096,Flat.index}"
export SR1_CORPUS="${SR1_CORPUS:-${DATA_DIR:-$HERE/data/wiki-25-corpus}/wiki-25-chunk-256.jsonl}"
export SR1_E5="${SR1_E5:-${MODEL_DIR:-$HERE/models}/multilingual-e5-large}"
export SR1_LLM="${SR1_LLM:-${MODEL_DIR:-$HERE/models}/Qwen3-4B}"
export SR1_TRACE="${SR1_TRACE:-${TRACE_DIR:-$HERE/data/traces}/search_r1/records-1.jsonl}"

# DeepResearch (DR) replay trace; reuses the SAME wiki-25 index/encoder as Search-R1.
# Use replay.py/vlite_partition.py with --task dr (or --task auto). Override as needed.
export DR_TRACE="${DR_TRACE:-${TRACE_DIR:-$HERE/data/traces}/deep_research/records_success_trunc.json}"
