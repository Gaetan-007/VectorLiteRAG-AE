# VectorLiteRAG — ASPLOS '27 AE Setup Guide (`ASPLOS27-AE` Branch)

This branch adapts [VectorLiteRAG-AE](https://github.com/nobellant215/VectorLiteRAG-AE) (HPCA '26) for the **Mosaic (ASPLOS '27)** Artifact Evaluation. It preserves the upstream VectorLiteRAG implementation and adds:

1. **HTTPS Submodule Fix**: Updated `.gitmodules` to use `https://` for `faiss-VectorLiteRAG-AE` so anonymous cloning works without SSH keys.
2. **Search-R1 & Deep-Research Replay Harness (`tools/sr1/`, `vliterag/vlite_engine.py`)**: Single-GPU and multi-GPU trace replay for multi-turn agentic retrieval workloads (`Search-R1` / HotpotQA and `Deep Research` / BrowseComp-Plus) with SLO-aware IVF partitioning (`vlite_partition.py`) and online hot-swap updates.
3. **Configurable Paths (`tools/sr1/env*.sh`)**: All dataset, index, model, and FAISS paths are overridable via environment variables.

---

## 1. Prerequisites

- **OS**: Linux x86_64 (tested on Ubuntu 24.04 LTS)
- **GPU**: NVIDIA GPU with CUDA 12.x (tested on 4× A800-80GB for Llama-3.3-70B TP4 and 1× A800/4090 for Qwen3-4B)
- **Build Toolchain** (when building modified FAISS from source): GCC/G++ (11–13), CMake ≥ 3.24, SWIG ≥ 4.0, NVCC 12.x, Intel MKL

---

## 2. Clone the Repository

```bash
git clone -b ASPLOS27-AE --recurse-submodules https://github.com/Gaetan-007/VectorLiteRAG-AE.git
cd VectorLiteRAG-AE
```

If already cloned without `--recurse-submodules`:

```bash
git submodule update --init --recursive
```

---

## 3. Python Environment Setup

### Option A: `uv` Virtual Environment (Recommended, Tested for ASPLOS '27 AE)

```bash
# Create Python 3.10 virtual environment
uv venv --python 3.10 .venv
source .venv/bin/activate

# Install core runtime dependencies (exact tested versions)
uv pip install \
  torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  vllm==0.9.1 \
  transformers==4.53.2 \
  sentence-transformers==5.1.2 \
  huggingface-hub==0.33.1 \
  numpy==2.2.6 scipy==1.15.3 \
  fastapi==0.115.14 uvicorn==0.34.3 pydantic==2.11.7 \
  mkl==2026.1.0 mkl-devel==2026.1.0 mkl-include==2026.1.0
```

> **Intel MKL shared library note**: If your environment ships `libmkl_rt.so` without a `libmkl_rt.so.2` soname symlink, create it inside `.venv/lib`:
> ```bash
> mkdir -p .venv/lib
> MKL_SO="$(find .venv -name 'libmkl_rt.so*' | head -n 1)"
> ln -sf "$MKL_SO" .venv/lib/libmkl_rt.so.2
> ```

### Option B: Upstream Conda Environment

```bash
conda env create -n vlite -f scripts/env.yml
conda activate vlite
```

---

## 4. Build Modified FAISS (GPU + `search_preassigned`)

Build the customized FAISS submodule with GPU support (`-DFAISS_ENABLE_GPU=ON -DFAISS_ENABLE_CACHEFLOW=ON`):

```bash
./scripts/build.sh
```

To rebuild cleanly from scratch, run `./scripts/build.sh r && ./scripts/build.sh`.

Verify the installation:

```bash
source tools/sr1/env_ownfaiss.sh
"$VLITE_PY" -c "import faiss, torch; print('faiss OK, CUDA GPUs:', torch.cuda.device_count())"
```

---

## 5. Data & Model Staging

Download the retrieval corpus, prebuilt FAISS index, and traces from the Mosaic AE dataset on Hugging Face (`WZH007/Mosaic-AE-Data`):

- **Index**: `e5_IVF4096,Flat.index` (reassembled from `wiki-25-corpus/wiki-25_IVF4096,Flat.tar.gz.{0..7}`)
- **Corpus**: `wiki-25-corpus/wiki-25-chunk-256.jsonl`
- **Traces**: unpack `traces/mosaic_ae_traces.tar.gz` to get `search_r1/records-1.jsonl` and `deep_research/records_success_trunc.json`
- **Models** (from Hugging Face): `intfloat/multilingual-e5-large`, `Qwen/Qwen3-4B`, `meta-llama/Llama-3.3-70B-Instruct`

Export paths before running:

```bash
export DATA_DIR="/path/to/wiki-25-corpus"
export MODEL_DIR="/path/to/hf_models"
export TRACE_DIR="/path/to/mosaic_ae_traces"

export SR1_INDEX="${DATA_DIR}/e5_IVF4096,Flat.index"
export SR1_CORPUS="${DATA_DIR}/wiki-25-chunk-256.jsonl"
export SR1_E5="${MODEL_DIR}/multilingual-e5-large"
export SR1_LLM="${MODEL_DIR}/Qwen3-4B"
export SR1_TRACE="${TRACE_DIR}/search_r1/records-1.jsonl"
export DR_TRACE="${TRACE_DIR}/deep_research/records_success_trunc.json"

# Point to the FAISS Python build from Section 4
export VLITE_FAISS_PY="$(pwd)/faiss/build/faiss/python"
source tools/sr1/env_ownfaiss.sh
```

---

## 6. Quick Smoke Test & Running Baselines

### 6.1 Build SLO-Aware Partitioning Metadata

```bash
"$VLITE_PY" tools/sr1/vlite_partition.py \
  --index "$SR1_INDEX" \
  --trace "$SR1_TRACE" \
  --out runs/partition_sr1
```

### 6.2 Standalone Replay Smoke Test (Single GPU, 8 Tasks)

```bash
CUDA_VISIBLE_DEVICES=0 "$VLITE_PY" tools/sr1/replay.py \
  --partition-dir runs/partition_sr1 \
  --num-tasks 8 \
  --out runs/smoke_sr1
```

### 6.3 Mosaic ASPLOS '27 Integration (4× A800 Llama-3.3-70B)

In the main **Mosaic** repository, VectorLiteRAG's partition metadata and retrieval engine are invoked end-to-end via:

```bash
bash scripts/build_vectorliterag_search_r1_partition.sh
bash scripts/run_search_r1_llama70b_vectorliterag.sh
```

For detailed multi-GPU configuration and trace-loader options, see [`docs/SEARCH_R1_REPLAY.md`](docs/SEARCH_R1_REPLAY.md).
