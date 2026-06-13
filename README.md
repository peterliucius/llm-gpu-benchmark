# LLM GPU Benchmark

A comprehensive benchmarking framework for evaluating Large Language Model (LLM) inference performance across consumer and datacenter GPUs. This project provides reproducible benchmarks for inference speed, memory usage, quantization impact, prompt length scaling, throughput under batch workloads, and cross-framework comparisons.

**Tested GPUs:** NVIDIA RTX 3090 (24GB), RTX 4090 (24GB), RTX 5090 (32GB), A100-40GB

---

## Supported Models

| Model | Parameters | FP16 Size | Category | HuggingFace ID |
|-------|-----------|-----------|----------|----------------|
| Qwen2-1.5B | 1.5B | ~3.0 GB | Small | `Qwen/Qwen2-1.5B` |
| Phi-3-mini | 3.8B | ~7.6 GB | Small | `microsoft/Phi-3-mini-4k-instruct` |
| Qwen2-7B | 7.0B | ~14.0 GB | Medium | `Qwen/Qwen2-7B` |
| Mistral-7B | 7.2B | ~14.4 GB | Medium | `mistralai/Mistral-7B-v0.3` |
| Llama-3-8B | 8.0B | ~16.0 GB | Medium | `meta-llama/Meta-Llama-3-8B` |

## Tested GPUs

| GPU | VRAM | FP16 TFLOPS | Memory Bandwidth | Architecture | Release |
|-----|------|-------------|-----------------|--------------|---------|
| RTX 3090 | 24 GB | 35.6 | 936 GB/s | Ampere | 2020 |
| RTX 4090 | 24 GB | 165.2 | 1008 GB/s | Ada Lovelace | 2022 |
| RTX 5090 | 32 GB | 209.6 | 1792 GB/s | Blackwell | 2025 |
| A100-40GB | 40 GB | 39.0 | 1555 GB/s | Ampere (DC) | 2020 |

## Benchmark Suite

### 1. Inference Speed (FP16)
Measures tokens per second across short (50 tokens), medium (200 tokens), and long (500 tokens) generation lengths. Includes mean/std latency, per-token latency, and TTFT (Time to First Token).

### 2. Memory Usage
Profiles peak GPU memory allocation during model loading and inference for all model-GPU combinations.

### 3. Quantization Impact
Evaluates INT8 and INT4-NF4 quantization vs FP16 baseline:
- Speedup ratio (tokens/s improvement)
- Memory saving ratio (VRAM reduction)
- TTFT changes under quantization

### 4. Prompt Length Scaling
Measures how inference speed and TTFT degrade as input context length increases (short → medium → long prompts).

### 5. Throughput & Batch Processing
Measures total tokens/s and per-request tokens/s at batch sizes 1, 2, 4, 8 to determine optimal batching strategy per GPU.

### 6. Framework Comparison
Compares Hugging Face Transformers, vLLM, and (where available) llama.cpp on the same model-GPU pair, measuring throughput and latency.

### 7. GPU Cost-Performance Analysis
Cross-references benchmark results with GPU pricing data to compute tokens per second per RMB (cost efficiency).

---

## Project Structure

```
├── scripts/
│   ├── run_benchmark.py           # Main pipeline: FP16 + quantization + framework + visualization
│   ├── benchmark.py               # Core benchmark functions (speed, TTFT, memory, throughput)
│   ├── quantization_benchmark.py  # INT8/INT4-NF4 quantization benchmarks
│   ├── framework_comparison.py    # HuggingFace vs vLLM vs llama.cpp comparison
│   ├── visualize.py               # Generates all 14+ figures from CSV data
│   ├── gpu_detect.py              # GPU hardware detection and environment dump
│   ├── model_download.py          # Download models from HuggingFace / ModelScope
│   └── convert_mistral_to_safetensors.py  # Convert legacy checkpoint formats
├── data/                          # CSV benchmark results (per-GPU and merged)
├── results/                       # Raw JSON results per model × GPU × experiment
├── figures/                       # Generated visualization figures (14 PNGs)
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

### Prerequisites
- Python 3.10+
- CUDA-compatible GPU (tested on CUDA 12.x / 13.x)
- 16GB+ system RAM recommended

### Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** For vLLM or llama.cpp framework comparison, install them separately:
> ```bash
> pip install vllm  # optional
> ```

---

## Usage

### Full benchmark pipeline

```bash
python scripts/run_benchmark.py
```

### CLI options

| Flag | Description |
|------|-------------|
| `--skip-download` | Skip model download step |
| `--skip-fp16` | Skip FP16 inference benchmark |
| `--skip-quantization` | Skip quantization benchmark |
| `--skip-framework` | Skip framework comparison |
| `--skip-visualize` | Skip visualization generation |
| `--skip-merge` | Skip CSV merge across GPUs |
| `--models MODEL [MODEL ...]` | Run only specific models |
| `--model-path-override NAME=PATH [NAME=PATH ...]` | Use local model paths |

**Example — run only Llama-3-8B and Mistral-7B with local models:**

```bash
python scripts/run_benchmark.py \
    --models Llama-3-8B Mistral-7B \
    --model-path-override Llama-3-8B=/data/models/Llama-3-8B Mistral-7B=/data/models/Mistral-7B
```

### Individual benchmarks

```bash
# Quantization benchmark only
python scripts/quantization_benchmark.py --models Llama-3-8B Mistral-7B

# Framework comparison only
python scripts/framework_comparison.py --model-path /path/to/model

# Generate visualization figures from existing CSV data
python scripts/visualize.py
```

### GPU detection and environment info

```bash
python scripts/gpu_detect.py
```

### Download models

```bash
# From HuggingFace
python scripts/model_download.py --hub huggingface --models Qwen2-7B Mistral-7B

# From ModelScope (faster in some regions)
python scripts/model_download.py --hub modelscope --models Qwen2-7B Mistral-7B
```

---

## Generated Figures

| Figure | Description |
|--------|-------------|
| fig1 | Inference speed (tokens/s) by GPU |
| fig2 | Inference speed (tokens/s) by model |
| fig3 | TTFT (Time to First Token) comparison |
| fig4 | Memory usage comparison |
| fig5 | Quantization speedup (INT8/INT4 vs FP16) |
| fig6 | Quantization memory saving |
| fig7 | Prompt length impact on performance |
| fig8 | Throughput vs batch size |
| fig9 | Framework comparison (HF vs vLLM) |
| fig10 | GPU cost-performance (tokens/s per RMB) |
| fig11 | Memory bandwidth vs inference speed |
| fig12 | Model-GPU compatibility matrix |
| fig13 | Quantization speedup ratio |
| fig14 | Memory saving ratio |

---

## Data Format

### CSV files (`data/`)
- `benchmark_fp16.csv` — Inference speed and TTFT by model × GPU × prompt type
- `benchmark_by_prompt_length.csv` — Prompt length impact data
- `throughput_results.csv` — Batch size throughput data
- `quantization_results.csv` — Quantization comparison with speedup/memory saving ratios
- `framework_comparison.csv` — Cross-framework benchmark results
- `gpu_specs.csv` — GPU hardware specifications
- `model_gpu_compatibility.csv` — Which models run on which GPUs
- `summary_data.csv` — Consolidated key metrics

### JSON results (`results/`)
Per-run detailed results saved as `{model}_{gpu}_{experiment}.json`, containing raw timing data and system info.

---

## Key Findings Summary

- **RTX 5090** achieves the highest inference speed (up to ~2× RTX 4090) due to Blackwell architecture and 1792 GB/s memory bandwidth.
- **INT4-NF4 quantization** reduces memory usage by 55–75% with minimal speed degradation (<5%) on most models.
- **vLLM** provides 1.5–3× throughput improvement over Hugging Face Transformers, especially at larger batch sizes.
- **Batch size 4** provides the best throughput/memory trade-off for 7B-class models on 24 GB GPUs.
- **A100-40GB** remains competitive for large models but lags behind RTX 5090 in raw throughput due to lower FP16 TFLOPS (39 vs 209.6).

---

## Citation

If you use this work in your research, please cite:

```bibtex
@software{llm_gpu_benchmark,
  author = {peterliucius},
  title = {LLM GPU Benchmark: Inference Performance Across Consumer and Datacenter GPUs},
  year = {2026},
  url = {https://github.com/peterliucius/llm-gpu-benchmark}
}
```

---

## License

MIT