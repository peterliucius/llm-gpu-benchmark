# LLM GPU Benchmark

A comprehensive benchmarking framework for evaluating Large Language Model (LLM) inference performance across different GPUs, including NVIDIA RTX 3090, RTX 4090, RTX 5090, and A100-40GB.

## Supported Models

- **Qwen2-1.5B** - 1.5B parameter model
- **Qwen2-7B** - 7B parameter model
- **Phi-3-mini** - 3.8B parameter model
- **Mistral-7B** - 7B parameter model
- **Llama-3-8B** - 8B parameter model

## Experiments

This framework evaluates:

1. **Inference Speed** - Tokens per second across GPUs and models
2. **TTFT (Time to First Token)** - Latency comparison
3. **Memory Usage** - Peak memory consumption
4. **Quantization Impact** - Speed and memory trade-offs with INT8/FP8 quantization
5. **Prompt Length Impact** - How context length affects performance
6. **Throughput & Batch Size** - Maximum throughput under different batch configurations
7. **Framework Comparison** - Performance across different inference frameworks

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### Run benchmarks

```bash
python scripts/run_benchmark.py
```

### Run quantization benchmarks

```bash
python scripts/quantization_benchmark.py
```

### Compare frameworks

```bash
python scripts/framework_comparison.py
```

### Visualize results

```bash
python scripts/visualize.py
```

## Project Structure

```
├── scripts/           # Benchmarking and utility scripts
├── data/              # CSV benchmark results
├── results/           # Detailed JSON results
├── figures/           # Generated visualization figures
└── requirements.txt   # Python dependencies
```

## GPU Tested

| GPU | VRAM | Architecture |
|-----|------|-------------|
| RTX 3090 | 24GB | Ampere |
| RTX 4090 | 24GB | Ada Lovelace |
| RTX 5090 | 32GB | Blackwell |
| A100-40GB | 40GB | Ampere (Datacenter) |

## Results

Detailed benchmark figures are available in the `figures/` directory, including:

- Inference speed comparison across all GPUs and models
- TTFT (Time to First Token) analysis
- Memory usage profiling
- Quantization speedup and memory saving ratios
- Prompt length impact on performance
- Batch size throughput analysis
- Framework comparison (Hugging Face Transformers vs vLLM vs TensorRT-LLM)
- GPU cost-performance analysis
- Memory bandwidth vs inference speed correlation

## License

MIT