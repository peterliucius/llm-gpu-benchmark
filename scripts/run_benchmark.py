#!/usr/bin/env python3
import os
import sys
import json
import time
import gc
import csv
import argparse
from datetime import datetime
from pathlib import Path

import torch
import numpy as np

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

PROMPTS = {
    "short": "请简要介绍一下人工智能的发展历史。",
    "medium": "请详细分析深度学习在自然语言处理领域的应用，包括主要模型架构、训练方法和最新进展。",
    "long": "请从技术原理、应用场景、发展趋势三个维度，全面分析大语言模型（LLM）对人工智能行业的影响。包括但不限于：Transformer架构的核心创新、预训练与微调范式、涌现能力、多模态扩展、Agent系统、以及对软件开发、教育、医疗等领域的变革性影响。请给出具体的技术细节和数据支撑。",
}

GENERATION_LENGTHS = {"short": 50, "medium": 200, "long": 500}
BATCH_SIZES = [1, 2, 4, 8]
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5

MODELS_CONFIG = {
    "Qwen2-1.5B": {
        "hf_id": "Qwen/Qwen2-1.5B",
        "params_B": 1.5,
        "size_GB_fp16": 3.0,
        "category": "small",
    },
    "Phi-3-mini": {
        "hf_id": "microsoft/Phi-3-mini-4k-instruct",
        "params_B": 3.8,
        "size_GB_fp16": 7.6,
        "category": "small",
    },
    "Qwen2-7B": {
        "hf_id": "Qwen/Qwen2-7B",
        "params_B": 7.0,
        "size_GB_fp16": 14.0,
        "category": "medium",
    },
    "Mistral-7B": {
        "hf_id": "mistralai/Mistral-7B-v0.3",
        "params_B": 7.2,
        "size_GB_fp16": 14.4,
        "category": "medium",
    },
    "Llama-3-8B": {
        "hf_id": "meta-llama/Meta-Llama-3-8B",
        "params_B": 8.0,
        "size_GB_fp16": 16.0,
        "category": "medium",
    },
}


def get_gpu_name():
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        name_map = {
            "NVIDIA GeForce RTX 3060": "RTX 3060",
            "NVIDIA GeForce RTX 3090": "RTX 3090",
            "NVIDIA GeForce RTX 4060 Ti": "RTX 4060 Ti",
            "NVIDIA GeForce RTX 4090": "RTX 4090",
            "NVIDIA GeForce RTX 5090": "RTX 5090",
            "NVIDIA Tesla V100-PCIE-32GB": "V100-32GB",
            "NVIDIA Tesla V100-SXM2-32GB": "V100-32GB",
            "NVIDIA A100-SXM4-80GB": "A100-80GB",
            "NVIDIA A100-PCIE-80GB": "A100-80GB",
            "NVIDIA A100-SXM4-40GB": "A100-40GB",
        }
        return name_map.get(name, name.replace("NVIDIA ", "").replace("GeForce ", ""))
    return "Unknown"


def get_gpu_memory():
    if torch.cuda.is_available():
        return {
            "allocated_GB": round(torch.cuda.memory_allocated() / (1024**3), 3),
            "reserved_GB": round(torch.cuda.memory_reserved() / (1024**3), 3),
            "max_allocated_GB": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
        }
    return {}


def reset_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()


def load_model(model_path, dtype=torch.float16, quantization_config=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"  Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {
        "pretrained_model_name_or_path": model_path,
        "torch_dtype": dtype,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    if quantization_config:
        load_kwargs["quantization_config"] = quantization_config

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
    load_time = time.time() - load_start
    model.eval()

    model_vocab = model.config.vocab_size if hasattr(model.config, 'vocab_size') else getattr(model.config, 'vocab_size', None)
    tokenizer_vocab = len(tokenizer)
    if model_vocab != tokenizer_vocab:
        print(f"  Vocab mismatch detected: model={model_vocab}, tokenizer={tokenizer_vocab}. Resizing...")
        model.resize_token_embeddings(tokenizer_vocab)
        print(f"  Resized to {tokenizer_vocab}")

    mem = get_gpu_memory()
    print(f"  Loaded in {load_time:.2f}s, Peak memory: {mem.get('max_allocated_GB', 0):.2f} GB")

    return model, tokenizer, load_time, mem


def benchmark_inference_speed(model, tokenizer, prompt, max_new_tokens=100, num_runs=5):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    speeds = []
    latencies = []
    output_lengths = []
    per_token_times = []

    for _ in range(num_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()

        new_tokens = outputs.shape[1] - input_length
        latency = end - start
        speed = new_tokens / latency

        speeds.append(speed)
        latencies.append(latency)
        output_lengths.append(new_tokens)
        per_token_times.append(latency / new_tokens * 1000)

    return {
        "tokens_per_second_mean": float(np.mean(speeds)),
        "tokens_per_second_std": float(np.std(speeds)),
        "tokens_per_second_min": float(np.min(speeds)),
        "tokens_per_second_max": float(np.max(speeds)),
        "latency_mean_s": float(np.mean(latencies)),
        "latency_std_s": float(np.std(latencies)),
        "per_token_latency_ms": float(np.mean(per_token_times)),
        "output_tokens_mean": float(np.mean(output_lengths)),
        "num_runs": num_runs,
    }


def benchmark_ttft(model, tokenizer, prompt, max_new_tokens=1, num_runs=10):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    ttfts = []
    for _ in range(num_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        end = time.time()
        ttfts.append((end - start) * 1000)

    return {
        "ttft_mean_ms": float(np.mean(ttfts)),
        "ttft_std_ms": float(np.std(ttfts)),
        "ttft_min_ms": float(np.min(ttfts)),
        "ttft_max_ms": float(np.max(ttfts)),
        "ttft_median_ms": float(np.median(ttfts)),
        "num_runs": num_runs,
    }


def benchmark_memory(model, tokenizer, prompt, max_new_tokens=200):
    reset_gpu_memory()
    mem_before = get_gpu_memory()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    mem_after = get_gpu_memory()

    return {
        "memory_before_allocated_GB": mem_before.get("allocated_GB", 0),
        "memory_after_allocated_GB": mem_after.get("allocated_GB", 0),
        "peak_memory_GB": mem_after.get("max_allocated_GB", 0),
        "memory_reserved_GB": mem_after.get("reserved_GB", 0),
    }


def benchmark_throughput(model, tokenizer, prompt, max_new_tokens=100, batch_sizes=None):
    if batch_sizes is None:
        batch_sizes = BATCH_SIZES

    results = {}
    for bs in batch_sizes:
        batch_prompts = [prompt] * bs
        try:
            inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            input_length = inputs["input_ids"].shape[1]
        except Exception as e:
            print(f"    Batch size {bs} failed: {e}")
            continue

        for _ in range(WARMUP_RUNS):
            with torch.no_grad():
                _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        speeds = []
        total_tokens_list = []
        for _ in range(BENCHMARK_RUNS):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            start = time.time()
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()

            total_new_tokens = (outputs.shape[1] - input_length) * bs
            speed = total_new_tokens / (end - start)
            speeds.append(speed)
            total_tokens_list.append(total_new_tokens)

        mem = get_gpu_memory()

        results[f"batch_{bs}"] = {
            "batch_size": bs,
            "total_tokens_per_second": float(np.mean(speeds)),
            "total_tokens_per_second_std": float(np.std(speeds)),
            "per_request_tokens_per_second": float(np.mean(speeds)) / bs,
            "total_tokens_mean": float(np.mean(total_tokens_list)),
            "peak_memory_GB": mem.get("max_allocated_GB", 0),
        }

    return results


def run_fp16_benchmark(model_path, model_name, gpu_name):
    print(f"\n{'='*60}")
    print(f"FP16 Benchmark: {model_name} on {gpu_name}")
    print(f"{'='*60}")

    reset_gpu_memory()
    model, tokenizer, load_time, load_mem = load_model(model_path, dtype=torch.float16)

    all_results = {
        "model_name": model_name,
        "gpu_name": gpu_name,
        "params_B": MODELS_CONFIG.get(model_name, {}).get("params_B", 0),
        "dtype": "fp16",
        "load_time_s": load_time,
        "load_memory_GB": load_mem.get("max_allocated_GB", 0),
        "timestamp": datetime.now().isoformat(),
        "inference_speed": {},
        "ttft": {},
        "memory": {},
        "throughput": {},
    }

    for prompt_type, prompt in PROMPTS.items():
        max_tokens = GENERATION_LENGTHS[prompt_type]
        print(f"\n  --- {prompt_type} (max_tokens={max_tokens}) ---")

        speed_result = benchmark_inference_speed(model, tokenizer, prompt, max_new_tokens=max_tokens)
        all_results["inference_speed"][prompt_type] = speed_result
        print(f"    Speed: {speed_result['tokens_per_second_mean']:.2f} ± {speed_result['tokens_per_second_std']:.2f} tokens/s")

        ttft_result = benchmark_ttft(model, tokenizer, prompt)
        all_results["ttft"][prompt_type] = ttft_result
        print(f"    TTFT: {ttft_result['ttft_mean_ms']:.2f} ± {ttft_result['ttft_std_ms']:.2f} ms")

    mem_result = benchmark_memory(model, tokenizer, PROMPTS["medium"])
    all_results["memory"] = mem_result
    print(f"\n  Peak Memory: {mem_result['peak_memory_GB']:.2f} GB")

    throughput_result = benchmark_throughput(model, tokenizer, PROMPTS["short"], batch_sizes=BATCH_SIZES)
    all_results["throughput"] = throughput_result
    for bs_key, bs_data in throughput_result.items():
        print(f"    {bs_key}: {bs_data['total_tokens_per_second']:.2f} total tokens/s, {bs_data['per_request_tokens_per_second']:.2f} per-request tokens/s")

    result_file = os.path.join(RESULTS_DIR, f"{model_name}_{gpu_name}_fp16.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to {result_file}")

    del model
    del tokenizer
    reset_gpu_memory()

    return all_results


def run_quantization_benchmark(model_path, model_name, gpu_name):
    print(f"\n{'='*60}")
    print(f"Quantization Benchmark: {model_name} on {gpu_name}")
    print(f"{'='*60}")

    from transformers import BitsAndBytesConfig

    results = {
        "model_name": model_name,
        "gpu_name": gpu_name,
        "params_B": MODELS_CONFIG.get(model_name, {}).get("params_B", 0),
        "timestamp": datetime.now().isoformat(),
        "prompt": PROMPTS["medium"],
        "max_new_tokens": GENERATION_LENGTHS["medium"],
        "benchmarks": [],
    }

    quantization_methods = [
        ("fp16", None, torch.float16),
        ("int8", BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0), None),
        ("int4-nf4", BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        ), None),
    ]

    for label, quant_config, dtype in quantization_methods:
        print(f"\n  --- {label} ---")
        reset_gpu_memory()
        try:
            model, tokenizer, load_time, load_mem = load_model(
                model_path, dtype=dtype, quantization_config=quant_config
            )

            speed_result = benchmark_inference_speed(model, tokenizer, PROMPTS["medium"], max_new_tokens=GENERATION_LENGTHS["medium"])
            ttft_result = benchmark_ttft(model, tokenizer, PROMPTS["medium"])
            mem_result = benchmark_memory(model, tokenizer, PROMPTS["medium"])

            bench = {
                "quantization": label,
                "tokens_per_second_mean": speed_result["tokens_per_second_mean"],
                "tokens_per_second_std": speed_result["tokens_per_second_std"],
                "latency_mean_s": speed_result["latency_mean_s"],
                "per_token_latency_ms": speed_result["per_token_latency_ms"],
                "ttft_mean_ms": ttft_result["ttft_mean_ms"],
                "ttft_std_ms": ttft_result["ttft_std_ms"],
                "peak_memory_GB": mem_result["peak_memory_GB"],
                "load_time_s": load_time,
                "load_memory_GB": load_mem.get("max_allocated_GB", 0),
            }
            results["benchmarks"].append(bench)
            print(f"    Speed: {bench['tokens_per_second_mean']:.2f} tokens/s, Memory: {bench['peak_memory_GB']:.2f} GB")

            del model
            del tokenizer
        except Exception as e:
            print(f"    [ERROR] {label} failed: {e}")
            results["benchmarks"].append({"quantization": label, "error": str(e)})

        reset_gpu_memory()

    result_file = os.path.join(RESULTS_DIR, f"quantization_{model_name}_{gpu_name}.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to {result_file}")

    return results


def save_benchmark_csv(all_results, output_path):
    rows = []
    for r in all_results:
        base = {
            "model": r["model_name"],
            "gpu": r["gpu_name"],
            "params_B": r.get("params_B", 0),
            "dtype": r["dtype"],
            "load_time_s": r["load_time_s"],
            "load_memory_GB": r["load_memory_GB"],
            "peak_memory_GB": r["memory"].get("peak_memory_GB", 0),
        }
        for prompt_type in ["short", "medium", "long"]:
            speed = r["inference_speed"].get(prompt_type, {})
            ttft = r["ttft"].get(prompt_type, {})
            row = {**base}
            row["prompt_type"] = prompt_type
            row["tokens_per_second"] = speed.get("tokens_per_second_mean", 0)
            row["tokens_per_second_std"] = speed.get("tokens_per_second_std", 0)
            row["tokens_per_second_min"] = speed.get("tokens_per_second_min", 0)
            row["tokens_per_second_max"] = speed.get("tokens_per_second_max", 0)
            row["latency_s"] = speed.get("latency_mean_s", 0)
            row["per_token_latency_ms"] = speed.get("per_token_latency_ms", 0)
            row["ttft_ms"] = ttft.get("ttft_mean_ms", 0)
            row["ttft_std_ms"] = ttft.get("ttft_std_ms", 0)
            row["ttft_median_ms"] = ttft.get("ttft_median_ms", 0)
            rows.append(row)

        for bs_key, bs_data in r.get("throughput", {}).items():
            row = {**base}
            row["prompt_type"] = f"throughput_{bs_key}"
            row["batch_size"] = bs_data["batch_size"]
            row["total_tokens_per_second"] = bs_data["total_tokens_per_second"]
            row["total_tokens_per_second_std"] = bs_data.get("total_tokens_per_second_std", 0)
            row["per_request_tokens_per_second"] = bs_data["per_request_tokens_per_second"]
            row["throughput_memory_GB"] = bs_data.get("peak_memory_GB", 0)
            rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        for row in rows[1:]:
            for k in row.keys():
                if k not in fieldnames:
                    fieldnames.append(k)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV saved to {output_path}")


def save_prompt_length_csv(all_results, output_path):
    rows = []
    for r in all_results:
        row = {
            "model": r["model_name"],
            "gpu": r["gpu_name"],
            "params_B": r.get("params_B", 0),
            "dtype": r["dtype"],
        }
        for pt in ["short", "medium", "long"]:
            speed = r["inference_speed"].get(pt, {})
            ttft = r["ttft"].get(pt, {})
            row[f"tokens_per_second_{pt}"] = speed.get("tokens_per_second_mean", 0)
            row[f"ttft_{pt}_ms"] = ttft.get("ttft_mean_ms", 0)
        row["peak_memory_GB"] = r["memory"].get("peak_memory_GB", 0)
        rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV saved to {output_path}")


def save_throughput_csv(all_results, output_path):
    rows = []
    for r in all_results:
        for bs_key, bs_data in r.get("throughput", {}).items():
            row = {
                "model": r["model_name"],
                "gpu": r["gpu_name"],
                "params_B": r.get("params_B", 0),
                "dtype": r["dtype"],
                "batch_size": bs_data["batch_size"],
                "total_tokens_per_second": bs_data["total_tokens_per_second"],
                "total_tokens_per_second_std": bs_data.get("total_tokens_per_second_std", 0),
                "per_request_tokens_per_second": bs_data["per_request_tokens_per_second"],
                "peak_memory_GB": bs_data.get("peak_memory_GB", 0),
            }
            rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV saved to {output_path}")


def save_quantization_csv(all_results, output_path):
    rows = []
    for r in all_results:
        for bench in r.get("benchmarks", []):
            if "error" in bench:
                continue
            row = {
                "model": r["model_name"],
                "gpu": r["gpu_name"],
                "params_B": r.get("params_B", 0),
                "quantization": bench["quantization"],
                "tokens_per_second": bench.get("tokens_per_second_mean", 0),
                "tokens_per_second_std": bench.get("tokens_per_second_std", 0),
                "latency_s": bench.get("latency_mean_s", 0),
                "per_token_latency_ms": bench.get("per_token_latency_ms", 0),
                "ttft_ms": bench.get("ttft_mean_ms", 0),
                "ttft_std_ms": bench.get("ttft_std_ms", 0),
                "peak_memory_GB": bench.get("peak_memory_GB", 0),
                "load_time_s": bench.get("load_time_s", 0),
                "load_memory_GB": bench.get("load_memory_GB", 0),
            }
            fp16_bench = next((b for b in r.get("benchmarks", []) if b["quantization"] == "fp16" and "error" not in b), None)
            if fp16_bench and bench["quantization"] != "fp16":
                fp16_mem = fp16_bench.get("peak_memory_GB", 0)
                fp16_speed = fp16_bench.get("tokens_per_second_mean", 0)
                row["memory_saving_pct"] = round((1 - bench.get("peak_memory_GB", 0) / fp16_mem) * 100, 1) if fp16_mem > 0 else 0
                row["speedup_pct"] = round((bench.get("tokens_per_second_mean", 0) / fp16_speed - 1) * 100, 1) if fp16_speed > 0 else 0
            else:
                row["memory_saving_pct"] = 0
                row["speedup_pct"] = 0
            rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV saved to {output_path}")


def merge_all_gpu_csvs():
    """Merge all GPU-specific CSV files into combined CSVs for visualization."""
    import glob as glob_mod
    import pandas as pd

    csv_types = {
        "benchmark_fp16": "benchmark_fp16",
        "benchmark_by_prompt_length": "benchmark_by_prompt_length",
        "throughput_results": "throughput_results",
    }
    quant_types = {
        "quantization_results": "quantization_results",
    }

    print("\n" + "=" * 60)
    print("Merging GPU-specific CSV files into combined CSVs...")
    print("=" * 60)

    for combined_name, prefix in csv_types.items():
        pattern = os.path.join(DATA_DIR, f"{prefix}_*.csv")
        gpu_files = glob_mod.glob(pattern)
        # Filter to only GPU-specific files (not already-combined files)
        gpu_files = [f for f in gpu_files if os.path.basename(f).count('_') >= 2 and not any(x in f for x in ['benchmark_fp16.csv', 'benchmark_by_prompt_length.csv', 'throughput_results.csv', 'quantization_results.csv', 'framework_comparison.csv', 'model_gpu_compatibility.csv', 'gpu_specs.csv', 'summary_data.csv'])]
        if gpu_files:
            dfs = []
            for f in sorted(gpu_files):
                try:
                    df = pd.read_csv(f)
                    dfs.append(df)
                    print(f"  Found: {os.path.basename(f)} ({len(df)} rows)")
                except Exception as e:
                    print(f"  [WARNING] Failed to read {f}: {e}")
            if dfs:
                combined_df = pd.concat(dfs, ignore_index=True)
                combined_path = os.path.join(DATA_DIR, f"{combined_name}.csv")
                combined_df.to_csv(combined_path, index=False, encoding="utf-8")
                print(f"  Merged {len(dfs)} files -> {os.path.basename(combined_path)} ({len(combined_df)} rows)")

    for combined_name, prefix in quant_types.items():
        pattern = os.path.join(DATA_DIR, f"{prefix}_*.csv")
        gpu_files = glob_mod.glob(pattern)
        gpu_files = [f for f in gpu_files if os.path.basename(f).count('_') >= 2 and not any(x in f for x in ['benchmark_fp16.csv', 'benchmark_by_prompt_length.csv', 'throughput_results.csv', 'quantization_results.csv', 'framework_comparison.csv', 'model_gpu_compatibility.csv', 'gpu_specs.csv', 'summary_data.csv'])]
        if gpu_files:
            dfs = []
            for f in sorted(gpu_files):
                try:
                    df = pd.read_csv(f)
                    dfs.append(df)
                    print(f"  Found: {os.path.basename(f)} ({len(df)} rows)")
                except Exception as e:
                    print(f"  [WARNING] Failed to read {f}: {e}")
            if dfs:
                combined_df = pd.concat(dfs, ignore_index=True)
                combined_path = os.path.join(DATA_DIR, f"{combined_name}.csv")
                combined_df.to_csv(combined_path, index=False, encoding="utf-8")
                print(f"  Merged {len(dfs)} files -> {os.path.basename(combined_path)} ({len(combined_df)} rows)")

    print("Merge complete!")


def main():
    parser = argparse.ArgumentParser(description="LLM GPU Benchmark - Full Pipeline")
    parser.add_argument("--skip-download", action="store_true", help="Skip model download step")
    parser.add_argument("--skip-fp16", action="store_true", help="Skip FP16 benchmark")
    parser.add_argument("--skip-quantization", action="store_true", help="Skip quantization benchmark")
    parser.add_argument("--skip-framework", action="store_true", help="Skip framework comparison")
    parser.add_argument("--skip-visualize", action="store_true", help="Skip visualization")
    parser.add_argument("--skip-merge", action="store_true", help="Skip CSV merge step")
    parser.add_argument("--models", type=str, nargs="+", default=None, help="Specific models to test")
    parser.add_argument("--model-path-override", type=str, nargs="+", default=None,
                        help="Override model paths (format: model_name=path)")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available! This script requires a GPU.")
        sys.exit(1)

    gpu_name = get_gpu_name()
    print(f"\nDetected GPU: {gpu_name}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"PyTorch Version: {torch.__version__}")

    model_paths = {}
    if args.model_path_override:
        for mp in args.model_path_override:
            if "=" in mp:
                name, path = mp.split("=", 1)
                model_paths[name] = path

    models_to_test = args.models if args.models else list(MODELS_CONFIG.keys())

    fp16_results = []
    quant_results = []

    if not args.skip_fp16:
        for model_name in models_to_test:
            model_path = model_paths.get(model_name, MODELS_CONFIG[model_name]["hf_id"])
            try:
                result = run_fp16_benchmark(model_path, model_name, gpu_name)
                fp16_results.append(result)
            except Exception as e:
                print(f"[ERROR] FP16 benchmark failed for {model_name}: {e}")
                import traceback
                traceback.print_exc()
            reset_gpu_memory()

        if fp16_results:
            save_benchmark_csv(fp16_results, os.path.join(DATA_DIR, f"benchmark_fp16_{gpu_name}.csv"))
            save_prompt_length_csv(fp16_results, os.path.join(DATA_DIR, f"benchmark_by_prompt_length_{gpu_name}.csv"))
            save_throughput_csv(fp16_results, os.path.join(DATA_DIR, f"throughput_results_{gpu_name}.csv"))

    if not args.skip_quantization:
        quant_models = [m for m in ["Qwen2-7B", "Mistral-7B", "Llama-3-8B"] if m in models_to_test]
        for model_name in quant_models:
            model_path = model_paths.get(model_name, MODELS_CONFIG[model_name]["hf_id"])
            try:
                result = run_quantization_benchmark(model_path, model_name, gpu_name)
                quant_results.append(result)
            except Exception as e:
                print(f"[ERROR] Quantization benchmark failed for {model_name}: {e}")
                import traceback
                traceback.print_exc()
            reset_gpu_memory()

        if quant_results:
            save_quantization_csv(quant_results, os.path.join(DATA_DIR, f"quantization_results_{gpu_name}.csv"))

    if not args.skip_framework:
        try:
            sys.path.insert(0, os.path.join(PROJECT_DIR, "scripts"))
            from framework_comparison import run_framework_comparison
            fw_models = [m for m in ["Qwen2-7B", "Mistral-7B", "Llama-3-8B"] if m in models_to_test]
            for model_name in fw_models:
                model_path = model_paths.get(model_name, MODELS_CONFIG[model_name]["hf_id"])
                try:
                    run_framework_comparison(model_path, model_name, gpu_name, RESULTS_DIR)
                except Exception as e:
                    print(f"[ERROR] Framework comparison failed for {model_name}: {e}")
                reset_gpu_memory()
        except ImportError as e:
            print(f"[WARNING] Framework comparison module not available: {e}")

    if not args.skip_merge:
        try:
            merge_all_gpu_csvs()
        except Exception as e:
            print(f"[WARNING] CSV merge failed: {e}")
            import traceback
            traceback.print_exc()

    if not args.skip_visualize:
        try:
            sys.path.insert(0, os.path.join(PROJECT_DIR, "scripts"))
            import visualize
            visualize.main()
        except Exception as e:
            print(f"[ERROR] Visualization failed: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETE!")
    print(f"  Data:    {DATA_DIR}")
    print(f"  Results: {RESULTS_DIR}")
    print(f"  Figures: {FIG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
