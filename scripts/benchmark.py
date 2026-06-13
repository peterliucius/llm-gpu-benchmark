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


PROMPTS = {
    "short": "请简要介绍一下人工智能的发展历史。",
    "medium": "请详细分析深度学习在自然语言处理领域的应用，包括主要模型架构、训练方法和最新进展。",
    "long": "请从技术原理、应用场景、发展趋势三个维度，全面分析大语言模型（LLM）对人工智能行业的影响。包括但不限于：Transformer架构的核心创新、预训练与微调范式、涌现能力、多模态扩展、Agent系统、以及对软件开发、教育、医疗等领域的变革性影响。请给出具体的技术细节和数据支撑。",
}

GENERATION_LENGTHS = {"short": 50, "medium": 200, "long": 500}
BATCH_SIZES = [1, 2, 4, 8]
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5


def get_gpu_memory():
    if torch.cuda.is_available():
        return {
            "allocated_GB": torch.cuda.memory_allocated() / (1024**3),
            "reserved_GB": torch.cuda.memory_reserved() / (1024**3),
            "max_allocated_GB": torch.cuda.max_memory_allocated() / (1024**3),
        }
    return {}


def reset_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()


def load_model(model_path, dtype=torch.float16, device_map="auto", quantization_config=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {
        "pretrained_model_name_or_path": model_path,
        "torch_dtype": dtype,
        "device_map": device_map,
        "trust_remote_code": True,
    }
    if quantization_config:
        load_kwargs["quantization_config"] = quantization_config

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(**load_kwargs)
    load_time = time.time() - load_start
    model.eval()

    mem = get_gpu_memory()
    print(f"Model loaded in {load_time:.2f}s, GPU memory: {mem.get('max_allocated_GB', 0):.2f} GB")

    return model, tokenizer, load_time, mem


def benchmark_inference_speed(model, tokenizer, prompt, max_new_tokens=100, num_runs=5):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    speeds = []
    latencies = []
    output_lengths = []

    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    for _ in range(num_runs):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end = time.time()

        new_tokens = outputs.shape[1] - input_length
        latency = end - start
        speed = new_tokens / latency

        speeds.append(speed)
        latencies.append(latency)
        output_lengths.append(new_tokens)

    return {
        "tokens_per_second_mean": np.mean(speeds),
        "tokens_per_second_std": np.std(speeds),
        "latency_mean_s": np.mean(latencies),
        "latency_std_s": np.std(latencies),
        "output_tokens_mean": np.mean(output_lengths),
        "num_runs": num_runs,
    }


def benchmark_ttft(model, tokenizer, prompt, max_new_tokens=1, num_runs=10):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    ttfts = []
    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

    for _ in range(num_runs):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.time()
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end = time.time()
        ttfts.append((end - start) * 1000)

    return {
        "ttft_mean_ms": np.mean(ttfts),
        "ttft_std_ms": np.std(ttfts),
        "ttft_min_ms": np.min(ttfts),
        "ttft_max_ms": np.max(ttfts),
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
        batch_sizes = [1, 2, 4]

    results = {}
    for bs in batch_sizes:
        batch_prompts = [prompt] * bs
        inputs = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
        input_length = inputs["input_ids"].shape[1]

        for _ in range(WARMUP_RUNS):
            with torch.no_grad():
                _ = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)

        speeds = []
        for _ in range(BENCHMARK_RUNS):
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start = time.time()
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end = time.time()

            total_new_tokens = (outputs.shape[1] - input_length) * bs
            speed = total_new_tokens / (end - start)
            speeds.append(speed)

        try:
            mem = get_gpu_memory()
        except:
            mem = {}

        results[f"batch_{bs}"] = {
            "total_tokens_per_second": np.mean(speeds),
            "per_request_tokens_per_second": np.mean(speeds) / bs,
            "batch_size": bs,
            "peak_memory_GB": mem.get("max_allocated_GB", 0),
        }

    return results


def run_full_benchmark(model_path, model_name, gpu_name, output_dir, dtype_str="fp16", quantization_config=None):
    dtype_map = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}
    dtype = dtype_map.get(dtype_str, torch.float16)

    reset_gpu_memory()
    model, tokenizer, load_time, load_mem = load_model(model_path, dtype=dtype, quantization_config=quantization_config)

    all_results = {
        "model_name": model_name,
        "gpu_name": gpu_name,
        "dtype": dtype_str,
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
        print(f"\n--- Benchmarking: {prompt_type} (max_tokens={max_tokens}) ---")

        speed_result = benchmark_inference_speed(model, tokenizer, prompt, max_new_tokens=max_tokens)
        all_results["inference_speed"][prompt_type] = speed_result
        print(f"  Speed: {speed_result['tokens_per_second_mean']:.2f} tokens/s")

        ttft_result = benchmark_ttft(model, tokenizer, prompt)
        all_results["ttft"][prompt_type] = ttft_result
        print(f"  TTFT: {speed_result['tokens_per_second_mean']:.2f} ms")

    mem_result = benchmark_memory(model, tokenizer, PROMPTS["medium"])
    all_results["memory"] = mem_result
    print(f"\nPeak Memory: {mem_result['peak_memory_GB']:.2f} GB")

    throughput_result = benchmark_throughput(model, tokenizer, PROMPTS["short"], batch_sizes=[1, 2, 4])
    all_results["throughput"] = throughput_result
    for bs_key, bs_data in throughput_result.items():
        print(f"  {bs_key}: {bs_data['total_tokens_per_second']:.2f} total tokens/s")

    os.makedirs(output_dir, exist_ok=True)
    result_file = os.path.join(output_dir, f"{model_name}_{gpu_name}_{dtype_str}.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {result_file}")

    del model
    del tokenizer
    reset_gpu_memory()

    return all_results


def results_to_csv(results_list, output_path):
    rows = []
    for r in results_list:
        base = {
            "model": r["model_name"],
            "gpu": r["gpu_name"],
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
            row["latency_s"] = speed.get("latency_mean_s", 0)
            row["ttft_ms"] = ttft.get("ttft_mean_ms", 0)
            row["ttft_std_ms"] = ttft.get("ttft_std_ms", 0)
            rows.append(row)

        for bs_key, bs_data in r.get("throughput", {}).items():
            row = {**base}
            row["prompt_type"] = f"throughput_{bs_key}"
            row["batch_size"] = bs_data["batch_size"]
            row["total_tokens_per_second"] = bs_data["total_tokens_per_second"]
            row["per_request_tokens_per_second"] = bs_data["per_request_tokens_per_second"]
            row["throughput_memory_GB"] = bs_data.get("peak_memory_GB", 0)
            rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV results saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="LLM Performance Benchmark Tool")
    parser.add_argument("--model-path", type=str, required=True, help="Path or HF ID of the model")
    parser.add_argument("--model-name", type=str, required=True, help="Short name for the model")
    parser.add_argument("--gpu-name", type=str, required=True, help="GPU name (e.g., RTX4090)")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32", "bf16"])
    parser.add_argument("--output-dir", type=str, default="../results/")
    parser.add_argument("--csv-output", type=str, default="../data/benchmark_results.csv")
    args = parser.parse_args()

    result = run_full_benchmark(
        model_path=args.model_path,
        model_name=args.model_name,
        gpu_name=args.gpu_name,
        output_dir=args.output_dir,
        dtype_str=args.dtype,
    )

    results_to_csv([result], args.csv_output)


if __name__ == "__main__":
    main()
