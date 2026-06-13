#!/usr/bin/env python3
import os
import sys
import json
import time
import gc
import csv
import argparse
from datetime import datetime

import torch
import numpy as np


PROMPT = "请详细分析深度学习在自然语言处理领域的应用，包括主要模型架构、训练方法和最新进展。"
MAX_NEW_TOKENS = 200
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5


def reset_gpu_memory():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gc.collect()


def get_gpu_memory():
    if torch.cuda.is_available():
        return {
            "allocated_GB": torch.cuda.memory_allocated() / (1024**3),
            "reserved_GB": torch.cuda.memory_reserved() / (1024**3),
            "max_allocated_GB": torch.cuda.max_memory_allocated() / (1024**3),
        }
    return {}


def load_fp16_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[FP16] Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    load_time = time.time() - load_start
    model.eval()

    mem = get_gpu_memory()
    print(f"[FP16] Loaded in {load_time:.2f}s, Memory: {mem.get('max_allocated_GB', 0):.2f} GB")
    return model, tokenizer, load_time, mem


def load_int8_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"[INT8] Loading {model_path} with bitsandbytes INT8...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(load_in_8bit=True, llm_int8_threshold=6.0)

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    load_time = time.time() - load_start
    model.eval()

    mem = get_gpu_memory()
    print(f"[INT8] Loaded in {load_time:.2f}s, Memory: {mem.get('max_allocated_GB', 0):.2f} GB")
    return model, tokenizer, load_time, mem


def load_int4_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"[INT4-NF4] Loading {model_path} with bitsandbytes INT4 (NF4)...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    load_time = time.time() - load_start
    model.eval()

    mem = get_gpu_memory()
    print(f"[INT4-NF4] Loaded in {load_time:.2f}s, Memory: {mem.get('max_allocated_GB', 0):.2f} GB")
    return model, tokenizer, load_time, mem


def load_gptq_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[GPTQ-INT4] Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    load_time = time.time() - load_start
    model.eval()

    mem = get_gpu_memory()
    print(f"[GPTQ-INT4] Loaded in {load_time:.2f}s, Memory: {mem.get('max_allocated_GB', 0):.2f} GB")
    return model, tokenizer, load_time, mem


def load_awq_model(model_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"[AWQ-INT4] Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    load_time = time.time() - load_start
    model.eval()

    mem = get_gpu_memory()
    print(f"[AWQ-INT4] Loaded in {load_time:.2f}s, Memory: {mem.get('max_allocated_GB', 0):.2f} GB")
    return model, tokenizer, load_time, mem


def benchmark_model(model, tokenizer, label):
    inputs = tokenizer(PROMPT, return_tensors="pt").to(model.device)
    input_length = inputs["input_ids"].shape[1]

    for _ in range(WARMUP_RUNS):
        with torch.no_grad():
            _ = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    speeds = []
    latencies = []
    for _ in range(BENCHMARK_RUNS):
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end = time.time()

        new_tokens = outputs.shape[1] - input_length
        latency = end - start
        speed = new_tokens / latency
        speeds.append(speed)
        latencies.append(latency)

    mem = get_gpu_memory()

    result = {
        "quantization": label,
        "tokens_per_second_mean": float(np.mean(speeds)),
        "tokens_per_second_std": float(np.std(speeds)),
        "latency_mean_s": float(np.mean(latencies)),
        "latency_std_s": float(np.std(latencies)),
        "peak_memory_GB": mem.get("max_allocated_GB", 0),
        "output_tokens_mean": float(np.mean([MAX_NEW_TOKENS] * BENCHMARK_RUNS)),
    }
    print(f"  [{label}] Speed: {result['tokens_per_second_mean']:.2f} tokens/s, Memory: {result['peak_memory_GB']:.2f} GB")
    return result


def run_quantization_benchmark(model_path, model_name, gpu_name, output_dir):
    results = {
        "model_name": model_name,
        "gpu_name": gpu_name,
        "timestamp": datetime.now().isoformat(),
        "prompt": PROMPT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "benchmarks": [],
    }

    quantization_methods = [
        ("fp16", load_fp16_model),
        ("int8", load_int8_model),
        ("int4-nf4", load_int4_model),
    ]

    for label, load_fn in quantization_methods:
        print(f"\n{'='*50}")
        print(f"Benchmarking: {label}")
        print(f"{'='*50}")

        reset_gpu_memory()
        try:
            model, tokenizer, load_time, load_mem = load_fn(model_path)
            bench_result = benchmark_model(model, tokenizer, label)
            bench_result["load_time_s"] = load_time
            bench_result["load_memory_GB"] = load_mem.get("max_allocated_GB", 0)
            results["benchmarks"].append(bench_result)

            del model
            del tokenizer
        except Exception as e:
            print(f"  [ERROR] Failed to benchmark {label}: {e}")
            results["benchmarks"].append({
                "quantization": label,
                "error": str(e),
            })

        reset_gpu_memory()

    os.makedirs(output_dir, exist_ok=True)
    result_file = os.path.join(output_dir, f"quantization_{model_name}_{gpu_name}.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {result_file}")

    return results


def quantization_results_to_csv(results_list, output_path):
    rows = []
    for r in results_list:
        for bench in r.get("benchmarks", []):
            if "error" in bench:
                continue
            row = {
                "model": r["model_name"],
                "gpu": r["gpu_name"],
                "quantization": bench["quantization"],
                "tokens_per_second": bench.get("tokens_per_second_mean", 0),
                "tokens_per_second_std": bench.get("tokens_per_second_std", 0),
                "latency_s": bench.get("latency_mean_s", 0),
                "peak_memory_GB": bench.get("peak_memory_GB", 0),
                "load_time_s": bench.get("load_time_s", 0),
                "load_memory_GB": bench.get("load_memory_GB", 0),
            }
            rows.append(row)

    if rows:
        fieldnames = list(rows[0].keys())
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"CSV saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="LLM Quantization Benchmark Tool")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--gpu-name", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="../results/")
    parser.add_argument("--csv-output", type=str, default="../data/quantization_results.csv")
    args = parser.parse_args()

    result = run_quantization_benchmark(
        model_path=args.model_path,
        model_name=args.model_name,
        gpu_name=args.gpu_name,
        output_dir=args.output_dir,
    )

    quantization_results_to_csv([result], args.csv_output)


if __name__ == "__main__":
    main()
