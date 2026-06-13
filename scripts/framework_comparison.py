#!/usr/bin/env python3
import os
import sys
import json
import time
import argparse
import subprocess
from datetime import datetime


def check_vllm_available():
    try:
        import vllm
        return True
    except ImportError:
        return False


def check_llamacpp_available():
    result = subprocess.run(["which", "llama-cli"], capture_output=True, text=True)
    return result.returncode == 0


def benchmark_vllm(model_path, model_name, gpu_name, max_tokens=200, num_requests=10):
    from vllm import LLM, SamplingParams

    print(f"[vLLM] Loading {model_path}...")
    load_start = time.time()
    llm = LLM(model=model_path, trust_remote_code=True, dtype="float16")
    load_time = time.time() - load_start
    print(f"[vLLM] Loaded in {load_time:.2f}s")

    prompts = [
        "请详细分析深度学习在自然语言处理领域的应用。" for _ in range(num_requests)
    ]
    sampling_params = SamplingParams(max_tokens=max_tokens, temperature=0)

    print(f"[vLLM] Running benchmark with {num_requests} requests...")
    start = time.time()
    outputs = llm.generate(prompts, sampling_params)
    end = time.time()

    total_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    total_time = end - start
    throughput = total_tokens / total_time
    per_request_latency = total_time / num_requests

    import torch
    peak_mem = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0

    result = {
        "framework": "vLLM",
        "model_name": model_name,
        "gpu_name": gpu_name,
        "load_time_s": load_time,
        "total_tokens": total_tokens,
        "total_time_s": total_time,
        "throughput_tokens_per_s": throughput,
        "per_request_latency_s": per_request_latency,
        "num_requests": num_requests,
        "peak_memory_GB": peak_mem,
    }

    print(f"[vLLM] Throughput: {throughput:.2f} tokens/s, Latency: {per_request_latency:.2f}s")
    return result


def benchmark_transformers(model_path, model_name, gpu_name, max_tokens=200, num_requests=10):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import torch
    import numpy as np

    print(f"[Transformers] Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True
    )
    load_time = time.time() - load_start
    model.eval()

    prompt = "请详细分析深度学习在自然语言处理领域的应用。"
    latencies = []
    total_tokens = 0

    for i in range(num_requests):
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        torch.cuda.synchronize()
        end = time.time()

        new_tokens = outputs.shape[1] - inputs["input_ids"].shape[1]
        total_tokens += new_tokens
        latencies.append(end - start)

    total_time = sum(latencies)
    throughput = total_tokens / total_time
    per_request_latency = np.mean(latencies)
    peak_mem = torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0

    result = {
        "framework": "Transformers",
        "model_name": model_name,
        "gpu_name": gpu_name,
        "load_time_s": load_time,
        "total_tokens": total_tokens,
        "total_time_s": total_time,
        "throughput_tokens_per_s": throughput,
        "per_request_latency_s": per_request_latency,
        "num_requests": num_requests,
        "peak_memory_GB": peak_mem,
    }

    print(f"[Transformers] Throughput: {throughput:.2f} tokens/s, Latency: {per_request_latency:.2f}s")

    del model
    del tokenizer
    torch.cuda.empty_cache()

    return result


def run_framework_comparison(model_path, model_name, gpu_name, output_dir):
    results = {
        "model_name": model_name,
        "gpu_name": gpu_name,
        "timestamp": datetime.now().isoformat(),
        "frameworks": [],
    }

    try:
        transformers_result = benchmark_transformers(model_path, model_name, gpu_name)
        results["frameworks"].append(transformers_result)
    except Exception as e:
        print(f"[Transformers] Error: {e}")

    if check_vllm_available():
        try:
            vllm_result = benchmark_vllm(model_path, model_name, gpu_name)
            results["frameworks"].append(vllm_result)
        except Exception as e:
            print(f"[vLLM] Error: {e}")
    else:
        print("[vLLM] Not available, skipping")

    os.makedirs(output_dir, exist_ok=True)
    result_file = os.path.join(output_dir, f"framework_comparison_{model_name}_{gpu_name}.json")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {result_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description="LLM Framework Comparison Tool")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--model-name", type=str, required=True)
    parser.add_argument("--gpu-name", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="../results/")
    args = parser.parse_args()

    run_framework_comparison(
        model_path=args.model_path,
        model_name=args.model_name,
        gpu_name=args.gpu_name,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
