#!/usr/bin/env python3
import os
import sys
import json
import argparse
from pathlib import Path


MODELS = {
    "Qwen2-1.5B": {
        "hf_id": "Qwen/Qwen2-1.5B",
        "ms_id": "qwen/Qwen2-1.5B",
        "params_B": 1.5,
        "size_GB_fp16": 3.0,
        "category": "small",
    },
    "Phi-3-mini-4k": {
        "hf_id": "microsoft/Phi-3-mini-4k-instruct",
        "ms_id": "AI-ModelScope/Phi-3-mini-4k-instruct",
        "params_B": 3.8,
        "size_GB_fp16": 7.6,
        "category": "small",
    },
    "Llama-3-8B": {
        "hf_id": "meta-llama/Meta-Llama-3-8B",
        "ms_id": "LLM-Research/Meta-Llama-3-8B",
        "params_B": 8.0,
        "size_GB_fp16": 16.0,
        "category": "medium",
    },
    "Qwen2-7B": {
        "hf_id": "Qwen/Qwen2-7B",
        "ms_id": "qwen/Qwen2-7B",
        "params_B": 7.0,
        "size_GB_fp16": 14.0,
        "category": "medium",
    },
    "Mistral-7B-v0.3": {
        "hf_id": "mistralai/Mistral-7B-v0.3",
        "ms_id": "AI-ModelScope/Mistral-7B-v0.3",
        "params_B": 7.2,
        "size_GB_fp16": 14.4,
        "category": "medium",
    },
    "Llama-3-70B": {
        "hf_id": "meta-llama/Meta-Llama-3-70B",
        "ms_id": "LLM-Research/Meta-Llama-3-70B",
        "params_B": 70.0,
        "size_GB_fp16": 140.0,
        "category": "large",
    },
    "Qwen2-72B": {
        "hf_id": "Qwen/Qwen2-72B",
        "ms_id": "qwen/Qwen2-72B",
        "params_B": 72.0,
        "size_GB_fp16": 144.0,
        "category": "large",
    },
}

QUANTIZED_MODELS = {
    "Qwen2-7B-INT8": {
        "base": "Qwen2-7B",
        "method": "bitsandbytes-int8",
        "size_GB": 7.0,
    },
    "Qwen2-7B-INT4-GPTQ": {
        "base": "Qwen2-7B",
        "method": "gptq-int4",
        "hf_id": "Qwen/Qwen2-7B-Instruct-GPTQ-Int4",
        "size_GB": 4.0,
    },
    "Qwen2-7B-INT4-AWQ": {
        "base": "Qwen2-7B",
        "method": "awq-int4",
        "hf_id": "Qwen/Qwen2-7B-Instruct-AWQ",
        "size_GB": 4.0,
    },
    "Llama-3-8B-INT8": {
        "base": "Llama-3-8B",
        "method": "bitsandbytes-int8",
        "size_GB": 8.0,
    },
    "Llama-3-8B-INT4-GPTQ": {
        "base": "Llama-3-8B",
        "method": "gptq-int4",
        "hf_id": "meta-llama/Meta-Llama-3-8B-Instruct-GPTQ-Int4",
        "size_GB": 5.0,
    },
    "Llama-3-8B-INT4-AWQ": {
        "base": "Llama-3-8B",
        "method": "awq-int4",
        "hf_id": "casperhansen/llama-3-8b-instruct-awq",
        "size_GB": 5.0,
    },
}


def download_from_hf(model_id, save_dir, token=None):
    from huggingface_hub import snapshot_download
    kwargs = {"repo_id": model_id, "local_dir": save_dir}
    if token:
        kwargs["token"] = token
    print(f"Downloading {model_id} from Hugging Face...")
    snapshot_download(**kwargs)
    print(f"Downloaded to {save_dir}")


def download_from_ms(model_id, save_dir):
    from modelscope import snapshot_download as ms_download
    print(f"Downloading {model_id} from ModelScope...")
    ms_download(model_id, cache_dir=save_dir)
    print(f"Downloaded to {save_dir}")


def download_model(name, source="hf", save_base="./models", token=None):
    if name not in MODELS:
        print(f"Unknown model: {name}")
        print(f"Available models: {list(MODELS.keys())}")
        return None

    model_info = MODELS[name]
    save_dir = os.path.join(save_base, name)
    os.makedirs(save_dir, exist_ok=True)

    if source == "hf":
        download_from_hf(model_info["hf_id"], save_dir, token)
    elif source == "ms":
        download_from_ms(model_info["ms_id"], save_dir)
    else:
        print(f"Unknown source: {source}. Use 'hf' or 'ms'.")

    return save_dir


def list_models():
    print("\n" + "=" * 80)
    print("Available Models for Benchmarking")
    print("=" * 80)

    print("\n[Original Models]")
    print(f"{'Name':<25} {'Params(B)':<12} {'FP16 Size(GB)':<15} {'Category':<10}")
    print("-" * 65)
    for name, info in MODELS.items():
        print(f"{name:<25} {info['params_B']:<12} {info['size_GB_fp16']:<15} {info['category']:<10}")

    print("\n[Quantized Models]")
    print(f"{'Name':<30} {'Method':<20} {'Size(GB)':<10} {'Base Model':<15}")
    print("-" * 75)
    for name, info in QUANTIZED_MODELS.items():
        print(f"{name:<30} {info['method']:<20} {info['size_GB']:<10} {info['base']:<15}")

    print("\n[GPU VRAM Requirements]")
    gpu_vram = {"RTX 3060": 12, "RTX 3090": 24, "RTX 4060 Ti": 16, "RTX 4090": 24, "A100-40GB": 40, "A100-80GB": 80, "V100-32GB": 32}
    print(f"{'Model':<25} {'FP16':<10} {'INT8':<10} {'INT4':<10} | {'RTX3060':<10} {'RTX3090':<10} {'RTX4090':<10} {'A100-40':<10}")
    print("-" * 115)
    for name, info in MODELS.items():
        fp16 = info["size_GB_fp16"]
        int8 = round(fp16 / 2, 1)
        int4 = round(fp16 / 4, 1)
        rtx3060 = "✓" if int4 <= 12 else ("INT4" if int8 <= 12 else "✗")
        rtx3090 = "✓" if fp16 <= 24 else ("INT8" if int8 <= 24 else ("INT4" if int4 <= 24 else "✗"))
        rtx4090 = "✓" if fp16 <= 24 else ("INT8" if int8 <= 24 else ("INT4" if int4 <= 24 else "✗"))
        a100_40 = "✓" if fp16 <= 40 else ("INT8" if int8 <= 40 else "✗")
        print(f"{name:<25} {fp16:<10} {int8:<10} {int4:<10} | {rtx3060:<10} {rtx3090:<10} {rtx4090:<10} {a100_40:<10}")


def main():
    parser = argparse.ArgumentParser(description="Model Download & Management Tool")
    parser.add_argument("--list", action="store_true", help="List all available models")
    parser.add_argument("--download", type=str, help="Download specific model")
    parser.add_argument("--source", type=str, default="hf", choices=["hf", "ms"], help="Download source")
    parser.add_argument("--save-dir", type=str, default="./models", help="Base directory for model storage")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face token")
    args = parser.parse_args()

    if args.list:
        list_models()
    elif args.download:
        download_model(args.download, args.source, args.save_dir, args.token)
    else:
        list_models()


if __name__ == "__main__":
    main()
