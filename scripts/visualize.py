#!/usr/bin/env python3
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
os.makedirs(FIG_DIR, exist_ok=True)

COLORS = {
    'RTX 3060': '#4CAF50',
    'RTX 3090': '#FF9800',
    'RTX 4060 Ti': '#2196F3',
    'RTX 4090': '#FF5722',
    'RTX 5090': '#00BCD4',
    'V100-32GB': '#9C27B0',
    'A100-80GB': '#F44336',
    'A100-40GB': '#E91E63',
}

MODEL_COLORS = {
    'Qwen2-1.5B': '#81C784',
    'Phi-3-mini': '#64B5F6',
    'Qwen2-7B': '#FFB74D',
    'Mistral-7B': '#BA68C8',
    'Llama-3-8B': '#E57373',
}

QUANT_COLORS = {
    'fp16': '#2196F3',
    'int8': '#FF9800',
    'int4-nf4': '#4CAF50',
    'gptq-int4': '#E91E63',
    'awq-int4': '#9C27B0',
}

FRAMEWORK_COLORS = {
    'Transformers': '#2196F3',
    'vLLM': '#4CAF50',
    'TensorRT-LLM': '#FF5722',
}

GPUS_ORDER = ['RTX 3060', 'RTX 3090', 'RTX 4060 Ti', 'RTX 4090', 'RTX 5090', 'A100-40GB', 'V100-32GB', 'A100-80GB']
MODELS_ORDER = ['Qwen2-1.5B', 'Phi-3-mini', 'Qwen2-7B', 'Mistral-7B', 'Llama-3-8B']
QUANT_MODELS = ['Qwen2-7B', 'Mistral-7B', 'Llama-3-8B']
QUANT_METHODS = ['fp16', 'int8', 'int4-nf4', 'gptq-int4', 'awq-int4']
QUANT_GPUS = ['RTX 3060', 'RTX 3090', 'RTX 4090', 'RTX 5090', 'A100-40GB', 'A100-80GB']


def fig1_inference_speed_by_gpu():
    df = pd.read_csv(os.path.join(DATA_DIR, "benchmark_fp16.csv"))
    df_medium = df[df['prompt_type'] == 'medium']

    fig, ax = plt.subplots(figsize=(14, 7))
    gpus = [g for g in GPUS_ORDER if g in df_medium['gpu'].unique()]
    models = [m for m in MODELS_ORDER if m in df_medium['model'].unique()]

    x = np.arange(len(gpus))
    n_models = len(models)
    width = 0.8 / n_models

    for i, model in enumerate(models):
        model_data = df_medium[df_medium['model'] == model]
        speeds = []
        errors = []
        for gpu in gpus:
            row = model_data[model_data['gpu'] == gpu]
            if len(row) > 0:
                speeds.append(row['tokens_per_second'].values[0])
                errors.append(row['tokens_per_second_std'].values[0])
            else:
                speeds.append(0)
                errors.append(0)
        ax.bar(x + i * width, speeds, width, label=model,
               color=MODEL_COLORS.get(model, '#999'), yerr=errors, capsize=3, alpha=0.85)

    ax.set_xlabel('GPU', fontsize=13)
    ax.set_ylabel('Inference Speed (tokens/s)', fontsize=13)
    ax.set_title('LLM Inference Speed Comparison Across GPUs (FP16, Medium Prompt)', fontsize=14)
    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(gpus, fontsize=10, rotation=15)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig1_inference_speed_by_gpu.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig2_inference_speed_by_model():
    df = pd.read_csv(os.path.join(DATA_DIR, "benchmark_fp16.csv"))
    df_medium = df[df['prompt_type'] == 'medium']

    fig, ax = plt.subplots(figsize=(14, 7))
    models = [m for m in MODELS_ORDER if m in df_medium['model'].unique()]
    gpus = [g for g in GPUS_ORDER if g in df_medium['gpu'].unique()]

    x = np.arange(len(models))
    n_gpus = len(gpus)
    width = 0.8 / n_gpus

    for i, gpu in enumerate(gpus):
        gpu_data = df_medium[df_medium['gpu'] == gpu]
        speeds = []
        errors = []
        for model in models:
            row = gpu_data[gpu_data['model'] == model]
            if len(row) > 0:
                speeds.append(row['tokens_per_second'].values[0])
                errors.append(row['tokens_per_second_std'].values[0])
            else:
                speeds.append(0)
                errors.append(0)
        ax.bar(x + i * width, speeds, width, label=gpu,
               color=COLORS.get(gpu, '#999'), yerr=errors, capsize=3, alpha=0.85)

    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylabel('Inference Speed (tokens/s)', fontsize=13)
    ax.set_title('Inference Speed Comparison Across Models (FP16, Medium Prompt)', fontsize=14)
    ax.set_xticks(x + width * (n_gpus - 1) / 2)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(fontsize=9, loc='upper right', ncol=2)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig2_inference_speed_by_model.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig3_ttft_comparison():
    df = pd.read_csv(os.path.join(DATA_DIR, "benchmark_fp16.csv"))
    df_medium = df[df['prompt_type'] == 'medium']

    fig, ax = plt.subplots(figsize=(14, 7))
    models = [m for m in MODELS_ORDER if m in df_medium['model'].unique()]
    gpus = [g for g in GPUS_ORDER if g in df_medium['gpu'].unique()]

    x = np.arange(len(models))
    n_gpus = len(gpus)
    width = 0.8 / n_gpus

    for i, gpu in enumerate(gpus):
        gpu_data = df_medium[df_medium['gpu'] == gpu]
        ttfts = []
        errors = []
        for model in models:
            row = gpu_data[gpu_data['model'] == model]
            if len(row) > 0:
                ttfts.append(row['ttft_ms'].values[0])
                errors.append(row['ttft_std_ms'].values[0])
            else:
                ttfts.append(0)
                errors.append(0)
        ax.bar(x + i * width, ttfts, width, label=gpu,
               color=COLORS.get(gpu, '#999'), yerr=errors, capsize=3, alpha=0.85)

    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylabel('Time to First Token (ms)', fontsize=13)
    ax.set_title('TTFT Comparison Across Models and GPUs (FP16)', fontsize=14)
    ax.set_xticks(x + width * (n_gpus - 1) / 2)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(fontsize=9, loc='upper right', ncol=2)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig3_ttft_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig4_memory_usage():
    df = pd.read_csv(os.path.join(DATA_DIR, "benchmark_fp16.csv"))
    df_medium = df[df['prompt_type'] == 'medium']

    fig, ax = plt.subplots(figsize=(10, 7))
    models = [m for m in MODELS_ORDER if m in df_medium['model'].unique()]

    available_gpus = df_medium['gpu'].unique()
    primary_gpu = 'RTX 3090' if 'RTX 3090' in available_gpus else available_gpus[0]
    memory_data = df_medium[df_medium['gpu'] == primary_gpu][['model', 'peak_memory_GB']].drop_duplicates()

    x = np.arange(len(models))
    mem_values = []
    for model in models:
        row = memory_data[memory_data['model'] == model]
        if len(row) > 0:
            mem_values.append(row['peak_memory_GB'].values[0])
        else:
            mem_values.append(0)

    bars = ax.bar(x, mem_values, color=[MODEL_COLORS.get(m, '#999') for m in models], alpha=0.85, width=0.6)

    gpu_lines = {'RTX 3060': 12, 'RTX 3090': 24, 'RTX 4060 Ti': 16, 'RTX 4090': 24, 'RTX 5090': 32, 'A100-40GB': 40, 'A100-80GB': 80}
    for gpu_name, vram in gpu_lines.items():
        if vram <= max(mem_values) * 1.2 if mem_values else 20:
            ax.axhline(y=vram, color=COLORS.get(gpu_name, 'gray'), linestyle='--', alpha=0.7, label=f'{gpu_name} ({vram}GB)')

    for bar, val in zip(bars, mem_values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f'{val:.1f}GB', ha='center', va='bottom', fontsize=10)

    ax.set_xlabel('Model', fontsize=13)
    ax.set_ylabel('Peak GPU Memory Usage (GB)', fontsize=13)
    ax.set_title(f'GPU Memory Usage by Model (FP16, {primary_gpu})', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=11)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig4_memory_usage.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig5_quantization_speedup():
    df = pd.read_csv(os.path.join(DATA_DIR, "quantization_results.csv"))

    available_gpus = [g for g in QUANT_GPUS if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No quantization data available, skipping fig5")
        return

    fig, axes = plt.subplots(1, n_gpus, figsize=(6 * n_gpus, 6))
    if n_gpus == 1:
        axes = [axes]

    models = [m for m in QUANT_MODELS if m in df['model'].unique()]
    quant_methods = [q for q in QUANT_METHODS if q in df['quantization'].unique()]

    for idx, gpu in enumerate(available_gpus):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        x = np.arange(len(models))
        n_qm = len(quant_methods)
        width = 0.8 / n_qm if n_qm > 0 else 0.4

        for j, qm in enumerate(quant_methods):
            speeds = []
            for model in models:
                row = gpu_data[(gpu_data['model'] == model) & (gpu_data['quantization'] == qm)]
                if len(row) > 0:
                    speeds.append(row['tokens_per_second'].values[0])
                else:
                    speeds.append(0)
            ax.bar(x + j * width, speeds, width, label=qm.upper(),
                   color=QUANT_COLORS.get(qm, '#999'), alpha=0.85)

        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Tokens/s', fontsize=11)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.set_xticks(x + width * (n_qm - 1) / 2)
        ax.set_xticklabels(models, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=9)

    fig.suptitle('Inference Speed: Quantization Methods Comparison', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig5_quantization_speedup.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig6_quantization_memory_saving():
    df = pd.read_csv(os.path.join(DATA_DIR, "quantization_results.csv"))

    available_gpus = [g for g in QUANT_GPUS if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No quantization data available, skipping fig6")
        return

    fig, axes = plt.subplots(1, n_gpus, figsize=(6 * n_gpus, 6))
    if n_gpus == 1:
        axes = [axes]

    models = [m for m in QUANT_MODELS if m in df['model'].unique()]
    quant_methods = [q for q in QUANT_METHODS if q in df['quantization'].unique()]

    gpu_vram = {'RTX 3060': 12, 'RTX 3090': 24, 'RTX 4090': 24, 'RTX 5090': 32, 'A100-40GB': 40, 'A100-80GB': 80}

    for idx, gpu in enumerate(available_gpus):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        x = np.arange(len(models))
        n_qm = len(quant_methods)
        width = 0.8 / n_qm if n_qm > 0 else 0.4

        for j, qm in enumerate(quant_methods):
            mems = []
            for model in models:
                row = gpu_data[(gpu_data['model'] == model) & (gpu_data['quantization'] == qm)]
                if len(row) > 0:
                    mems.append(row['peak_memory_GB'].values[0])
                else:
                    mems.append(0)
            ax.bar(x + j * width, mems, width, label=qm.upper(),
                   color=QUANT_COLORS.get(qm, '#999'), alpha=0.85)

        vram_line = gpu_vram.get(gpu, 24)
        ax.axhline(y=vram_line, color='red', linestyle='--', alpha=0.7, label=f'VRAM Limit ({vram_line}GB)')

        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Peak Memory (GB)', fontsize=11)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.set_xticks(x + width * (n_qm - 1) / 2)
        ax.set_xticklabels(models, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)

    fig.suptitle('GPU Memory Usage: Quantization Methods Comparison', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig6_quantization_memory_saving.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig7_prompt_length_impact():
    df = pd.read_csv(os.path.join(DATA_DIR, "benchmark_by_prompt_length.csv"))

    available_gpus = [g for g in GPUS_ORDER if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No prompt length data available, skipping fig7")
        return

    fig, axes = plt.subplots(1, min(n_gpus, 4), figsize=(5 * min(n_gpus, 4), 6))
    if n_gpus == 1:
        axes = [axes]

    prompt_types = ['short', 'medium', 'long']
    prompt_labels = ['Short (50 tokens)', 'Medium (200 tokens)', 'Long (500 tokens)']
    models = ['Qwen2-1.5B', 'Qwen2-7B', 'Llama-3-8B']
    models = [m for m in models if m in df['model'].unique()]

    for idx, gpu in enumerate(available_gpus[:4]):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        x = np.arange(len(models))
        width = 0.25

        for j, (pt, pl) in enumerate(zip(prompt_types, prompt_labels)):
            col = f'tokens_per_second_{pt}'
            if col not in df.columns:
                continue
            speeds = []
            for model in models:
                row = gpu_data[gpu_data['model'] == model]
                if len(row) > 0:
                    speeds.append(row[col].values[0])
                else:
                    speeds.append(0)
            ax.bar(x + j * width, speeds, width, label=pl, alpha=0.85)

        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Tokens/s', fontsize=11)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.set_xticks(x + width)
        ax.set_xticklabels(models, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=9)

    fig.suptitle('Impact of Generation Length on Inference Speed', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig7_prompt_length_impact.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig8_throughput_batch_size():
    df = pd.read_csv(os.path.join(DATA_DIR, "throughput_results.csv"))

    available_gpus = [g for g in GPUS_ORDER if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No throughput data available, skipping fig8")
        return

    fig, axes = plt.subplots(1, n_gpus, figsize=(7 * n_gpus, 6))
    if n_gpus == 1:
        axes = [axes]

    models = [m for m in QUANT_MODELS if m in df['model'].unique()]

    for idx, gpu in enumerate(available_gpus):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        for model in models:
            model_data = gpu_data[gpu_data['model'] == model]
            if len(model_data) > 0:
                ax.plot(model_data['batch_size'], model_data['total_tokens_per_second'],
                        'o-', label=model, linewidth=2, markersize=8)

        ax.set_xlabel('Batch Size', fontsize=12)
        ax.set_ylabel('Total Throughput (tokens/s)', fontsize=12)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.legend(fontsize=10)
        ax.grid(alpha=0.3)

        unique_bs = sorted(df['batch_size'].unique())
        ax.set_xscale('log', base=2)
        ax.set_xticks(unique_bs)
        ax.set_xticklabels([str(bs) for bs in unique_bs])

    fig.suptitle('Throughput vs Batch Size (FP16)', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig8_throughput_batch_size.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig9_framework_comparison():
    df = pd.read_csv(os.path.join(DATA_DIR, "framework_comparison.csv"))

    available_gpus = [g for g in GPUS_ORDER if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No framework comparison data available, skipping fig9")
        return

    fig, axes = plt.subplots(1, n_gpus, figsize=(7 * n_gpus, 6))
    if n_gpus == 1:
        axes = [axes]

    frameworks = ['Transformers', 'vLLM', 'TensorRT-LLM']
    models = [m for m in QUANT_MODELS if m in df['model'].unique()]

    for idx, gpu in enumerate(available_gpus):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        x = np.arange(len(models))
        n_fw = len([fw for fw in frameworks if fw in gpu_data['framework'].unique()])
        width = 0.8 / n_fw if n_fw > 0 else 0.4

        fw_idx = 0
        for fw in frameworks:
            fw_data = gpu_data[gpu_data['framework'] == fw]
            if len(fw_data) == 0:
                continue
            throughputs = []
            for model in models:
                row = fw_data[fw_data['model'] == model]
                if len(row) > 0:
                    col = 'total_throughput_tokens_per_s' if 'total_throughput_tokens_per_s' in row.columns else 'throughput_tokens_per_s'
                    throughputs.append(row[col].values[0])
                else:
                    throughputs.append(0)
            ax.bar(x + fw_idx * width, throughputs, width, label=fw,
                   color=FRAMEWORK_COLORS.get(fw, '#999'), alpha=0.85)
            fw_idx += 1

        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Throughput (tokens/s)', fontsize=12)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.set_xticks(x + width * (fw_idx - 1) / 2)
        ax.set_xticklabels(models, fontsize=10)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Inference Framework Comparison (10 Concurrent Requests)', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig9_framework_comparison.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig10_gpu_cost_performance():
    gpu_specs = pd.read_csv(os.path.join(DATA_DIR, "gpu_specs.csv"))
    benchmark = pd.read_csv(os.path.join(DATA_DIR, "benchmark_fp16.csv"))
    benchmark_medium = benchmark[benchmark['prompt_type'] == 'medium']

    llama_8b = benchmark_medium[benchmark_medium['model'] == 'Llama-3-8B']

    fig, ax1 = plt.subplots(figsize=(10, 7))

    gpus = [g for g in GPUS_ORDER if g in gpu_specs['gpu'].values and g in llama_8b['gpu'].values]
    speeds = []
    prices = []
    bandwidths = []

    for gpu in gpus:
        spec_row = gpu_specs[gpu_specs['gpu'] == gpu]
        bench_row = llama_8b[llama_8b['gpu'] == gpu]

        if len(spec_row) > 0 and len(bench_row) > 0:
            speeds.append(bench_row['tokens_per_second'].values[0])
            prices.append(spec_row['price_rmb'].values[0])
            bandwidths.append(spec_row['memory_bandwidth_GB_s'].values[0])
        else:
            speeds.append(0)
            prices.append(0)
            bandwidths.append(0)

    scatter = ax1.scatter(prices, speeds, c=bandwidths, cmap='YlOrRd',
                          s=200, alpha=0.85, edgecolors='black', linewidth=1.5, zorder=5)

    for i, gpu in enumerate(gpus):
        ax1.annotate(gpu, (prices[i], speeds[i]),
                     textcoords="offset points", xytext=(10, 10),
                     fontsize=10, fontweight='bold')

    cbar = plt.colorbar(scatter, ax=ax1)
    cbar.set_label('Memory Bandwidth (GB/s)', fontsize=11)

    ax1.set_xlabel('GPU Price (RMB)', fontsize=13)
    ax1.set_ylabel('Inference Speed (tokens/s) - Llama-3-8B FP16', fontsize=13)
    ax1.set_title('GPU Cost-Performance Analysis (Llama-3-8B FP16)', fontsize=14)
    ax1.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig10_gpu_cost_performance.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig11_memory_bandwidth_vs_speed():
    gpu_specs = pd.read_csv(os.path.join(DATA_DIR, "gpu_specs.csv"))
    benchmark = pd.read_csv(os.path.join(DATA_DIR, "benchmark_fp16.csv"))
    benchmark_medium = benchmark[benchmark['prompt_type'] == 'medium']

    fig, ax = plt.subplots(figsize=(10, 7))
    models = ['Qwen2-1.5B', 'Phi-3-mini', 'Qwen2-7B', 'Mistral-7B', 'Llama-3-8B']
    models = [m for m in models if m in benchmark_medium['model'].unique()]
    gpus = [g for g in GPUS_ORDER if g in gpu_specs['gpu'].values]

    for model in models:
        model_data = benchmark_medium[benchmark_medium['model'] == model]
        bandwidths = []
        speeds = []
        for gpu in gpus:
            spec_row = gpu_specs[gpu_specs['gpu'] == gpu]
            bench_row = model_data[model_data['gpu'] == gpu]
            if len(spec_row) > 0 and len(bench_row) > 0:
                bandwidths.append(spec_row['memory_bandwidth_GB_s'].values[0])
                speeds.append(bench_row['tokens_per_second'].values[0])

        if bandwidths and speeds:
            ax.plot(bandwidths, speeds, 'o-', label=model, linewidth=2, markersize=8)

    ax.set_xlabel('GPU Memory Bandwidth (GB/s)', fontsize=13)
    ax.set_ylabel('Inference Speed (tokens/s)', fontsize=13)
    ax.set_title('Memory Bandwidth vs Inference Speed (FP16)', fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig11_bandwidth_vs_speed.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig12_model_gpu_compatibility_heatmap():
    df = pd.read_csv(os.path.join(DATA_DIR, "model_gpu_compatibility.csv"))

    all_models = ['Qwen2-1.5B', 'Phi-3-mini', 'Qwen2-7B', 'Mistral-7B', 'Llama-3-8B', 'Llama-3-70B', 'Qwen2-72B']
    all_models = [m for m in all_models if m in df['model'].values]

    config_cols = [c for c in df.columns if c not in ['model', 'params_B', 'fp16_size_GB', 'int8_size_GB', 'int4_size_GB']]
    config_cols = [c for c in config_cols if '3060' not in c.lower()]
    configs = config_cols
    config_labels = [c.replace('_', '\n') for c in configs]

    matrix = np.zeros((len(all_models), len(configs)))
    for i, model in enumerate(all_models):
        row = df[df['model'] == model]
        if len(row) > 0:
            for j, config in enumerate(configs):
                if config in df.columns:
                    val = row[config].values[0]
                    matrix[i][j] = 2 if val == 'Yes' else 0

    fig, ax = plt.subplots(figsize=(max(14, len(configs) * 1.8), 8))
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(['#FFCDD2', '#C8E6C9'])

    im = ax.imshow(matrix, cmap=cmap, aspect='auto')

    ax.set_xticks(np.arange(len(configs)))
    ax.set_yticks(np.arange(len(all_models)))
    ax.set_xticklabels(config_labels, fontsize=10)
    ax.set_yticklabels(all_models, fontsize=12)

    cell_width = 1.0
    for i in range(len(all_models)):
        for j in range(len(configs)):
            if matrix[i][j] == 2:
                ax.add_patch(plt.Rectangle((j - cell_width/2, i - cell_width/2), cell_width, cell_width,
                                           facecolor='#C8E6C9', edgecolor='#4CAF50', linewidth=1.5))
                ax.text(j, i, 'Y', ha='center', va='center', color='#2E7D32', fontsize=16, fontweight='bold')
            else:
                ax.add_patch(plt.Rectangle((j - cell_width/2, i - cell_width/2), cell_width, cell_width,
                                           facecolor='#FFCDD2', edgecolor='#EF5350', linewidth=1.5))
                ax.text(j, i, 'N', ha='center', va='center', color='#C62828', fontsize=16, fontweight='bold')

    ax.set_xlim(-0.5, len(configs) - 0.5)
    ax.set_ylim(len(all_models) - 0.5, -0.5)
    ax.set_title('Model-GPU Compatibility Matrix', fontsize=14, pad=20)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig12_model_gpu_compatibility.png")
    plt.savefig(path, dpi=300)
    plt.close()
    print(f"Saved: {path}")


def fig13_quantization_speedup_ratio():
    df = pd.read_csv(os.path.join(DATA_DIR, "quantization_results.csv"))

    available_gpus = [g for g in QUANT_GPUS if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No quantization data available, skipping fig13")
        return

    fig, axes = plt.subplots(1, n_gpus, figsize=(6 * n_gpus, 6))
    if n_gpus == 1:
        axes = [axes]

    models = [m for m in QUANT_MODELS if m in df['model'].unique()]
    quant_methods = ['int8', 'int4-nf4', 'gptq-int4', 'awq-int4']
    quant_labels = ['INT8', 'INT4-NF4', 'GPTQ-INT4', 'AWQ-INT4']
    quant_methods = [q for q in quant_methods if q in df['quantization'].unique()]

    for idx, gpu in enumerate(available_gpus):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        x = np.arange(len(models))
        n_qm = len(quant_methods)
        width = 0.8 / n_qm if n_qm > 0 else 0.4

        for j, qm in enumerate(quant_methods):
            ql = quant_labels[['int8', 'int4-nf4', 'gptq-int4', 'awq-int4'].index(qm)]
            ratios = []
            for model in models:
                fp16_row = gpu_data[(gpu_data['model'] == model) & (gpu_data['quantization'] == 'fp16')]
                qm_row = gpu_data[(gpu_data['model'] == model) & (gpu_data['quantization'] == qm)]
                if len(fp16_row) > 0 and len(qm_row) > 0:
                    fp16_speed = fp16_row['tokens_per_second'].values[0]
                    qm_speed = qm_row['tokens_per_second'].values[0]
                    ratios.append((qm_speed / fp16_speed - 1) * 100)
                else:
                    ratios.append(0)
            ax.bar(x + j * width, ratios, width, label=ql,
                   color=QUANT_COLORS.get(qm, '#999'), alpha=0.85)

        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Speedup (%)', fontsize=11)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.set_xticks(x + width * (n_qm - 1) / 2)
        ax.set_xticklabels(models, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=9)

    fig.suptitle('Quantization Speedup Ratio vs FP16 Baseline', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig13_quantization_speedup_ratio.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def fig14_memory_saving_ratio():
    df = pd.read_csv(os.path.join(DATA_DIR, "quantization_results.csv"))

    available_gpus = [g for g in QUANT_GPUS if g in df['gpu'].unique()]
    n_gpus = len(available_gpus)
    if n_gpus == 0:
        print("No quantization data available, skipping fig14")
        return

    fig, axes = plt.subplots(1, n_gpus, figsize=(6 * n_gpus, 6))
    if n_gpus == 1:
        axes = [axes]

    models = [m for m in QUANT_MODELS if m in df['model'].unique()]
    quant_methods = ['int8', 'int4-nf4', 'gptq-int4', 'awq-int4']
    quant_labels = ['INT8', 'INT4-NF4', 'GPTQ-INT4', 'AWQ-INT4']
    quant_methods = [q for q in quant_methods if q in df['quantization'].unique()]

    for idx, gpu in enumerate(available_gpus):
        ax = axes[idx]
        gpu_data = df[df['gpu'] == gpu]

        x = np.arange(len(models))
        n_qm = len(quant_methods)
        width = 0.8 / n_qm if n_qm > 0 else 0.4

        for j, qm in enumerate(quant_methods):
            ql = quant_labels[['int8', 'int4-nf4', 'gptq-int4', 'awq-int4'].index(qm)]
            savings = []
            for model in models:
                fp16_row = gpu_data[(gpu_data['model'] == model) & (gpu_data['quantization'] == 'fp16')]
                qm_row = gpu_data[(gpu_data['model'] == model) & (gpu_data['quantization'] == qm)]
                if len(fp16_row) > 0 and len(qm_row) > 0:
                    fp16_mem = fp16_row['peak_memory_GB'].values[0]
                    qm_mem = qm_row['peak_memory_GB'].values[0]
                    savings.append((1 - qm_mem / fp16_mem) * 100)
                else:
                    savings.append(0)
            ax.bar(x + j * width, savings, width, label=ql,
                   color=QUANT_COLORS.get(qm, '#999'), alpha=0.85)

        ax.set_xlabel('Model', fontsize=11)
        ax.set_ylabel('Memory Saving (%)', fontsize=11)
        ax.set_title(f'{gpu}', fontsize=13)
        ax.set_xticks(x + width * (n_qm - 1) / 2)
        ax.set_xticklabels(models, fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=9)

    fig.suptitle('Quantization Memory Saving vs FP16 Baseline', fontsize=14, y=1.02)
    plt.tight_layout()
    path = os.path.join(FIG_DIR, "fig14_memory_saving_ratio.png")
    plt.savefig(path)
    plt.close()
    print(f"Saved: {path}")


def main():
    print("=" * 60)
    print("Generating All Figures for Thesis")
    print("=" * 60)

    fig1_inference_speed_by_gpu()
    fig2_inference_speed_by_model()
    fig3_ttft_comparison()
    fig4_memory_usage()
    fig5_quantization_speedup()
    fig6_quantization_memory_saving()
    fig7_prompt_length_impact()
    fig8_throughput_batch_size()
    fig9_framework_comparison()
    fig10_gpu_cost_performance()
    fig11_memory_bandwidth_vs_speed()
    fig12_model_gpu_compatibility_heatmap()
    fig13_quantization_speedup_ratio()
    fig14_memory_saving_ratio()

    print("\n" + "=" * 60)
    print(f"All figures saved to {FIG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
