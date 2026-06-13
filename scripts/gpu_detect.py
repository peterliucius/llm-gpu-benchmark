#!/usr/bin/env python3
import subprocess
import json
import os
import sys
from datetime import datetime


def run_cmd(cmd):
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        return result.stdout.strip()
    except Exception as e:
        return f"Error: {e}"


def detect_gpu_info():
    info = {}
    nvidia_smi = run_cmd("nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used,driver_version,pci.bus_id,compute_cap --format=csv,noheader,nounits")
    if "Error" in nvidia_smi or not nvidia_smi:
        print("[WARNING] nvidia-smi not available or no GPU detected")
        return None

    gpus = []
    for line in nvidia_smi.split("\n"):
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7:
            gpu = {
                "name": parts[0],
                "memory_total_MB": float(parts[1]),
                "memory_free_MB": float(parts[2]),
                "memory_used_MB": float(parts[3]),
                "driver_version": parts[4],
                "pci_bus_id": parts[5],
                "compute_capability": parts[6],
            }
            gpu["memory_total_GB"] = round(gpu["memory_total_MB"] / 1024, 2)
            gpu["memory_free_GB"] = round(gpu["memory_free_MB"] / 1024, 2)
            gpu["memory_used_GB"] = round(gpu["memory_used_MB"] / 1024, 2)
            gpus.append(gpu)

    info["gpus"] = gpus
    info["gpu_count"] = len(gpus)
    return info


def detect_cuda_info():
    cuda = {}
    nvcc = run_cmd("nvcc --version")
    if nvcc and "Error" not in nvcc:
        for line in nvcc.split("\n"):
            if "release" in line.lower():
                cuda["nvcc_version"] = line.strip()
                break
    else:
        cuda["nvcc_version"] = "Not found"

    cuda_home = os.environ.get("CUDA_HOME", os.environ.get("CUDA_PATH", "Not set"))
    cuda["cuda_home"] = cuda_home

    cudnn = run_cmd("whereis cudnn") or run_cmd("find /usr -name 'cudnn_version.h' 2>/dev/null | head -1")
    cuda["cudnn_info"] = cudnn if cudnn else "Not found"

    return cuda


def detect_python_info():
    py = {}
    py["version"] = run_cmd("python3 --version")
    py["pip_version"] = run_cmd("pip3 --version")

    packages = [
        "torch", "transformers", "accelerate", "bitsandbytes",
        "vllm", "auto-gptq", "awq", "sentencepiece", "tokenizers",
        "datasets", "scipy", "numpy", "pandas", "matplotlib", "seaborn",
        "GPUtil", "psutil", "pynvml"
    ]
    py["packages"] = {}
    for pkg in packages:
        pkg_import = pkg.replace("-", "_")
        ver = run_cmd(f"python3 -c 'import {pkg_import}; print({pkg_import}.__version__)' 2>/dev/null")
        if not ver or "Error" in ver:
            ver = run_cmd(f"pip3 show {pkg} 2>/dev/null | grep Version | cut -d' ' -f2")
        py["packages"][pkg] = ver if ver and "Error" not in ver else "Not installed"

    torch_cuda = run_cmd("python3 -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null")
    py["torch_cuda_available"] = torch_cuda == "True"

    if py["torch_cuda_available"]:
        torch_devices = run_cmd("python3 -c 'import torch; print(torch.cuda.device_count())' 2>/dev/null")
        py["torch_device_count"] = int(torch_devices) if torch_devices.isdigit() else 0
        torch_name = run_cmd("python3 -c 'import torch; print(torch.cuda.get_device_name(0))' 2>/dev/null")
        py["torch_device_name"] = torch_name

    return py


def detect_system_info():
    sys_info = {}
    sys_info["os"] = run_cmd("cat /etc/os-release | grep PRETTY_NAME | cut -d'\"' -f2")
    sys_info["kernel"] = run_cmd("uname -r")
    sys_info["cpu"] = run_cmd("lscpu | grep 'Model name' | cut -d':' -f2").strip()
    sys_info["cpu_cores"] = run_cmd("nproc")
    mem = run_cmd("free -g | grep Mem | awk '{print $2}'")
    sys_info["memory_GB"] = mem if mem else "Unknown"
    sys_info["hostname"] = run_cmd("hostname")
    return sys_info


def main():
    print("=" * 60)
    print("GPU Environment Detection Report")
    print(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    sys_info = detect_system_info()
    print("\n[System Information]")
    for k, v in sys_info.items():
        print(f"  {k}: {v}")

    gpu_info = detect_gpu_info()
    if gpu_info:
        print(f"\n[GPU Information] ({gpu_info['gpu_count']} GPU(s) detected)")
        for i, gpu in enumerate(gpu_info["gpus"]):
            print(f"\n  GPU {i}: {gpu['name']}")
            print(f"    VRAM Total: {gpu['memory_total_GB']} GB ({gpu['memory_total_MB']} MB)")
            print(f"    VRAM Free:  {gpu['memory_free_GB']} GB ({gpu['memory_free_MB']} MB)")
            print(f"    VRAM Used:  {gpu['memory_used_GB']} GB ({gpu['memory_used_MB']} MB)")
            print(f"    Driver:     {gpu['driver_version']}")
            print(f"    Compute Cap: {gpu['compute_capability']}")
            print(f"    PCI Bus:    {gpu['pci_bus_id']}")

    cuda_info = detect_cuda_info()
    print("\n[CUDA Information]")
    for k, v in cuda_info.items():
        print(f"  {k}: {v}")

    py_info = detect_python_info()
    print("\n[Python Environment]")
    print(f"  Python: {py_info['version']}")
    print(f"  PyTorch CUDA: {py_info.get('torch_cuda_available', False)}")
    if py_info.get('torch_cuda_available'):
        print(f"  Torch Devices: {py_info.get('torch_device_count', 0)}")
        print(f"  Torch Device Name: {py_info.get('torch_device_name', 'N/A')}")

    print("\n[Installed Packages]")
    for pkg, ver in py_info["packages"].items():
        status = "✓" if ver != "Not installed" else "✗"
        print(f"  {status} {pkg}: {ver}")

    report = {
        "timestamp": datetime.now().isoformat(),
        "system": sys_info,
        "gpu": gpu_info,
        "cuda": cuda_info,
        "python": py_info,
    }

    output_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "gpu_environment.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[Report saved to {output_path}]")

    return report


if __name__ == "__main__":
    main()
