#!/usr/bin/env python3
"""Convert Mistral-7B .bin checkpoints to .safetensors format."""
import os
import torch
from safetensors.torch import save_file
from collections import OrderedDict

MODEL_DIR = "/mnt/yigoudamoxin/models/Mistral-7B"

def convert():
    index_file = os.path.join(MODEL_DIR, "pytorch_model.bin.index.json")
    if not os.path.exists(index_file):
        print("No index file found, checking for single file...")
        single_file = os.path.join(MODEL_DIR, "pytorch_model.bin")
        if os.path.exists(single_file):
            print(f"Loading {single_file}...")
            state_dict = torch.load(single_file, map_location="cpu", weights_only=False)
            out_path = os.path.join(MODEL_DIR, "model.safetensors")
            save_file(state_dict, out_path)
            print(f"Saved {out_path}")
            os.remove(single_file)
        return

    import json
    with open(index_file) as f:
        index = json.load(f)

    weight_map = index.get("weight_map", {})

    shard_files = set(weight_map.values())
    total_tensors = 0

    for shard_file in sorted(shard_files):
        shard_path = os.path.join(MODEL_DIR, shard_file)
        safetensors_path = shard_path.replace(".bin", ".safetensors")

        if os.path.exists(safetensors_path):
            print(f"Skipping {safetensors_path} (already exists)")
            continue

        print(f"Loading {shard_path}...")
        state_dict = torch.load(shard_path, map_location="cpu", weights_only=False)

        print(f"Saving {safetensors_path} ({len(state_dict)} tensors)...")
        save_file(state_dict, safetensors_path)
        total_tensors += len(state_dict)

        print(f"  Done, removing {shard_path}")
        os.remove(shard_path)

    print(f"\nTotal tensors converted: {total_tensors}")

    new_index = {}
    new_weight_map = {}
    new_shard_files = set()
    for key, old_shard in weight_map.items():
        new_shard = old_shard.replace(".bin", ".safetensors")
        new_weight_map[key] = new_shard
        new_shard_files.add(new_shard)

    new_index["metadata"] = index.get("metadata", {})
    new_index["weight_map"] = new_weight_map

    new_index_path = os.path.join(MODEL_DIR, "model.safetensors.index.json")
    with open(new_index_path, "w") as f:
        json.dump(new_index, f, indent=2)
    print(f"Saved {new_index_path}")

    old_index_path = os.path.join(MODEL_DIR, "pytorch_model.bin.index.json")
    if os.path.exists(old_index_path):
        os.remove(old_index_path)
        print(f"Removed {old_index_path}")

    print("\nConversion complete!")

if __name__ == "__main__":
    convert()
