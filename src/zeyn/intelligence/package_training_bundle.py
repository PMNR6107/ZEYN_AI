"""
Packages the ZEYN Intelligence V3 training dataset, configuration, and cloud execution script
into a single, clean uploadable bundle: data/intelligence_v3/zeyn_v3_training_bundle.zip.
"""

import os
import zipfile

def package_bundle():
    bundle_path = "data/intelligence_v3/zeyn_v3_training_bundle.zip"
    files_to_pack = [
        ("data/intelligence_v3/sft/mistral_sft_train.jsonl", "mistral_sft_train.jsonl"),
        ("data/intelligence_v3/sft/mistral_sft_validation.jsonl", "mistral_sft_validation.jsonl"),
        ("data/intelligence_v3/training_config.json", "training_config.json"),
        ("src/zeyn/intelligence/train_mistral_cloud.py", "train_mistral_cloud.py")
    ]

    readme_content = """# ZEYN INTELLIGENCE V3 — CLOUD QLoRA TRAINING GUIDE

## 1. Quickstart on Google Colab (Free T4 or Pro A100)
1. Open Google Colab (https://colab.research.google.com).
2. Set Runtime -> Change runtime type -> Hardware accelerator: **GPU** (T4 or A100).
3. Upload `zeyn_v3_training_bundle.zip` to Colab and unzip:
   ```bash
   !unzip zeyn_v3_training_bundle.zip
   ```
4. Install training dependencies:
   ```bash
   !pip install -q torch transformers datasets trl peft bitsandbytes accelerate
   ```
5. Run the training script:
   ```bash
   !python train_mistral_cloud.py \\
       --base_model mistralai/Mistral-7B-Instruct-v0.3 \\
       --train_file mistral_sft_train.jsonl \\
       --val_file mistral_sft_validation.jsonl \\
       --output_dir zeyn_intelligence_mistral_lora_v3 \\
       --epochs 3 \\
       --lr 2e-4 \\
       --batch_size 4 \\
       --grad_accum 4 \\
       --lora_r 16 \\
       --lora_alpha 32 \\
       --lora_dropout 0.05
   ```
6. Download the resulting `zeyn_intelligence_mistral_lora_v3` folder (or zip it: `!zip -r adapter.zip zeyn_intelligence_mistral_lora_v3`)
   and place it into `models/checkpoints/zeyn_intelligence_mistral_lora_v3` in your ZEYN project.

## 2. Quickstart on RunPod / Lambda Labs (RTX 4090 / A10G / A100)
Run the exact same commands in your terminal. Training will complete in ~35–45 minutes.
"""

    with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for src_path, arc_name in files_to_pack:
            if os.path.exists(src_path):
                zf.write(src_path, arcname=arc_name)
                print(f"Added {src_path} as {arc_name}")
            else:
                print(f"Warning: {src_path} not found")
        zf.writestr("README.md", readme_content)
        print("Added README.md")

    size_mb = os.path.getsize(bundle_path) / (1024 * 1024)
    print(f"\nBundle created: {bundle_path} ({size_mb:.2f} MB)")

if __name__ == "__main__":
    package_bundle()
