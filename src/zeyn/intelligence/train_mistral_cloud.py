"""
ZEYN Intelligence V3 — Cloud Training Script for Mistral QLoRA.
Self-contained, production-grade SFT training script for cloud CUDA environments (Google Colab, RunPod, Lambda Labs).

Dependencies:
pip install torch transformers datasets trl peft bitsandbytes accelerate

Usage:
python train_mistral_cloud.py --base_model mistralai/Mistral-7B-Instruct-v0.3
"""

import argparse
import json
import os
import sys

def parse_args():
    parser = argparse.ArgumentParser(description="ZEYN Intelligence V3 Cloud SFT Trainer")
    parser.add_argument("--base_model", type=str, default="mistralai/Mistral-7B-Instruct-v0.3", help="Base HuggingFace model path")
    parser.add_argument("--train_file", type=str, default="mistral_sft_train.jsonl")
    parser.add_argument("--val_file", type=str, default="mistral_sft_validation.jsonl")
    parser.add_argument("--output_dir", type=str, default="zeyn_intelligence_mistral_lora_v3")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--save_steps", type=int, default=50)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Path to checkpoint folder or 'true' to auto-resume from latest in output_dir")
    return parser.parse_args()

def main():
    args = parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig

    if not torch.cuda.is_available():
        print("CRITICAL: CUDA GPU is not available on this host. QLoRA training requires an NVIDIA CUDA accelerator.")
        sys.exit(1)

    print("=" * 80)
    print(f"STARTING ZEYN INTELLIGENCE V3 QLoRA TRAINING ON {torch.cuda.get_device_name(0)}")
    print(f"Base Model:       {args.base_model}")
    print(f"Train Dataset:    {args.train_file}")
    print(f"Val Dataset:      {args.val_file}")
    print(f"Output Directory: {args.output_dir}")
    print("=" * 80)

    # 1. 4-bit Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # 2. Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # 3. Model
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model = prepare_model_for_kbit_training(model)

    # 4. LoRA Config
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    # 5. Datasets
    raw_train = load_dataset("json", data_files=args.train_file, split="train")
    raw_val = load_dataset("json", data_files=args.val_file, split="train")

    def format_chat(sample):
        raw_msgs = sample["messages"]
        merged = []
        for m in raw_msgs:
            if merged and merged[-1]["role"] == m["role"]:
                merged[-1]["content"] += "\n" + m["content"]
            else:
                merged.append({"role": m["role"], "content": m["content"]})
        return {"text": tokenizer.apply_chat_template(merged, tokenize=False)}

    train_data = raw_train.map(format_chat)
    val_data = raw_val.map(format_chat)

    # Ensure all trainable parameters are in float32 to prevent BFloat16 GradScaler issues on T4
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.to(torch.float32)

    # 6. SFT Configuration
    sft_kwargs = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 20,
        "logging_steps": 10,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "optim": "paged_adamw_8bit",
        "weight_decay": 0.01,
        "fp16": False,
        "bf16": False,
        "report_to": "none",
        "dataset_text_field": "text",
    }
    try:
        training_args = SFTConfig(**sft_kwargs, max_length=2048)
    except TypeError:
        training_args = SFTConfig(**sft_kwargs, max_seq_length=2048)

    # 7. Trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=val_data,
        peft_config=peft_config,
        args=training_args,
    )

    resume_target = None
    if args.resume_from_checkpoint:
        resume_target = True if args.resume_from_checkpoint.lower() == "true" else args.resume_from_checkpoint

    print("\nBeginning training loop...")
    trainer.train(resume_from_checkpoint=resume_target)

    print(f"\nSaving adapter weights and tokenizer to {args.output_dir}...")
    trainer.model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("Training run completed successfully.")

if __name__ == "__main__":
    main()
