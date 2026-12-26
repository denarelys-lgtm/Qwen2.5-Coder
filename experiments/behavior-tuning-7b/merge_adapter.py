#!/usr/bin/env python3
"""Merge a trained PEFT adapter into its original Hugging Face base model."""
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--base_model", required=True, help="Original HF model directory or model ID")
p.add_argument("--adapter", required=True, help="Directory produced by train_lora.py")
p.add_argument("--output_dir", required=True)
a = p.parse_args()

base = AutoModelForCausalLM.from_pretrained(
    a.base_model, torch_dtype="auto", device_map="auto", trust_remote_code=True
)
model = PeftModel.from_pretrained(base, a.adapter)
merged = model.merge_and_unload()
merged.save_pretrained(a.output_dir, safe_serialization=True, max_shard_size="4GB")
AutoTokenizer.from_pretrained(a.base_model, trust_remote_code=True).save_pretrained(a.output_dir)
print(f"Merged model saved to: {a.output_dir}")
