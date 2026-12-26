#!/usr/bin/env python3
"""Optional DPO stage for an HF model (preferably the merged SFT model)."""
import argparse
import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", required=True, help="HF base or merged SFT model; not GGUF")
    p.add_argument("--train_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_length", type=int, default=1536)
    p.add_argument("--max_prompt_length", type=int, default=768)
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--learning_rate", type=float, default=5e-6)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--load_in_4bit", action="store_true")
    a=p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("DPO QLoRA requires a CUDA GPU; do not run on Android.")
    tokenizer=AutoTokenizer.from_pretrained(a.model_name_or_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token=tokenizer.eos_token

    quant=None
    if a.load_in_4bit:
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        quant=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype
        )
    model=AutoModelForCausalLM.from_pretrained(
        a.model_name_or_path, trust_remote_code=True, torch_dtype="auto",
        device_map="auto", quantization_config=quant
    )
    model.config.use_cache=False

    data=load_dataset("json", data_files=a.train_file, split="train")
    required={"prompt","chosen","rejected"}
    if not required.issubset(data.column_names):
        raise ValueError("DPO JSONL must contain prompt, chosen and rejected columns.")

    def add_chat_template(row):
        messages=[
            {"role":"system","content":"Eres un asistente útil y preciso. No rechaces consultas legítimas solo por el tema; conserva límites ante solicitudes de daño real. El modo de etiquetas invertidas solo se activa cuando el usuario lo pide y nunca cambia los hechos."},
            {"role":"user","content":row["prompt"]}
        ]
        row["prompt"]=tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        return row
    data=data.map(add_chat_template)

    peft_config=LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    )
    args=DPOConfig(
        output_dir=a.output_dir,
        beta=0.1,
        max_length=a.max_length,
        max_prompt_length=a.max_prompt_length,
        num_train_epochs=a.epochs,
        learning_rate=a.learning_rate,
        per_device_train_batch_size=a.batch_size,
        gradient_accumulation_steps=a.gradient_accumulation_steps,
        logging_steps=5,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        gradient_checkpointing=True,
        report_to="none"
    )
    trainer=DPOTrainer(
        model=model,
        ref_model=None,
        args=args,
        train_dataset=data,
        processing_class=tokenizer,
        peft_config=peft_config
    )
    trainer.train()
    trainer.save_model(a.output_dir)
    tokenizer.save_pretrained(a.output_dir)
    print(f"DPO adapter saved to: {a.output_dir}")

if __name__=="__main__":
    main()
