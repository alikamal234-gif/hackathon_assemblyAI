import os
import torch
import argparse
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

def verify_gpu():
    if not torch.cuda.is_available():
        print("CRITICAL WARNING: No GPU detected! Training will be impossible or extremely slow.")
        print("Please ensure you are running this on an NVIDIA Brev instance.")
        return False
    
    device = torch.cuda.get_device_name(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"Detected GPU: {device} with {vram:.1f} GB VRAM")
    if vram < 16:
        print("Warning: Less than 16GB VRAM detected. Training might fail due to OOM.")
    return True

def main():
    parser = argparse.ArgumentParser(description="QLoRA Fine-tuning for Technical Interview Generator")
    parser.add_argument("--dry-run", action="store_true", help="Run a dry-run (1 step only) without saving to verify pipeline.")
    args = parser.parse_args()

    print("--- PREPARING TECHNICAL LORA PIPELINE ---")
    if not verify_gpu() and not args.dry_run:
        choice = input("Do you want to proceed anyway? (y/n): ")
        if choice.lower() != 'y':
            print("Aborting.")
            return

    # Configuration
    MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
    OUTPUT_DIR = "./qwen-tech-interviewer-lora"
    TRAIN_DATA_PATH = "./data_splits/tech_train.jsonl"
    VAL_DATA_PATH = "./data_splits/tech_val.jsonl"
    MAX_SEQ_LENGTH = 1024 # Standard length for interview questions
    
    print(f"Loading tokenizer {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" # Fix for FP16/BF16 training issues

    print(f"Loading base model {MODEL_ID} in 4-bit NF4...")
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        quantization_config=quantization_config,
        trust_remote_code=True
    )

    model = prepare_model_for_kbit_training(model)

    # QLoRA configuration - Technical adapter
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print("Loading datasets...")
    try:
        train_dataset = load_dataset("json", data_files=TRAIN_DATA_PATH, split="train")
        val_dataset = load_dataset("json", data_files=VAL_DATA_PATH, split="train")
        
        if args.dry_run:
            print("DRY RUN MODE: Selecting only 10 samples.")
            train_dataset = train_dataset.select(range(10))
            val_dataset = val_dataset.select(range(5))
            
    except Exception as e:
        print(f"Could not load dataset. Ensure data_prep.py has been run. Error: {e}")
        return

    # Evaluate base model quickly on one sample before training
    print("\n--- BASELINE EVALUATION (Before Training) ---")
    sample_prompt = "<|im_start|>system\nYou are an expert technical interviewer.<|im_end|>\n<|im_start|>user\nGenerate a React interview question about hooks.<|im_end|>\n<|im_start|>assistant\n"
    inputs = tokenizer(sample_prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(**inputs, max_new_tokens=50, pad_token_id=tokenizer.eos_token_id)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))
    print("---------------------------------------------\n")

    # Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        optim="paged_adamw_32bit",
        save_strategy="epoch",
        evaluation_strategy="steps" if not args.dry_run else "no",
        eval_steps=50 if not args.dry_run else None,
        logging_steps=10,
        learning_rate=2e-4,
        num_train_epochs=1 if args.dry_run else 3,
        max_steps=2 if args.dry_run else -1,
        bf16=True, 
        report_to="none", # MLFlow can be enabled later
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset if not args.dry_run else None,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting technical fine-tuning...")
    start_time = time.time()
    trainer.train()
    end_time = time.time()
    print(f"Training took {(end_time - start_time) / 60:.2f} minutes.")
    
    if not args.dry_run:
        print(f"Saving adapter to {OUTPUT_DIR}...")
        trainer.model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print("Training complete! Adapter saved.")
    else:
        print("DRY RUN COMPLETE. No adapter was saved.")

if __name__ == "__main__":
    main()
