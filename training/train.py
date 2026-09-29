import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from datasets import load_dataset

# Configuration - Smoke Test
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
OUTPUT_DIR = "./qwen-smoke-test-lora"
DATASET_PATH = "./smoke_test_data.jsonl"
MAX_SEQ_LENGTH = 512 # Reduced for smoke test

def main():
    print(f"--- STARTING QLORA SMOKE TEST ---")
    print(f"Loading tokenizer {MODEL_ID}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model {MODEL_ID} in 4-bit NF4...")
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

    # QLoRA configuration - Minimal for smoke test
    peft_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"], # Reduced targets
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    print(f"Loading dataset from {DATASET_PATH}...")
    try:
        dataset = load_dataset("json", data_files=DATASET_PATH, split="train")
        # Duplicate to get enough steps for the smoke test (since we only have 10 rows)
        dataset = dataset.select([i % len(dataset) for i in range(100)])
    except Exception as e:
        print(f"Could not load dataset. Error: {e}")
        return

    # Training Arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        optim="paged_adamw_32bit",
        save_steps=25,
        logging_steps=5,
        learning_rate=2e-4,
        max_steps=25, # Strict limit for smoke test
        bf16=True, 
        report_to="none", # Disable mlflow for smoke test to avoid setup overhead
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting smoke test training...")
    trainer.train()
    
    print(f"Saving adapter to {OUTPUT_DIR}...")
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print("--- SMOKE TEST COMPLETE ---")
    print(f"Adapter saved successfully to {OUTPUT_DIR}.")
    print("You can now verify inference loading the base model and this adapter.")

if __name__ == "__main__":
    main()
