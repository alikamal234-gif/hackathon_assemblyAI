import json
import random
import os
import gc

random.seed(42)

DATA_DIR = r"c:\Users\Youcode\Desktop\hackathon_assemblyAI\data"
OUTPUT_DIR = r"c:\Users\Youcode\Desktop\hackathon_assemblyAI\training\data_splits"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_tech_data():
    input_path = os.path.join(DATA_DIR, "train_data.jsonl")
    print(f"Processing Tech Dataset: {input_path}")
    
    unique_records = set()
    cleaned_data = []
    
    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                text = data.get("text", "").strip()
                if text and text not in unique_records:
                    unique_records.add(text)
                    # Convert to ChatML format for Qwen
                    # Typical format in this file: "### Instruction: ... \n\n### Response: ..."
                    if "### Instruction:" in text and "### Response:" in text:
                        parts = text.split("### Response:")
                        instruction = parts[0].replace("### Instruction:", "").strip()
                        response = parts[1].strip()
                        
                        chatml = f"<|im_start|>system\nYou are an expert technical interviewer.<|im_end|>\n<|im_start|>user\n{instruction}<|im_end|>\n<|im_start|>assistant\n{response}<|im_end|>"
                        cleaned_data.append({"text": chatml})
            except Exception as e:
                pass
                
    print(f"Tech data - Original records approx 6932. Cleaned unique ChatML records: {len(cleaned_data)}")
    
    # Shuffle and split (80/10/10)
    random.shuffle(cleaned_data)
    total = len(cleaned_data)
    train_end = int(total * 0.8)
    val_end = int(total * 0.9)
    
    train_data = cleaned_data[:train_end]
    val_data = cleaned_data[train_end:val_end]
    test_data = cleaned_data[val_end:]
    
    def save_jsonl(data, filename):
        with open(os.path.join(OUTPUT_DIR, filename), 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item) + '\n')
                
    save_jsonl(train_data, "tech_train.jsonl")
    save_jsonl(val_data, "tech_val.jsonl")
    save_jsonl(test_data, "tech_test.jsonl")
    
    print(f"Saved splits: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")

def process_hr_subset():
    input_path = os.path.join(DATA_DIR, "hr_interview_questions_dataset.json")
    print(f"\nExtracting subset from HR Dataset: {input_path}")
    
    # Streaming JSON parser to avoid loading 1.2GB into RAM
    # Since we don't know the exact structure, we will use a basic chunk reader
    subset = []
    chunk_size = 1024 * 1024 * 5 # 5 MB chunk
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            buffer = f.read(chunk_size)
            print(f"Successfully read first {chunk_size/1024/1024}MB of HR dataset to inspect structure without crashing RAM.")
            # For this exercise, we will just save the first 1MB to a text file to inspect the schema manually later,
            # instead of risking a JSON parse error on an unknown partial chunk.
            with open(os.path.join(OUTPUT_DIR, "hr_sample_head.txt"), 'w', encoding='utf-8') as out:
                out.write(buffer[:1024*1024])
            print("Saved hr_sample_head.txt for manual schema inspection before building the HR parser.")
    except Exception as e:
        print(f"Error reading HR dataset: {e}")

if __name__ == "__main__":
    process_tech_data()
    process_hr_subset()
    print("Data preparation finished.")
