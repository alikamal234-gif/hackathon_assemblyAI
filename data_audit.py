import os
import json
import pandas as pd

DATA_DIR = r"c:\Users\Youcode\Desktop\hackathon_assemblyAI\data"
REPORT_FILE = r"c:\Users\Youcode\Desktop\hackathon_assemblyAI\data_audit_results.json"

def audit_datasets():
    report = {}
    
    # 1. HR Interview Dataset (hr_interview_questions_dataset.json - 1.2GB)
    hr_path = os.path.join(DATA_DIR, "hr_interview_questions_dataset.json")
    print(f"Auditing HR Dataset: {hr_path}")
    if os.path.exists(hr_path):
        try:
            # Load a chunk or the whole thing if RAM allows (1.2GB JSON might take 3-4GB RAM)
            with open(hr_path, 'r', encoding='utf-8') as f:
                # Let's try parsing it with pandas
                df_hr = pd.read_json(hr_path)
                report["hr_dataset"] = {
                    "size_mb": os.path.getsize(hr_path) / (1024 * 1024),
                    "records": len(df_hr),
                    "columns": list(df_hr.columns),
                    "missing_values": df_hr.isnull().sum().to_dict(),
                    "duplicates": int(df_hr.duplicated().sum()),
                    "sample": df_hr.head(1).to_dict('records')[0]
                }
                del df_hr # Free memory
        except Exception as e:
            report["hr_dataset"] = {"error": str(e)}

    # 2. Parquet file (Likely Resume NER or Voice)
    parquet_path = os.path.join(DATA_DIR, "train-00000-of-00001.parquet")
    print(f"Auditing Parquet Dataset: {parquet_path}")
    if os.path.exists(parquet_path):
        try:
            df_pq = pd.read_parquet(parquet_path)
            report["parquet_dataset"] = {
                "size_mb": os.path.getsize(parquet_path) / (1024 * 1024),
                "records": len(df_pq),
                "columns": list(df_pq.columns),
                "missing_values": df_pq.isnull().sum().to_dict(),
                "duplicates": int(df_pq.astype(str).duplicated().sum()), # Convert to str to handle dict/list columns
                "sample": df_pq.head(1).to_dict('records')[0]
            }
            # Special handling for NER or ASR specific checks
            if "audio" in df_pq.columns:
                report["parquet_dataset"]["type"] = "ASR"
            elif "tokens" in df_pq.columns or "ner_tags" in df_pq.columns:
                report["parquet_dataset"]["type"] = "NER"
            del df_pq
        except Exception as e:
            report["parquet_dataset"] = {"error": str(e)}
            
    # 3. JSONL Files (doda, dvoice, train_data, wiki, youtube)
    jsonl_files = ["dvoice.jsonl", "train_data.jsonl", "doda.jsonl"]
    for j_file in jsonl_files:
        j_path = os.path.join(DATA_DIR, j_file)
        print(f"Auditing JSONL Dataset: {j_path}")
        if os.path.exists(j_path):
            try:
                df_j = pd.read_json(j_path, lines=True)
                report[j_file] = {
                    "size_mb": os.path.getsize(j_path) / (1024 * 1024),
                    "records": len(df_j),
                    "columns": list(df_j.columns),
                    "missing_values": df_j.isnull().sum().to_dict(),
                    "duplicates": int(df_j.astype(str).duplicated().sum()),
                    "sample": df_j.head(1).to_dict('records')[0]
                }
                del df_j
            except Exception as e:
                report[j_file] = {"error": str(e)}

    # Write report
    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str)
    
    print("Audit complete.")

if __name__ == "__main__":
    audit_datasets()
