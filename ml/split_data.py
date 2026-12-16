import os
import json
import argparse

def split_dataset(transactions_file: str, features_file: str):
    print("Splitting datasets chronologically...")
    
    # 1. Read files
    with open(transactions_file, 'r', encoding='utf-8') as f:
        transactions = [json.loads(line) for line in f if line.strip()]
        
    with open(features_file, 'r', encoding='utf-8') as f:
        features = [json.loads(line) for line in f if line.strip()]
        
    n_total = len(transactions)
    assert len(features) == n_total, f"Mismatch: txns={len(transactions)}, features={len(features)}"
    
    # 2. Partition markers
    n_train = 60000
    n_val = 20000
    n_holdout = 20000
    
    train_txns = transactions[:n_train]
    val_txns = transactions[n_train:n_train+n_val]
    holdout_txns = transactions[n_train+n_val:]
    
    train_feats = features[:n_train]
    val_feats = features[n_train:n_train+n_val]
    holdout_feats = features[n_train+n_val:]
    
    out_dir = os.path.dirname(transactions_file)
    
    # helper writer
    def write_jsonl(path, data):
        with open(path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item) + "\n")
        print(f" - Saved {len(data)} items to {path}")
        
    write_jsonl(os.path.join(out_dir, "train_transactions.jsonl"), train_txns)
    write_jsonl(os.path.join(out_dir, "val_transactions.jsonl"), val_txns)
    write_jsonl(os.path.join(out_dir, "holdout_transactions.jsonl"), holdout_txns)
    
    write_jsonl(os.path.join(out_dir, "train_features.jsonl"), train_feats)
    write_jsonl(os.path.join(out_dir, "val_features.jsonl"), val_feats)
    write_jsonl(os.path.join(out_dir, "holdout_features.jsonl"), holdout_feats)
    
    # Verify temporal splitting order sanity
    def get_ts(item):
        return item["timestamp"]
        
    print("\nSanity Check (Temporal Order):")
    print(f" Train:    {get_ts(train_txns[0])}  -->  {get_ts(train_txns[-1])}")
    print(f" Val:      {get_ts(val_txns[0])}  -->  {get_ts(val_txns[-1])}")
    print(f" Holdout:  {get_ts(holdout_txns[0])}  -->  {get_ts(holdout_txns[-1])}")
    
    assert get_ts(train_txns[-1]) <= get_ts(val_txns[0]), "Temporal leak: train ends after validation starts!"
    assert get_ts(val_txns[-1]) <= get_ts(holdout_txns[0]), "Temporal leak: validation ends after holdout starts!"
    print("Success: Splits are strictly chronological and leakage-free.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chronological Dataset Splitting tool")
    parser.add_argument("--txns", type=str, default="data/generated/transactions.jsonl", help="Path to raw transactions")
    parser.add_argument("--feats", type=str, default="data/generated/features.jsonl", help="Path to extracted features")
    args = parser.parse_args()
    
    split_dataset(args.txns, args.feats)
