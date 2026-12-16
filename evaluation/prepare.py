import os
import json
import hashlib
import argparse
import tempfile
import shutil
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Any, Tuple

def parse_iso_time(ts_str: str) -> float:
    """Safely parse iso timestamps, ensuring consistent utc float value."""
    if not ts_str:
        raise ValueError("Empty timestamp string.")
    # Support 'Z' explicitly for python 3.10 and older compatibility
    clean_ts = ts_str.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(clean_ts)
        return dt.timestamp()
    except ValueError as e:
        raise ValueError(f"Malformed timestamp format ({ts_str}): {e}")

def hash_file_sha256(filepath: str) -> str:
    """Compute SHA-256 for a file reliably in chunks."""
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_write_jsonl(output_path: str, records: List[Dict[str, Any]]):
    """Write list of dicts to a JSONL file atomically."""
    dir_name = os.path.dirname(output_path)
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            for rec in records:
                f.write(json.dumps(rec, separators=(',', ':')) + '\n')
        # Atomic replace
        os.replace(tmp_path, output_path)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise e

def atomic_write_json(output_path: str, data: Dict[str, Any]):
    """Write dictionary to a JSON file atomically."""
    dir_name = os.path.dirname(output_path)
    os.makedirs(dir_name, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, sort_keys=True)
        # Atomic replace
        os.replace(tmp_path, output_path)
    except Exception as e:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise e

def validate_record(record: dict, idx: int):
    """Ensure dataset schema is strictly followed without assuming."""
    if "transaction_id" not in record:
        raise ValueError(f"Row {idx} missing 'transaction_id'")
    if "timestamp" not in record:
        raise ValueError(f"Row {idx} missing 'timestamp'")
    if "metadata" not in record or "is_fraud" not in record["metadata"]:
        raise ValueError(f"Row {idx} missing label field 'metadata.is_fraud'")

    label = record["metadata"]["is_fraud"]
    if label not in [0, 1, 0.0, 1.0]:
        raise ValueError(f"Row {idx} has invalid label value: {label}")

def prepare_splits(
    input_file: str, 
    out_dir: str, 
    train_frac: float = 0.60, 
    val_frac: float = 0.20, 
    holdout_frac: float = 0.20,
    force_reset: bool = False
):
    print("--- SENTINAI EVALUATION LOCK: STAGE 1 (PREPARE) ---")
    manifest_path = os.path.join(out_dir, "split_manifest.json")
    
    if os.path.exists(manifest_path) and not force_reset:
        raise RuntimeError(
            f"Locked split manifest exists at {manifest_path}. "
            "Refusing to overwrite silently. Use --force to reset."
        )

    # 1. Read input dataset & validate
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")
    
    records = []
    print(f"Reading dataset: {input_file}")
    with open(input_file, 'r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            rec = json.loads(line)
            validate_record(rec, idx)
            # Annotate parsed float timestamp internally for sorting
            rec["_parsed_ts"] = parse_iso_time(rec["timestamp"])
            records.append(rec)
            
    if not records:
        raise ValueError("Input dataset is empty.")

    # 2. Sort chronologically
    records.sort(key=lambda x: x["_parsed_ts"])

    # 3. Group by identical timestamps to prevent boundary leakage
    groups = []
    current_ts = None
    current_group = []
    
    for rec in records:
        ts = rec["_parsed_ts"]
        if current_ts is None:
            current_ts = ts
            
        if ts == current_ts:
            current_group.append(rec)
        else:
            groups.append(current_group)
            current_group = [rec]
            current_ts = ts
    
    if current_group:
        groups.append(current_group)

    # 4. Partition safely aligned to boundaries
    total_records = len(records)
    target_train = int(total_records * train_frac)
    target_val = int(total_records * val_frac)
    
    train_split, val_split, holdout_split = [], [], []
    
    for group in groups:
        if len(train_split) < target_train:
            train_split.extend(group)
        elif len(val_split) < target_val:
            val_split.extend(group)
        else:
            holdout_split.extend(group)
            
    # Sub-validation: Ensure none are empty
    if not train_split:
        raise ValueError("Train split is empty after boundary grouping.")
    if not val_split:
        raise ValueError("Validation split is empty after boundary grouping.")
    if not holdout_split:
        raise ValueError("Holdout split is empty after boundary grouping.")

    # Sub-validation: Clean up temporary sorting keys
    for rec in train_split + val_split + holdout_split:
        del rec["_parsed_ts"]

    # 5. Calculate Actual Run Metadata
    def get_stats(split_data):
        count = len(split_data)
        fraud = sum(1 for x in split_data if x["metadata"]["is_fraud"] == 1)
        return {
            "row_count": count,
            "fraud_count": fraud,
            "normal_count": count - fraud,
            "fraud_rate": round(fraud / count, 4),
            "start_time": split_data[0]["timestamp"],
            "end_time": split_data[-1]["timestamp"]
        }

    train_stats = get_stats(train_split)
    val_stats = get_stats(val_split)
    holdout_stats = get_stats(holdout_split)
    
    print("\nCalculated Splits:")
    print(f" Train:    {train_stats['row_count']} rows ({train_stats['fraud_count']} fraud, {train_stats['row_count']/total_records*100:.1f}%) | {train_stats['start_time']} -> {train_stats['end_time']}")
    print(f" Val:      {val_stats['row_count']} rows ({val_stats['fraud_count']} fraud, {val_stats['row_count']/total_records*100:.1f}%) | {val_stats['start_time']} -> {val_stats['end_time']}")
    print(f" Holdout:  {holdout_stats['row_count']} rows ({holdout_stats['fraud_count']} fraud, {holdout_stats['row_count']/total_records*100:.1f}%) | {holdout_stats['start_time']} -> {holdout_stats['end_time']}")

    # 6. Atomic save files
    train_out = os.path.join(out_dir, "train_transactions.jsonl")
    val_out = os.path.join(out_dir, "val_transactions.jsonl")
    holdout_out = os.path.join(out_dir, "holdout_transactions.jsonl")

    atomic_write_jsonl(train_out, train_split)
    atomic_write_jsonl(val_out, val_split)
    atomic_write_jsonl(holdout_out, holdout_split)
    
    # 7. Compute SHA-256 Hashes
    hashes = {
        "source": hash_file_sha256(input_file),
        "train": hash_file_sha256(train_out),
        "val": hash_file_sha256(val_out),
        "holdout": hash_file_sha256(holdout_out)
    }

    # 8. Render Manifest
    manifest = {
        "version": "1.0",
        "lock_time": datetime.utcnow().isoformat() + "Z",
        "split_config": {
            "train_frac": train_frac,
            "val_frac": val_frac,
            "holdout_frac": holdout_frac
        },
        "stats": {
            "train": train_stats,
            "val": val_stats,
            "holdout": holdout_stats
        },
        "hashes": hashes
    }
    
    atomic_write_json(manifest_path, manifest)
    print(f"\nLocked split manifest saved securely to: {manifest_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phase 18 Stage 1: Evaluation Split Preparation")
    parser.add_argument("--input", "-i", type=str, default="data/generated/transactions.jsonl", help="Path to raw transaction dataset JSONL")
    parser.add_argument("--out-dir", "-o", type=str, default="data/generated", help="Output directory for generated splits and manifest")
    parser.add_argument("--force", action="store_true", help="Force overwrite of existing split manifest")
    
    args = parser.parse_args()
    
    prepare_splits(
        input_file=args.input,
        out_dir=args.out_dir,
        force_reset=args.force
    )
