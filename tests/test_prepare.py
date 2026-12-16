import os
import json
import pytest
import tempfile
from typing import List, Dict, Any

from evaluation.prepare import (
    parse_iso_time,
    hash_file_sha256,
    validate_record,
    prepare_splits,
    atomic_write_jsonl
)

def create_mock_data(records: List[Dict[str, Any]], tmpdir: str) -> str:
    path = os.path.join(tmpdir, "mock_transactions.jsonl")
    atomic_write_jsonl(path, records)
    return path

@pytest.fixture
def valid_dataset():
    # 5 records. 2nd and 3rd share the EXACT same timestamp.
    return [
        {"transaction_id": "T1", "timestamp": "2026-10-10T10:00:00Z", "metadata": {"is_fraud": 0}},
        {"transaction_id": "T2", "timestamp": "2026-10-10T11:00:00Z", "metadata": {"is_fraud": 1}},
        {"transaction_id": "T3", "timestamp": "2026-10-10T11:00:00Z", "metadata": {"is_fraud": 0}},
        {"transaction_id": "T4", "timestamp": "2026-10-10T12:00:00Z", "metadata": {"is_fraud": 0}},
        {"transaction_id": "T5", "timestamp": "2026-10-10T13:00:00Z", "metadata": {"is_fraud": 1}},
    ]

def test_parse_iso_time():
    assert parse_iso_time("2026-10-10T10:00:00Z") > 0
    with pytest.raises(ValueError, match="Malformed timestamp"):
        parse_iso_time("bad-time-string")

def test_validate_record():
    validate_record({"transaction_id": "T1", "timestamp": "T", "metadata": {"is_fraud": 0}}, 0)
    
    with pytest.raises(ValueError, match="missing 'transaction_id'"):
        validate_record({"timestamp": "T", "metadata": {"is_fraud": 0}}, 0)
        
    with pytest.raises(ValueError, match="missing 'timestamp'"):
        validate_record({"transaction_id": "T1", "metadata": {"is_fraud": 0}}, 0)
        
    with pytest.raises(ValueError, match="missing label field"):
        validate_record({"transaction_id": "T1", "timestamp": "T", "metadata": {}}, 0)
        
    with pytest.raises(ValueError, match="invalid label value"):
        validate_record({"transaction_id": "T1", "timestamp": "T", "metadata": {"is_fraud": 99}}, 0)

def test_prepare_chronological_grouping(valid_dataset, tmpdir):
    input_file = create_mock_data(valid_dataset, str(tmpdir))
    
    out_dir = str(tmpdir)
    # Using small values to force split boundary directly in the middle of T2 and T3.
    # Grouping logic should prevent T2 and T3 from being broken across boundaries.
    prepare_splits(input_file, out_dir, train_frac=0.3, val_frac=0.3, holdout_frac=0.4, force_reset=True)
    
    # 5 rows total.
    # train (1.5 -> Target 1): Returns T1 and T2/T3 group? 
    # Because T1 takes us to 1. Group 2 brings us to len 3.
    # Wait, T1 gets added (len=1 < target_train(1)? No, len=0 < 1, so adds T1. Then len=1, so it passes train check.
    # Val check: target_val = 1, current len=0 < 1. Adds Group 2 (T2, T3). len=2.
    # Holdout gets the rest (T4, T5).
    
    with open(os.path.join(out_dir, "train_transactions.jsonl")) as f:
        train = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(out_dir, "val_transactions.jsonl")) as f:
        val = [json.loads(l) for l in f if l.strip()]
    with open(os.path.join(out_dir, "holdout_transactions.jsonl")) as f:
        holdout = [json.loads(l) for l in f if l.strip()]
        
    assert [r["transaction_id"] for r in train] == ["T1"]
    assert [r["transaction_id"] for r in val] == ["T2", "T3"]
    assert [r["transaction_id"] for r in holdout] == ["T4", "T5"]
    
    # Check hashes in manifest
    with open(os.path.join(out_dir, "split_manifest.json")) as f:
        manifest = json.load(f)
        
    assert "hashes" in manifest
    assert "source" in manifest["hashes"]
    assert "val" in manifest["hashes"]
    assert manifest["stats"]["val"]["row_count"] == 2

def test_overwrite_protection(valid_dataset, tmpdir):
    input_file = create_mock_data(valid_dataset, str(tmpdir))
    out_dir = str(tmpdir)
    
    # First write
    prepare_splits(input_file, out_dir, force_reset=False)
    
    # Second write should fail without force
    with pytest.raises(RuntimeError, match="Refusing to overwrite silently"):
        prepare_splits(input_file, out_dir, force_reset=False)
        
    # Second write should pass with force
    prepare_splits(input_file, out_dir, force_reset=True)

def test_empty_or_unusable_split(valid_dataset, tmpdir):
    input_file = create_mock_data(valid_dataset, str(tmpdir))
    out_dir = str(tmpdir)
    
    # Target 0 fractions causing an empty train split
    with pytest.raises(ValueError, match="Train split is empty"):
        prepare_splits(input_file, out_dir, train_frac=0.0, val_frac=0.5, holdout_frac=0.5, force_reset=True)
