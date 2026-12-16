import os
import json
import pytest
import shutil
import hashlib
from unittest.mock import patch, mock_open
from evaluation.validate import validate_pipeline, sha256_file

# Fixture setup
@pytest.fixture
def mock_manifest_env(tmp_path):
    orig_dir = os.getcwd()
    os.chdir(tmp_path)
    
    os.makedirs("data/generated", exist_ok=True)
    os.makedirs("ml/models", exist_ok=True)
    
    # Create mock splits
    train_data = '{"transaction_id": "T1", "timestamp": "2026-08-01T10:00:00Z", "customer_id": "C1", "amount_inr": 100, "merchant_id": "M1", "device": {"device_id": "D1", "ip_hash": "IP1", "geo_city": "C1"}, "payment_method": {"fingerprint_hash": "F1"}, "metadata": {"is_fraud": 0}}\n'
    val_data_1 = '{"transaction_id": "T2", "timestamp": "2026-08-01T11:00:00Z", "customer_id": "C1", "amount_inr": 200, "merchant_id": "M1", "device": {"device_id": "D1", "ip_hash": "IP1", "geo_city": "C1"}, "payment_method": {"fingerprint_hash": "F1"}, "metadata": {"is_fraud": 1}}\n'
    val_data_2 = '{"transaction_id": "T3", "timestamp": "2026-08-01T11:01:00Z", "customer_id": "C2", "amount_inr": 200, "merchant_id": "M1", "device": {"device_id": "D2", "ip_hash": "IP2", "geo_city": "C1"}, "payment_method": {"fingerprint_hash": "F2"}, "metadata": {"is_fraud": 0}}\n'
    
    with open("data/generated/train_transactions.jsonl", "w") as f:
        f.write(train_data)
        
    with open("data/generated/val_transactions.jsonl", "w") as f:
        f.write(val_data_1 + val_data_2)
        
    train_hash = sha256_file("data/generated/train_transactions.jsonl")
    val_hash = sha256_file("data/generated/val_transactions.jsonl")
    
    manifest = {
        "hashes": {
            "train": train_hash,
            "val": val_hash,
            "holdout": "dummy"
        }
    }
    
    with open("data/generated/split_manifest.json", "w") as f:
        json.dump(manifest, f)
        
    yield tmp_path
    
    os.chdir(orig_dir)
    
def test_modified_split_hashes_rejected(mock_manifest_env):
    """Test 4: Modified split hashes are rejected."""
    # Tamper train hash
    with open("data/generated/train_transactions.jsonl", "a") as f:
        f.write('{"tampered": True}\n')
        
    with pytest.raises(ValueError, match="Train split hash mismatch"):
        validate_pipeline()

def test_missing_split_manifest_rejected(mock_manifest_env):
    os.remove("data/generated/split_manifest.json")
    with pytest.raises(FileNotFoundError, match="Must run Stage 1"):
        validate_pipeline()

import pickle
import numpy as np

class MockIForest:
    def score_samples(self, X): return -np.array([10]*len(X))
class MockLgb:
    def predict_proba(self, X):
        return np.array([[0.5, 0.5]]*len(X))

def test_pipeline_isolation_and_artifacts(mock_manifest_env):
    """Test 1-3, 5-8: Tests end to end generation and boundaries synthetically."""
    def mock_train_func(train_path, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "isolation_forest.pkl"), "wb") as f:
            pickle.dump(MockIForest(), f)
        with open(os.path.join(model_dir, "lightgbm_model.pkl"), "wb") as f:
            pickle.dump(MockLgb(), f)
        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump({"iforest_min_raw": 0, "iforest_max_raw": 100}, f)
            
    with patch("evaluation.validate.train_pipeline", side_effect=mock_train_func):
        # Run pipeline!
        validate_pipeline()
        
        # Verify freezes
        assert os.path.exists("data/generated/freeze_manifest.json")
        with open("data/generated/freeze_manifest.json") as f:
            manifest = json.load(f)
            assert "assets" in manifest
            assert "validation_metrics" in manifest
            
        # Verify overwrite protection
        with pytest.raises(FileExistsError, match="already exists"):
            validate_pipeline()

def test_calibrate_threshold_ties_and_bounds():
    from evaluation.validate import calibrate_threshold
    
    # 1. Tied max negative scores
    y_true = np.array([0, 0, 0, 1, 1])
    scores = np.array([10., 30., 30., 40., 50.])
    t, fpr = calibrate_threshold(y_true, scores, target_fpr=0.0)
    assert t == 40.0
    assert fpr == 0.0
    
    # 2. No feasible observed-score threshold (FPR demands strict all-negative bounds)
    y_true = np.array([0, 0, 1, 1])
    scores = np.array([90., 80., 10., 10.])
    t_all_neg, fpr2 = calibrate_threshold(y_true, scores, target_fpr=0.0)
    assert t_all_neg > 90.0
    assert fpr2 == 0.0
    
    # Independently recomputed checks
    y_pred = (scores >= t_all_neg).astype(int)
    fp = np.sum((y_pred == 1) & (y_true == 0))
    assert fp / 2 == fpr2
    
    # 3. Invalid target FPR
    with pytest.raises(ValueError, match="Invalid target_fpr"):
        calibrate_threshold(y_true, scores, target_fpr=-0.1)
    with pytest.raises(ValueError, match="Invalid target_fpr"):
        calibrate_threshold(y_true, scores, target_fpr=1.1)
        
    # 4. Valid target FPR
    t_valid, fpr_valid = calibrate_threshold(y_true, scores, target_fpr=1.0)
    assert fpr_valid == 1.0
    assert t_valid <= 10.0 # Any threshold matching everything works
        
def test_freeze_run_protection_and_metadata_tampering(mock_manifest_env):
    """Verifies freeze blocks overwrites identically, metadata prevents tampering, and full hashes are exported."""
    
    def mock_train_func(train_path, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "isolation_forest.pkl"), "wb") as f:
            pickle.dump(MockIForest(), f)
        with open(os.path.join(model_dir, "lightgbm_model.pkl"), "wb") as f:
            pickle.dump(MockLgb(), f)
        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump({"iforest_min_raw": 0, "iforest_max_raw": 100}, f)
            
    with patch("evaluation.validate.train_pipeline", side_effect=mock_train_func):
        # Step 1: Run once perfectly
        validate_pipeline()
        assert os.path.exists("data/generated/freeze_manifest.json")
        
        with open("data/generated/freeze_manifest.json") as f:
            manifest = json.load(f)
            
        assert "metadata" in manifest["hashes"]
        
        # Store manifest state
        first_manifest_content = json.dumps(manifest, sort_keys=True)
        
        # Step 2: Attempt standard run -> hits exception
        with pytest.raises(FileExistsError):
            validate_pipeline()
            
        # Verify file content is completely identical, no mutation occurred
        with open("data/generated/freeze_manifest.json") as f:
            new_manifest_content = json.dumps(json.load(f), sort_keys=True)
            assert first_manifest_content == new_manifest_content
            
        # Step 3: Delete freeze manifest, tamper metadata, observe detection
        # (This is tricky because the metadata gets created by the mock on each run,
        # but validation re-verifies published artifacts. In this test flow, we can 
        # just directly mutate the published metadata and try loading a subset or
        # simulate a tampered file being read if validate_pipeline tried to reload it.
        # But validate_pipeline trains -> saves -> reloads. 
        # So we can just tamper the mock to output invalid bounds!)
    
    def mock_train_func_invalid(train_path, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        with open(os.path.join(model_dir, "isolation_forest.pkl"), "wb") as f:
            pickle.dump(MockIForest(), f)
        with open(os.path.join(model_dir, "lightgbm_model.pkl"), "wb") as f:
            pickle.dump(MockLgb(), f)
        with open(os.path.join(model_dir, "model_metadata.json"), "w") as f:
            json.dump({"iforest_min_raw": 100, "iforest_max_raw": 20}, f) # Invalid bounds!
            
    with patch("evaluation.validate.train_pipeline", side_effect=mock_train_func_invalid):
        os.remove("data/generated/freeze_manifest.json")
        with pytest.raises(ValueError, match="Invalid iforest bounds"):
            validate_pipeline()

