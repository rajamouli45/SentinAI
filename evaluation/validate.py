import os
import sys
import json
import hashlib
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from datetime import datetime
from sklearn.metrics import f1_score, confusion_matrix

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from ml.train import FEATURES_KEYS, train_pipeline, datetime_now_str
from detection.aggregator import RiskAggregator
from detection.rules import RuleEngine
from detection.graph import EntityGraphEngine
from features.extractor import StreamingFeatureExtractor


def sha256_file(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            h.update(chunk)
    return h.hexdigest()


def calibrate_threshold(y_true, scores, target_fpr=0.05) -> Tuple[float, float]:
    """
    Calibrates threshold on scores using target FPR. 
    Selects the lowest threshold mapping strictly to an FPR <= target_fpr.
    Returns metadata mapping achieved results exactly.
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    if len(y_true) == 0 or len(scores) == 0:
        raise ValueError("Cannot calibrate threshold on empty inputs.")
    if y_true.ndim != 1 or scores.ndim != 1:
        raise ValueError("Arrays must be 1-dimensional.")
    if len(y_true) != len(scores):
        raise ValueError(f"Shape mismatch: {len(y_true)} vs {len(scores)}")
    if not np.isfinite(target_fpr) or not (0.0 <= target_fpr <= 1.0):
        raise ValueError(
            f"Invalid target_fpr: {target_fpr}. Must be finite [0, 1].")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Scores array contains non-finite values.")

    unique_labels = set(np.unique(y_true).tolist())
    if not unique_labels.issubset({0, 1, 0.0, 1.0}):
        raise ValueError(
            f"Labels must be strictly binary integers 0/1. Got {unique_labels}")

    y_neg = (y_true == 0)
    num_negatives = int(y_neg.sum())

    if num_negatives == 0:
        raise ValueError(
            "Cannot calibrate Target FPR: Zero negative examples available.")

    unique_scores = np.sort(np.unique(scores))
    # Default to all-negative prediction gracefully mapping above highest known score using nextafter
    max_score = float(unique_scores[-1]) if len(unique_scores) > 0 else 100.0
    all_neg_thresh = float(np.nextafter(max_score, np.inf))

    if not np.isfinite(all_neg_thresh):
        raise ValueError(
            "Cannot represent all-negative threshold: maximum finite float exceeded.")

    best_thresh = all_neg_thresh
    best_fpr = 0.0

    # Check ascending exact lowest boundary
    for t in unique_scores:
        y_pred = (scores >= t).astype(int)
        fp = np.sum((y_pred == 1) & y_neg)
        fpr = fp / num_negatives
        if fpr <= target_fpr:
            best_thresh = float(t)
            break

    # Independently recompute before returning to verify logic
    y_pred_final = (scores >= best_thresh).astype(int)
    fp_final = np.sum((y_pred_final == 1) & y_neg)
    achieved_fpr = float(fp_final / num_negatives)

    return best_thresh, achieved_fpr


def validate_pipeline():
    print("--- Stage 3: Validation and Artifact Freeze ---")

    freeze_path = "data/generated/freeze_manifest.json"
    if os.path.exists(freeze_path):
        if "--override" not in sys.argv:
            raise FileExistsError(
                f"{freeze_path} already exists. Pass --override to wipe and regenerate.")
        else:
            print(
                "Override requested: Regenerating derived artifacts and freeze manifest...")

    manifest_path = "data/generated/split_manifest.json"
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"Missing {manifest_path}. Must run Stage 1 prepare.py first.")

    with open(manifest_path, 'r') as f:
        manifest = json.load(f)

    train_file = "data/generated/train_transactions.jsonl"
    val_file = "data/generated/val_transactions.jsonl"

    # 1. Enforce Strict Data Boundaries: Verify hashes against locked manifest
    print("Verifying split hashes...")
    actual_train_hash = sha256_file(train_file)
    if actual_train_hash != manifest["hashes"]["train"]:
        raise ValueError(
            f"Train split hash mismatch! Expected {manifest['hashes']['train']}, got {actual_train_hash}")

    actual_val_hash = sha256_file(val_file)
    if actual_val_hash != manifest["hashes"]["val"]:
        raise ValueError(
            f"Val split hash mismatch! Expected {manifest['hashes']['val']}, got {actual_val_hash}")

    print("Hashes verified successfully. Proceeding with continuous state simulation.")

    import shutil
    staging_dir = "data/generated/_staging_freeze_" + os.urandom(4).hex()
    os.makedirs(staging_dir, exist_ok=True)
    staging_models_dir = os.path.join(staging_dir, "models")
    os.makedirs(staging_models_dir, exist_ok=True)

    try:
        # Initialize stateful feature extractors
        ext = StreamingFeatureExtractor()
        graph_engine = EntityGraphEngine()

        # 2. Extract Training Features
        train_features_path = os.path.join(staging_dir, "train_features.jsonl")
        print(
            f"Extracting training state and features to {train_features_path}...")
        train_labels = []

        with open(train_file, 'r', encoding='utf-8') as fin, open(train_features_path, 'w', encoding='utf-8') as fout:
            for line in fin:
                if not line.strip():
                    continue
                event = json.loads(line)
                features = ext.extract_features(event)
                # Label validation
                if 'is_fraud' not in features:
                    raise ValueError(
                        "is_fraud label missing from training extraction.")
                train_labels.append(features['is_fraud'])

                ext.update_state(event)
                graph_engine.update_graph(event)
                fout.write(json.dumps(features) + "\n")

        print(
            f"Training features generated consistently. Total: {len(train_labels)}, Fraud: {sum(train_labels)}")

        # 3. Train Models
        model_dir = staging_models_dir
        print("Training models on verified training splits...")
        train_pipeline(train_features_path, model_dir)

        # Reload models to prove artifact integrity and allow validation evaluation
        print("Reloading saved artifacts for validation...")
        iforest_path = os.path.join(model_dir, "isolation_forest.pkl")
        lgb_path = os.path.join(model_dir, "lightgbm_model.pkl")
        metadata_path = os.path.join(model_dir, "model_metadata.json")

        with open(iforest_path, 'rb') as f:
            iforest = pickle.load(f)
        with open(lgb_path, 'rb') as f:
            lgb_model = pickle.load(f)
        with open(metadata_path, 'r') as f:
            model_metadata = json.load(f)

        imin, imax = model_metadata.get(
            "iforest_min_raw"), model_metadata.get("iforest_max_raw")
        if imin is None or imax is None or imin >= imax or not np.isfinite(imin) or not np.isfinite(imax):
            raise ValueError(
                f"Invalid iforest bounds in model_metadata.json: min={imin}, max={imax}")

        rules_engine = RuleEngine()
        aggregator = RiskAggregator()

        # 4. Extract Validation Features & Score
        val_features_path = os.path.join(staging_dir, "val_features.jsonl")
        print(
            f"Extracting validation features continuously to {val_features_path}...")

        val_rows_matrix = []
        val_std_feats_list = []
        val_graph_feats_list = []

        with open(val_file, 'r', encoding='utf-8') as fin, open(val_features_path, 'w', encoding='utf-8') as fout:
            for line in fin:
                if not line.strip():
                    continue
                event = json.loads(line)
                # Extractor features
                std_feats = ext.extract_features(event)
                # Graph features
                graph_feats = graph_engine.get_features(event)

                val_std_feats_list.append(std_feats)
                val_graph_feats_list.append(graph_feats)
                val_rows_matrix.append([std_feats[k] for k in FEATURES_KEYS])

                ext.update_state(event)
                graph_engine.update_graph(event)
                fout.write(json.dumps(std_feats) + "\n")

        print("Executing bulk ML model evaluations...")
        X_val = np.array(val_rows_matrix)

        # Bulk Isolation Forest
        raw_if_all = -iforest.score_samples(X_val)
        imin, imax = model_metadata["iforest_min_raw"], model_metadata["iforest_max_raw"]
        iforest_scores_all = np.clip(
            (raw_if_all - imin) / (imax - imin) * 100.0, 0.0, 100.0)

        # Bulk LightGBM
        lgb_scores_all = lgb_model.predict_proba(X_val)[:, 1] * 100.0

        print("Assembling final aggregator policy outputs...")
        val_records = []
        for i in range(len(val_std_feats_list)):
            std_feats = val_std_feats_list[i]
            graph_feats = val_graph_feats_list[i]

            rules_score = float(rules_engine.evaluate(std_feats))
            iforest_score = float(iforest_scores_all[i])
            lgb_score = float(lgb_scores_all[i])
            graph_score = float(graph_feats["graph_risk_score"])

            agg_score, breakdown = aggregator.aggregate(
                rules_score, iforest_score, lgb_score, graph_score)

            val_records.append({
                "y_true": std_feats["is_fraud"],
                "rules": rules_score,
                "iforest": iforest_score,
                "lgb": lgb_score,
                "graph": graph_score,
                "agg": agg_score
            })

        val_df = pd.DataFrame(val_records)
        y_true_val = val_df["y_true"].values
        num_val_negatives = int(len(y_true_val) - y_true_val.sum())

        print(
            f"Scored {len(val_df)} validation samples. Negatives available for FPR tuning: {num_val_negatives}")

        # 5. Calibrate deterministic policy cutoffs based on target FPRs
        # In production, policy maps mapping ALLOW, MONITOR, STEP_UP_AUTH, TEMPORARY_HOLD.
        # Currently hardcoded to 40, 75, 90. We dynamically tune thresholds targeting exact FPR bounds.
        # We calibrate these cutoffs for the 'agg' score directly.
        target_fprs = {
            "TEMPORARY_HOLD": 0.01,
            "STEP_UP_AUTH": 0.05,
            "MONITOR": 0.15
        }

        policy_cutoffs = {}
        achieved_fprs = {}

        print("Calibrating Policy Cutoffs (Target FPRs)...")
        for action, targ_fpr in target_fprs.items():
            thresh, act_fpr = calibrate_threshold(
                y_true_val, val_df["agg"].values, target_fpr=targ_fpr)
            policy_cutoffs[action] = thresh
            achieved_fprs[action] = act_fpr
            print(
                f"  {action}: Threshold >= {thresh:.2f} (Achieved FPR: {act_fpr:.4f}, Target: {targ_fpr})")

        # Also record individual model F1-optimized thresholds just in case we need them separately
        model_thresholds_f1 = {}
        print("Calibrating individual model thresholds (F1 max)...")
        for mod in ["rules", "iforest", "lgb", "graph", "agg"]:
            scores = val_df[mod].values
            best_f1, best_t = -1, 50.0
            for t in np.linspace(0, 100, 101):
                y_pred = (scores >= t).astype(int)
                f = f1_score(y_true_val, y_pred, zero_division=0)
                if f > best_f1:
                    best_f1, best_t = f, t
            model_thresholds_f1[mod] = float(best_t)

        print(f"Individual Model F1 Thresholds: {model_thresholds_f1}")

        # 6. Freeze artifacts!
        # Documenting that schema tracking encompasses available components securely.
        freeze_manifest = {
            "version": "1.0",
            "timestamp": datetime_now_str(),
            "freeze_id": os.urandom(8).hex(),
            "hashes": {
                "split_manifest": sha256_file(manifest_path),
                "train": actual_train_hash,
                "val": actual_val_hash,
                "iforest": sha256_file(iforest_path),
                "lgb": sha256_file(lgb_path),
                "metadata": sha256_file(metadata_path),
                "validate_py": sha256_file(__file__)
            },
            "stats": {
                "train_rows": len(train_labels),
                "train_fraud": sum(train_labels),
                "val_rows": len(y_true_val),
                "val_fraud": int(y_true_val.sum())
            },
            "assets": {
                "iforest_path": "ml/models/isolation_forest.pkl",
                "lgb_path": "ml/models/lightgbm_model.pkl",
                "model_metadata_path": "ml/models/model_metadata.json",
                "val_features_path": "data/generated/val_features.jsonl",
                "train_features_path": "data/generated/train_features.jsonl"
            },
            "schema": {
                "features_keys": FEATURES_KEYS,
                "rules_version": "v1.0",
                "graph_window_seconds": 3600,
                "unfingerprinted_components": ["external_db_lookups_stubs"]
            },
            "thresholds": model_thresholds_f1,
            "policy_cutoffs": policy_cutoffs,
            "validation_metrics": {
                "achieved_fprs": achieved_fprs,
                "num_val_negatives": num_val_negatives
            }
        }

        tmp_manifest = os.path.join(staging_dir, "freeze_manifest.json")
        with open(tmp_manifest, 'w') as f:
            json.dump(freeze_manifest, f, indent=2)

        print(
            "Publishing override artifacts to final locations via OS replace sequences...")
        os.replace(train_features_path, "data/generated/train_features.jsonl")
        os.replace(val_features_path, "data/generated/val_features.jsonl")
        os.replace(os.path.join(staging_models_dir,
                   "isolation_forest.pkl"), "ml/models/isolation_forest.pkl")
        os.replace(os.path.join(staging_models_dir,
                   "lightgbm_model.pkl"), "ml/models/lightgbm_model.pkl")
        os.replace(os.path.join(staging_models_dir,
                   "model_metadata.json"), "ml/models/model_metadata.json")

        # Replace manifest very last atomically mapping completion
        os.replace(tmp_manifest, freeze_path)

        print(
            f"\nLocked Artifact Freeze successfully created at: {freeze_path}")
        print(f"Freeze ID: {freeze_manifest['freeze_id']}")
        print("Multi-file atomic replacement relies on pre-flight checks of these securely copied freeze assets natively.")

    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


if __name__ == "__main__":
    validate_pipeline()
