import os
import json
import pickle
import argparse
import pandas as pd
from sklearn.ensemble import IsolationForest
import lightgbm as lgb
from sklearn.metrics import classification_report, roc_auc_score

FEATURES_KEYS = [
    "amount_inr",
    "amount_log",
    "hour_of_day",
    "day_of_week",
    "cust_tx_1m",
    "cust_tx_5m",
    "cust_tx_1h",
    "dev_tx_1m",
    "dev_tx_5m",
    "dev_tx_1h",
    "ip_tx_1m",
    "ip_tx_5m",
    "ip_tx_1h",
    "accounts_per_device_1h",
    "accounts_per_ip_1h",
    "cards_per_device_1h",
    "cust_avg_amount_diff",
    "cust_tx_interval",
    "city_change_1h"
]

def train_pipeline(train_file: str, model_dir: str):
    print(f"Loading training data from {train_file}...")
    
    # 1. Parse JSONL into pandas DataFrame
    data_list = []
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data_list.append(json.loads(line))
    df = pd.DataFrame(data_list)
    
    X = df[FEATURES_KEYS]
    y = df["is_fraud"]
    
    print(f"Loaded {len(df)} training samples (Fraud counts: {y.sum()} / {len(df) - y.sum()})")
    
    # 2. Train Isolation Forest (Unsupervised Anomaly Detection)
    print("Training Isolation Forest...")
    iforest = IsolationForest(
        n_estimators=100,
        contamination=0.1,
        random_state=42,
        n_jobs=-1
    )
    iforest.fit(X)
    
    # Compute raw anomaly scores for normalization calibrations
    # score_samples returns negative anomaly score. We flip sign so higher is more anomalous.
    raw_scores = -iforest.score_samples(X)
    min_raw = os.environ.get("SENTINAI_IF_MIN", float(raw_scores.min()))
    max_raw = os.environ.get("SENTINAI_IF_MAX", float(raw_scores.max()))
    print(f"Isolation Forest raw inverse score: min={min_raw:.4f}, max={max_raw:.4f}")
    
    # 3. Train LightGBM Classifier (Supervised risk scoring)
    print("Training LightGBM Classifier...")
    lgb_model = lgb.LGBMClassifier(
        n_estimators=120,
        learning_rate=0.04,
        max_depth=6,
        num_leaves=31,
        random_state=42,
        verbose=-1,
        n_jobs=-1
    )
    lgb_model.fit(X, y)
    
    # 4. Save models & metadata
    os.makedirs(model_dir, exist_ok=True)
    
    iforest_path = os.path.join(model_dir, "isolation_forest.pkl")
    with open(iforest_path, 'wb') as f:
        pickle.dump(iforest, f)
    print(f"Saved Isolation Forest to {iforest_path}")
    
    lgb_path = os.path.join(model_dir, "lightgbm_model.pkl")
    with open(lgb_path, 'wb') as f:
        pickle.dump(lgb_model, f)
    print(f"Saved LightGBM model to {lgb_path}")
    
    metadata = {
        "features_keys": FEATURES_KEYS,
        "iforest_min_raw": float(min_raw),
        "iforest_max_raw": float(max_raw),
        "training_stats": {
            "num_samples": len(df),
            "num_fraud": int(y.sum()),
            "date_trained": datetime_now_str()
        }
    }
    
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to {metadata_path}")
    
    # 5. Quick evaluation on training data to print performance metrics
    print("\n--- Model Evaluation on Training Set ---")
    y_pred_lgb = lgb_model.predict(X)
    print(classification_report(y, y_pred_lgb))
    
    roc_auc = roc_auc_score(y, lgb_model.predict_proba(X)[:, 1])
    print(f"LightGBM Training ROC-AUC: {roc_auc:.4f}")

def datetime_now_str() -> str:
    from datetime import datetime
    return datetime.utcnow().isoformat() + "Z"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SentinAI Baseline Model Training")
    parser.add_argument("--features", type=str, default="data/generated/train_features.jsonl", help="Train features jsonl file")
    parser.add_argument("--model-dir", type=str, default="ml/models", help="Directory where models are saved")
    args = parser.parse_args()
    
    train_pipeline(args.features, args.model_dir)
