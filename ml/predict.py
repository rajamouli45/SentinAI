import os
import json
import pickle
import time
import argparse
import numpy as np
import pandas as pd
from typing import Dict, Any, List

from features.extractor import StreamingFeatureExtractor, parse_ts
from detection.graph import EntityGraphEngine
from detection.rules import RuleEngine
from detection.aggregator import RiskAggregator
from ml.train import FEATURES_KEYS

def run_prediction_pipeline(txns_file: str, output_file: str, model_dir: str):
    print(f"Loading models from {model_dir}...")
    
    # 1. Load models & metadata
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    iforest_path = os.path.join(model_dir, "isolation_forest.pkl")
    lgb_path = os.path.join(model_dir, "lightgbm_model.pkl")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
        
    with open(iforest_path, 'rb') as f:
        iforest = pickle.load(f)
        
    with open(lgb_path, 'rb') as f:
        lgb_model = pickle.load(f)
        
    iforest_min_raw = metadata["iforest_min_raw"]
    iforest_max_raw = metadata["iforest_max_raw"]
    
    # 2. Instantiate engines
    ext = StreamingFeatureExtractor()
    graph_engine = EntityGraphEngine()
    rule_engine = RuleEngine()
    aggregator = RiskAggregator()
    
    # 3. Step A: Chronological feature extraction (leakage-free)
    print(f"Phase A: Chronologically extracting streaming and graph features...")
    t_start = time.perf_counter()
    
    events: List[Dict[str, Any]] = []
    features_list: List[Dict[str, Any]] = []
    
    with open(txns_file, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            event = json.loads(line)
            events.append(event)
            
            # Extract standard + graph features
            std_feats = ext.extract_features(event)
            graph_feats = graph_engine.get_features(event)
            all_feats = {**std_feats, **graph_feats}
            features_list.append(all_feats)
            
            # Chronologically update state
            ext.update_state(event)
            graph_engine.update_graph(event)
            
            if len(events) % 5000 == 0:
                print(f" - Extracted features for {len(events)} transactions...")
                
    extraction_time = time.perf_counter() - t_start
    print(f"Extraction complete in {extraction_time:.2f}s.")
    
    # Conversion to dataframe for vectorization
    df_features = pd.DataFrame(features_list)
    X = df_features[FEATURES_KEYS]
    
    # 4. Step B: Batch model scoring
    print("Phase B: Performing batch scoring on ML models...")
    t_scoring = time.perf_counter()
    
    print(" - Batch scoring Isolation Forest...")
    raw_ifs = -iforest.score_samples(X.values)
    iforest_scores = np.clip((raw_ifs - iforest_min_raw) / (iforest_max_raw - iforest_min_raw) * 100.0, 0.0, 100.0)
    
    print(" - Batch scoring LightGBM...")
    lgb_probs = lgb_model.predict_proba(X.values)[:, 1]
    lgb_scores = lgb_probs * 100.0
    
    print(" - Scoring Rules (list comprehension)...")
    rules_scores = np.array([rule_engine.evaluate(feats) for feats in features_list])
    
    graph_scores = df_features["graph_risk_score"].values
    
    scoring_time = time.perf_counter() - t_scoring
    print(f"Scoring complete in {scoring_time:.2f}s.")
    
    # 5. Step C: Combined Aggregator & Decisions
    print("Phase C: Running risk scorer aggregation...")
    aggregate_scores = (
        aggregator.w_rules * rules_scores +
        aggregator.w_iforest * iforest_scores +
        aggregator.w_lgb * lgb_scores +
        aggregator.w_graph * graph_scores
    )
    aggregate_scores = np.clip(aggregate_scores, 0.0, 100.0)
    
    decisions = [aggregator.get_canonical_action(score) for score in aggregate_scores]
    
    # 6. Save prediction records
    predictions = []
    print("Phase D: Building and writing prediction records...")
    for i, event in enumerate(events):
        score_breakdown = {
            "rules_score": float(rules_scores[i]),
            "iforest_score": float(iforest_scores[i]),
            "lightgbm_score": float(lgb_scores[i]),
            "graph_score": float(graph_scores[i]),
            "weighted_rules": float(rules_scores[i] * aggregator.w_rules),
            "weighted_iforest": float(iforest_scores[i] * aggregator.w_iforest),
            "weighted_lightgbm": float(lgb_scores[i] * aggregator.w_lgb),
            "weighted_graph": float(graph_scores[i] * aggregator.w_graph)
        }
        
        is_fraud = event.get("metadata", {}).get("is_fraud", 0)
        pattern = event.get("metadata", {}).get("pattern", "normal")
        
        pred_record = {
            "transaction_id": event["transaction_id"],
            "timestamp": event["timestamp"],
            "customer_id": event["customer_id"],
            "merchant_id": event["merchant_id"],
            "amount_inr": event["amount_inr"],
            "is_fraud": is_fraud,
            "pattern": pattern,
            "device": event["device"],
            "payment_method": event["payment_method"],
            "features": features_list[i],
            "scores": {
                "rules": float(rules_scores[i]),
                "iforest": float(iforest_scores[i]),
                "lightgbm": float(lgb_scores[i]),
                "graph_score": float(graph_scores[i]),
                "aggregate": float(aggregate_scores[i])
            },
            "breakdown": score_breakdown,
            "decision": decisions[i]
        }
        predictions.append(pred_record)
        
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for pred in predictions:
            f.write(json.dumps(pred) + "\n")
            
    total_time = time.perf_counter() - t_start
    print(f"Predictions saved to {output_file}. Processed {len(predictions)} events in {total_time:.2f} seconds.")
    
    # Evaluate aggregate predictions accuracy
    y_true = np.array([p["is_fraud"] for p in predictions])
    y_scores = np.array([p["scores"]["aggregate"] for p in predictions])
    
    # Calculate simple accuracy metrics at threshold 50.0
    y_pred = (y_scores >= 50.0).astype(int)
    from sklearn.metrics import classification_report, roc_auc_score
    print("\n--- AGGREGATE RISK SCORE PERFORMANCE (at Thresh=50.0) ---")
    print(classification_report(y_true, y_pred, zero_division=0))
    if len(np.unique(y_true)) > 1:
        auc = roc_auc_score(y_true, y_scores / 100.0)
        print(f"Aggregated Score ROC-AUC: {auc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SentinAI Streaming Prediction Pipeline")
    parser.add_argument("--txns", type=str, default="data/generated/val_transactions.jsonl", help="Input transaction jsonl")
    parser.add_argument("--output", type=str, default="data/generated/val_predictions.jsonl", help="Output predictions jsonl")
    parser.add_argument("--model-dir", type=str, default="ml/models", help="Directory of saved models")
    args = parser.parse_args()
    
    run_prediction_pipeline(args.txns, args.output, args.model_dir)
