import os
import json
import pickle
import time
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_recall_fscore_support, 
    average_precision_score, 
    roc_auc_score, 
    f1_score
)
from detection.rules import RuleEngine
from ml.train import FEATURES_KEYS

def load_pkl(path):
    with open(path, 'rb') as f:
        return pickle.load(f)

def run_benchmarks(val_file: str, model_dir: str):
    print("--- SENTINAI OPTIMIZED BASELINE BENCHMARK ---")
    print(f"Loading validation features from {val_file}...")
    
    # 1. Load data
    data_list = []
    with open(val_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data_list.append(json.loads(line))
    df = pd.DataFrame(data_list)
    
    X = df[FEATURES_KEYS]
    y_true = df["is_fraud"].values
    
    print(f"Loaded {len(df)} validation samples (Fraud: {y_true.sum()} / Normal: {len(df) - y_true.sum()})")
    
    # 2. Load Models & metadata
    metadata_path = os.path.join(model_dir, "model_metadata.json")
    iforest_path = os.path.join(model_dir, "isolation_forest.pkl")
    lgb_path = os.path.join(model_dir, "lightgbm_model.pkl")
    
    with open(metadata_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)
        
    iforest = load_pkl(iforest_path)
    lgb_model = load_pkl(lgb_path)
    
    iforest_min_raw = metadata["iforest_min_raw"]
    iforest_max_raw = metadata["iforest_max_raw"]
    
    results = {}
    
    # helper evaluator
    def get_metrics(scores, name, optimize_threshold=True):
        best_thresh = 50.0
        if optimize_threshold:
            best_f1 = -1
            for thresh in np.linspace(5, 95, 91):
                y_pred = (scores >= thresh).astype(int)
                f1 = f1_score(y_true, y_pred, zero_division=0)
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
        else:
            best_thresh = 50.0
            
        y_pred = (scores >= best_thresh).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
        
        pr_auc = average_precision_score(y_true, scores / 100.0)
        roc_auc = roc_auc_score(y_true, scores / 100.0)
        
        return {
            "threshold": best_thresh,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "pr_auc": float(pr_auc),
            "roc_auc": float(roc_auc)
        }

    # Draw a random subset of indexes for latency benchmarks to avoid slow python loops
    np.random.seed(42)
    latency_sample_indices = np.random.choice(len(df), size=200, replace=False)
    df_sample = df.iloc[latency_sample_indices]
    X_sample = X.iloc[latency_sample_indices]

    # ================= BASELINE 1: Rules Engine =================
    print("\nEvaluating Rules Engine baseline...")
    # Rules are fast enough to run on all rows in loop:
    rule_scores = []
    for idx, row in df.iterrows():
        score = RuleEngine().evaluate(dict(row))
        rule_scores.append(score)
    rule_scores = np.array(rule_scores)
    
    # Latency timing
    latencies = []
    rule_engine = RuleEngine()
    for idx, row in df_sample.iterrows():
        t0 = time.perf_counter()
        _ = rule_engine.evaluate(dict(row))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        
    results["Rules"] = get_metrics(rule_scores, "Rules")
    results["Rules"]["latency_med"] = float(np.median(latencies))
    results["Rules"]["latency_p95"] = float(np.percentile(latencies, 95))
    results["Rules"]["throughput"] = float(1000.0 / results["Rules"]["latency_med"])

    # ================= BASELINE 2: Isolation Forest =================
    print("Evaluating Isolation Forest baseline...")
    # Batch predict for speed
    raw_scores = -iforest.score_samples(X)
    iforest_scores = np.clip((raw_scores - iforest_min_raw) / (iforest_max_raw - iforest_min_raw) * 100.0, 0.0, 100.0)
    
    # Latency timing on subset
    latencies = []
    for _, row in X_sample.iterrows():
        t0 = time.perf_counter()
        _ = iforest.score_samples(row.values.reshape(1, -1))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        
    results["Isolation Forest"] = get_metrics(iforest_scores, "Isolation Forest")
    results["Isolation Forest"]["latency_med"] = float(np.median(latencies))
    results["Isolation Forest"]["latency_p95"] = float(np.percentile(latencies, 95))
    results["Isolation Forest"]["throughput"] = float(1000.0 / results["Isolation Forest"]["latency_med"])

    # ================= BASELINE 3: LightGBM Classifier =================
    print("Evaluating LightGBM Classifier baseline...")
    # Batch predict for speed
    probs = lgb_model.predict_proba(X)[:, 1]
    lgb_scores = probs * 100.0
    
    # Latency timing on subset
    latencies = []
    for _, row in X_sample.iterrows():
        t0 = time.perf_counter()
        _ = lgb_model.predict_proba(row.values.reshape(1, -1))
        latencies.append((time.perf_counter() - t0) * 1000.0)
        
    results["LightGBM"] = get_metrics(lgb_scores, "LightGBM")
    results["LightGBM"]["latency_med"] = float(np.median(latencies))
    results["LightGBM"]["latency_p95"] = float(np.percentile(latencies, 95))
    results["LightGBM"]["throughput"] = float(1000.0 / results["LightGBM"]["latency_med"])
    
    # 3. Print Results
    print("\n" + "="*80)
    print(f"{'BASELINE MODEL COMPARISON (VALIDATION SET)':^80}")
    print("="*80)
    print(f"{'Model':<20} | {'Thresh':<6} | {'Precision':<10} | {'Recall':<9} | {'F1-Score':<9} | {'PR-AUC':<7} | {'ROC-AUC':<8} | {'LatMed(ms)':<10}")
    print("-" * 80)
    for model_name, metrics in results.items():
        print(f"{model_name:<20} | "
              f"{metrics['threshold']:<6.1f} | "
              f"{metrics['precision']:<10.4f} | "
              f"{metrics['recall']:<9.4f} | "
              f"{metrics['f1']:<9.4f} | "
              f"{metrics['pr_auc']:<7.4f} | "
              f"{metrics['roc_auc']:<8.4f} | "
              f"{metrics['latency_med']:<10.4f}")
    print("="*80)
    
    # Save validation benchmark report
    os.makedirs("evaluation/reports", exist_ok=True)
    report_path = "evaluation/reports/baseline_benchmark.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved validation benchmark metrics to {report_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="SentinAI Baseline Model Benchmarking")
    parser.add_argument("--val-features", type=str, default="data/generated/val_features.jsonl", help="Validation features jsonl file")
    parser.add_argument("--model-dir", type=str, default="ml/models", help="Directory where models are saved")
    args = parser.parse_args()
    
    run_benchmarks(args.val_features, args.model_dir)
