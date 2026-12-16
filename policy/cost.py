import os
import json
import argparse
import numpy as np
from typing import Dict, Any, List

def run_cost_analysis(predictions_file: str, report_output: str, fp_unit_cost: float = 150.0):
    print(f"Loading prediction logs from {predictions_file}...")
    if not os.path.exists(predictions_file):
        raise FileNotFoundError(f"Predictions file not found: {predictions_file}")
        
    predictions = []
    with open(predictions_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                predictions.append(json.loads(line))
                
    print(f"Loaded {len(predictions)} validation transactions.")
    
    # Extract amounts and targets
    amounts = np.array([p["amount_inr"] for p in predictions])
    y_true = np.array([p["is_fraud"] for p in predictions])
    y_scores = np.array([p["scores"]["aggregate"] for p in predictions])
    
    # We will test thresholds from 0 to 100
    thresholds = list(range(0, 101, 5))
    results = []
    
    min_cost = float('inf')
    optimal_threshold = None
    
    total_fraud_loss_potential = np.sum(amounts[y_true == 1])
    print(f"Total fraud instances: {np.sum(y_true)}")
    print(f"Total potential fraud loss (if we allowed everything): {total_fraud_loss_potential:,.2f} INR")
    
    for thresh in thresholds:
        # Predict positive (blocked/holds) if score >= thresh
        y_pred = (y_scores >= thresh).astype(int)
        
        # Calculate confusions
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        # False Negative Loss = sum of amount of allowed fraud
        fn_loss = np.sum(amounts[(y_true == 1) & (y_pred == 0)])
        
        # False Positive Expense = cost per FP
        fp_expense = fp * fp_unit_cost
        
        total_cost = fn_loss + fp_expense
        
        if total_cost < min_cost:
            min_cost = total_cost
            optimal_threshold = thresh
            
        results.append({
            "threshold": thresh,
            "true_positives": int(tp),
            "false_positives": int(fp),
            "true_negatives": int(tn),
            "false_negatives": int(fn),
            "false_negative_loss_inr": float(fn_loss),
            "false_positive_expense_inr": float(fp_expense),
            "total_cost_inr": float(total_cost)
        })
        
    print("\n" + "="*85)
    print(f"{'THRESH':<8}{'TP':<8}{'FP':<8}{'TN':<8}{'FN':<8}{'FN_LOSS (INR)':<18}{'FP_COST (INR)':<18}{'TOTAL COST (INR)':<18}")
    print("-"*85)
    for r in results:
        marker = " <-- OPTIMAL" if r["threshold"] == optimal_threshold else ""
        print(f"{r['threshold']:<8}{r['true_positives']:<8}{r['false_positives']:<8}{r['true_negatives']:<8}{r['false_negatives']:<8}{r['false_negative_loss_inr']:15,.2f} {r['false_positive_expense_inr']:15,.2f} {r['total_cost_inr']:15,.2f}{marker}")
    print("="*85)
    
    savings = total_fraud_loss_potential - min_cost
    print(f"Optimal Threshold: {optimal_threshold}")
    print(f"Minimum Operating Cost: {min_cost:,.2f} INR")
    print(f"Fraud Loss Avoided (Savings): {savings:,.2f} INR ({(savings/total_fraud_loss_potential*100.0):.2f}% of potential loss)")
    
    # Save the report
    os.makedirs(os.path.dirname(report_output), exist_ok=True)
    report_data = {
        "unit_fp_cost_inr": fp_unit_cost,
        "total_potential_loss_inr": float(total_fraud_loss_potential),
        "optimal_threshold": optimal_threshold,
        "minimum_operating_cost_inr": float(min_cost),
        "savings_inr": float(savings),
        "threshold_curves": results
    }
    
    with open(report_output, 'w', encoding='utf-8') as f:
        json.dump(report_data, f, indent=2)
    print(f"\nSaved sensitivity report to {report_output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SentinAI Cost Sensitivity Analysis")
    parser.add_argument("--predictions", type=str, default="data/generated/val_predictions.jsonl", help="Predictions JSONL file")
    parser.add_argument("--output", type=str, default="evaluation/reports/cost_sensitivity.json", help="Output JSON report path")
    parser.add_argument("--fp-cost", type=float, default=150.0, help="Unit cost in INR for a false positive")
    args = parser.parse_args()
    
    run_cost_analysis(args.predictions, args.output, args.fp_cost)
