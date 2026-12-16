import os
import pickle
import numpy as np
import pandas as pd
import shap
from typing import Dict, Any, List, Tuple
from ml.train import FEATURES_KEYS

class ShapExplainerWrapper:
    def __init__(self, model_path: str):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model path not found: {model_path}")
            
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
            
        # Initialize SHAP TreeExplainer
        self.explainer = shap.TreeExplainer(self.model)
        
        # Check expected value list for binary classification
        ev = self.explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            if len(ev) > 1:
                # Index 1 corresponds to class 1 (is_fraud = 1)
                self.base_value = float(ev[1])
            else:
                self.base_value = float(ev[0])
        else:
            self.base_value = float(ev)

    def explain(self, feature_values: Dict[str, Any]) -> Dict[str, Any]:
        """
        Compute SHAP values (in log-odds space) for a single transaction.
        """
        # Convert dictionary to DataFrame line matching training features order
        row_df = pd.DataFrame([feature_values])[FEATURES_KEYS]
        
        # Calculate SHAP values
        raw_vals = self.explainer.shap_values(row_df)
        if isinstance(raw_vals, list):
            if len(raw_vals) > 1:
                # Class 1 corresponds to fraud
                shap_values = raw_vals[1]
            else:
                shap_values = raw_vals[0]
        else:
            shap_values = raw_vals
            
        # If shape is (1, n_features), flatten to 1D array
        if isinstance(shap_values, np.ndarray):
            if len(shap_values.shape) > 1 and shap_values.shape[0] == 1:
                shap_values = shap_values[0]
            elif len(shap_values.shape) > 1:
                shap_values = shap_values.flatten()
            
        # Build contribution mapping
        contributions = {}
        for feature, val in zip(FEATURES_KEYS, shap_values):
            # val can be numpy array if output is not flattened
            if isinstance(val, (np.ndarray, list)):
                contributions[feature] = float(val[0])
            else:
                contributions[feature] = float(val)
            
        # Get final output prediction probability from model
        prob = float(self.model.predict_proba(row_df)[0, 1])
        raw_score = float(self.base_value + np.sum(shap_values))
        base_prob = 1.0 / (1.0 + np.exp(-self.base_value))
        
        return {
            "prediction_probability": prob,
            "prediction_score_0_100": prob * 100.0,
            "raw_log_odds_score": raw_score,
            "base_probability": base_prob,
            "base_score_0_100": base_prob * 100.0,
            "contributions": contributions
        }

    def explain_counterfactual(self, feature_values: Dict[str, Any], target_probability: float = 0.40) -> Dict[str, Any]:
        """
        Determine which features to change (and to what default values) to drop risk score
        below target_probability threshold.
        """
        explanation = self.explain(feature_values)
        current_prob = explanation["prediction_probability"]
        
        if current_prob <= target_probability:
            return {
                "current_probability": current_prob,
                "target_probability": target_probability,
                "is_already_safe": True,
                "recommended_changes": []
            }
            
        # Define baseline values for fraud-indicative features
        baselines = {
            "cust_tx_1m": 0,
            "cust_tx_5m": 0,
            "cust_tx_1h": 0,
            "dev_tx_1m": 0,
            "dev_tx_5m": 0,
            "dev_tx_1h": 0,
            "ip_tx_1m": 0,
            "ip_tx_5m": 0,
            "ip_tx_1h": 0,
            "accounts_per_device_1h": 1,
            "accounts_per_ip_1h": 1,
            "cards_per_device_1h": 1,
            "cust_avg_amount_diff": 0.0,
            "city_change_1h": 0,
            "cust_tx_interval": 86400.0
        }
        
        # Pick positive contributions (indicative of risk increase)
        pos_contribs = [
            (feat, val) for feat, val in explanation["contributions"].items() 
            if val > 0 and feat in baselines
        ]
        # Sort in descending order of contribution magnitude
        pos_contribs.sort(key=lambda x: x[1], reverse=True)
        
        temp_features = dict(feature_values)
        changes_applied = []
        new_prob = current_prob
        
        for feat, val in pos_contribs:
            old_val = temp_features[feat]
            dst_val = baselines[feat]
            
            # Apply counterfactual change
            temp_features[feat] = dst_val
            changes_applied.append({
                "feature": feat,
                "current_value": old_val,
                "counterfactual_value": dst_val,
                "shap_strength": val
            })
            
            # Re-predict
            row_df = pd.DataFrame([temp_features])[FEATURES_KEYS]
            new_prob = float(self.model.predict_proba(row_df)[0, 1])
            
            if new_prob <= target_probability:
                break
                
        return {
            "current_probability": current_prob,
            "new_probability": new_prob,
            "is_target_met": (new_prob <= target_probability),
            "recommended_changes": changes_applied
        }

    def explain_summary(self, feature_values: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        """
        Return a compact, API-ready SHAP summary with top directional drivers.
        """
        explanation = self.explain(feature_values)
        sorted_contribs = sorted(
            explanation["contributions"].items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:top_k]

        top_drivers = [
            {
                "feature": feat,
                "value": feature_values.get(feat),
                "shap_value": round(float(val), 4),
                "impact": "INCREASES_RISK" if val > 0 else "REDUCES_RISK"
            }
            for feat, val in sorted_contribs
        ]
        return {
            "prediction_probability": explanation["prediction_probability"],
            "base_probability": explanation["base_probability"],
            "top_drivers": top_drivers,
        }


_EXPLAINER_CACHE: Dict[str, ShapExplainerWrapper] = {}


def get_shap_explainer(model_path: str = "ml/models/lightgbm_model.pkl") -> ShapExplainerWrapper:
    """Return a cached ShapExplainerWrapper instance for the given model path."""
    abs_path = os.path.abspath(model_path)
    if abs_path not in _EXPLAINER_CACHE:
        _EXPLAINER_CACHE[abs_path] = ShapExplainerWrapper(model_path)
    return _EXPLAINER_CACHE[abs_path]

if __name__ == "__main__":
    # Test script if executed directly
    import json
    explainer = ShapExplainerWrapper("ml/models/lightgbm_model.pkl")
    
    # Load first val set row to test
    with open("data/generated/val_features.jsonl", 'r') as f:
        first_row = json.loads(f.readline())
        
    print("Testing SHAP Explainer...")
    exp = explainer.explain(first_row)
    print(f"Prediction Probability: {exp['prediction_probability']:.4f}")
    
    cf = explainer.explain_counterfactual(first_row, target_probability=0.40)
    print("\nCounterfactual recommendation:")
    print(json.dumps(cf, indent=2))
