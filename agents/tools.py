import os
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List
from ml.shap_desc import get_shap_explainer
from detection.graph import EntityGraphEngine
from detection.rules import RuleEngine, infer_risk_pattern
from features.extractor import parse_ts

# Cache of all predictions for fast lookups
_predictions_cache: Dict[str, Dict[str, Any]] = None
_rule_engine = RuleEngine()


def _load_predictions_cache(predictions_file="data/generated/val_predictions.jsonl"):
    global _predictions_cache
    if _predictions_cache is not None:
        return
    _predictions_cache = {}
    if not os.path.exists(predictions_file):
        return
    with open(predictions_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                _predictions_cache[item["transaction_id"]] = item


def get_transaction_details(transaction_id: str) -> Dict[str, Any]:
    """
    Retrieve the transaction metadata, raw payload, standard features, triggered rules, and aggregate risk scores.
    """
    _load_predictions_cache()
    if not _predictions_cache or transaction_id not in _predictions_cache:
        return {"error": f"Transaction {transaction_id} not found in predictions database."}

    record = _predictions_cache[transaction_id]
    features = record.get("features", {})
    triggered_rules = record.get("triggered_rules")
    if triggered_rules is None and features:
        triggered_rules = _rule_engine.evaluate_detailed(features)["triggered_rules"]

    pattern = record.get("pattern", "normal")
    if pattern in ("sandbox_transaction", "unknown", "") and features:
        pattern = infer_risk_pattern(features, features)

    return {
        "transaction_id": record["transaction_id"],
        "timestamp": record["timestamp"],
        "customer_id": record["customer_id"],
        "merchant_id": record["merchant_id"],
        "amount_inr": record["amount_inr"],
        "is_fraud": record["is_fraud"],
        "pattern": pattern,
        "device": record.get("device", {}),
        "payment_method": record.get("payment_method", {}),
        "features": features,
        "triggered_rules": triggered_rules or [],
        "scores": record["scores"],
        "breakdown": record.get("breakdown", {}),
        "decision": record["decision"],
        "analyst_feedback": record.get("analyst_feedback"),
    }

def get_entity_connections(transaction_id: str) -> Dict[str, Any]:
    """
    Analyze the 1-hour temporal Entity Graph surrounding the transaction's entities (Customer, Device, IP, Card).
    Returns list of connected accounts and shared infrastructure links.
    """
    _load_predictions_cache()
    if not _predictions_cache or transaction_id not in _predictions_cache:
        return {"error": f"Transaction {transaction_id} not found in predictions database."}
        
    record = _predictions_cache[transaction_id]
    t = parse_ts(record["timestamp"])
    cutoff = t - timedelta(hours=1)
    
    # Reconstruct the entity graph for the 1-hour window before this transaction
    engine = EntityGraphEngine()
    
    # We populate the graph engine only with transactions that occurred:
    # 1) in the last 1 hour
    # 2) *before* the target transaction's timestamp (to prevent leakage)
    for tx_id, item in _predictions_cache.items():
        tx_ts = parse_ts(item["timestamp"])
        if cutoff <= tx_ts < t:
            # Recreate transaction payload structure for graph input
            mock_evt = {
                "customer_id": item["customer_id"],
                "timestamp": item["timestamp"],
                "payment_method": {"fingerprint_hash": item["payment_method"]["fingerprint_hash"]},
                "device": {
                    "device_id": item["device"]["device_id"],
                    "ip_hash": item["device"]["ip_hash"]
                }
            }
            engine.update_graph(mock_evt)
            
    # Now retrieve graph metrics and connections for target entities
    cust_id = record["customer_id"]
    dev_id = record["device"]["device_id"]
    ip_hash = record["device"]["ip_hash"]
    card_fp = record["payment_method"]["fingerprint_hash"]
    
    connected_accounts = set()
    infra_shares: Dict[str, List[str]] = {dev_id: [], ip_hash: [], card_fp: []}
    
    # Find active connected customers
    import networkx as nx
    if engine.graph.has_node(cust_id):
        component = nx.node_connected_component(engine.graph, cust_id)
        for node in component:
            if node != cust_id and (node.startswith("C_") or node.startswith("cust_")):
                connected_accounts.add(node)
                
    # Check sharing counts for each infrastructure node
    for entity in [dev_id, ip_hash, card_fp]:
        if engine.graph.has_node(entity):
            cust_neighbors = [
                n for n in engine.graph.neighbors(entity)
                if n.startswith("C_") or n.startswith("cust_")
            ]
            infra_shares[entity] = list(cust_neighbors)
            for n in cust_neighbors:
                if n != cust_id:
                    connected_accounts.add(n)
                    
    return {
        "transaction_id": transaction_id,
        "customer_id": cust_id,
        "device_id": dev_id,
        "ip_hash": ip_hash,
        "card_fingerprint": card_fp,
        "linked_accounts_count": len(connected_accounts),
        "linked_accounts": list(connected_accounts),
        "infrastructure_sharing_details": infra_shares
    }

def get_shap_analysis(transaction_id: str) -> Dict[str, Any]:
    """
    Extract SHAP feature prediction contributions and counterfactual threshold changes
    for the LightGBM classifier.
    """
    _load_predictions_cache()
    if not _predictions_cache or transaction_id not in _predictions_cache:
        return {"error": f"Transaction {transaction_id} not found."}
        
    record = _predictions_cache[transaction_id]
    features = record["features"]
    
    # Use cached SHAP explainer wrapper
    explainer = get_shap_explainer("ml/models/lightgbm_model.pkl")
    
    # Run SHAP
    shap_out = explainer.explain(features)
    cf_out = explainer.explain_counterfactual(features, target_probability=0.40)
    
    contribs = sorted(
        shap_out["contributions"].items(), 
        key=lambda x: abs(x[1]), 
        reverse=True
    )
    
    return {
        "transaction_id": transaction_id,
        "prediction_probability": shap_out["prediction_probability"],
        "base_model_probability": shap_out["base_probability"],
        "sorted_shap_contributions": contribs,
        "counterfactual_recommendation": cf_out
    }

def get_customer_history(customer_id: str, before_timestamp: str, max_txns: int = 15) -> Dict[str, Any]:
    """
    Retrieve chronologically valid transaction logs and behavioral baseline stats
    for the customer preceding the target timestamp (zero-leakage constraint).
    """
    _load_predictions_cache()
    if not _predictions_cache:
        return {"error": "Predictions database not loaded."}
        
    t_limit = parse_ts(before_timestamp)
    
    all_past = []
    cities = set()
    fraud_count = 0
    hold_count = 0
    total_amount = 0.0
    max_amount = 0.0

    for tx_id, item in _predictions_cache.items():
        if item["customer_id"] == customer_id:
            tx_ts = parse_ts(item["timestamp"])
            if tx_ts < t_limit:
                amt = float(item["amount_inr"])
                total_amount += amt
                if amt > max_amount:
                    max_amount = amt
                city = item.get("device", {}).get("geo_city")
                if city:
                    cities.add(city)
                if item.get("is_fraud", 0) == 1:
                    fraud_count += 1
                if item.get("decision") in ("STEP_UP_AUTH", "TEMPORARY_HOLD"):
                    hold_count += 1
                all_past.append({
                    "transaction_id": item["transaction_id"],
                    "timestamp": item["timestamp"],
                    "amount_inr": amt,
                    "merchant_id": item["merchant_id"],
                    "geo_city": city,
                    "aggregate_risk_score": item["scores"]["aggregate"],
                    "decision": item["decision"],
                    "is_fraud": item["is_fraud"]
                })
                
    all_past.sort(key=lambda x: x["timestamp"], reverse=True)
    total_past_count = len(all_past)
    avg_amount = round(total_amount / total_past_count, 2) if total_past_count > 0 else 0.0
    history = all_past[:max_txns]
    
    return {
        "customer_id": customer_id,
        "before_timestamp": before_timestamp,
        "num_past_transactions": total_past_count,
        "baseline_stats": {
            "avg_amount_inr": avg_amount,
            "max_amount_inr": round(max_amount, 2),
            "typical_cities": sorted(cities),
            "prior_fraud_count": fraud_count,
            "prior_escalations_count": hold_count,
        },
        "history": history
    }
