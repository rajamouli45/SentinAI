import os
import json
import pytest
import numpy as np
from fastapi.testclient import TestClient

# Local module imports
from features.extractor import StreamingFeatureExtractor
from detection.graph import EntityGraphEngine
from policy.engine import PolicyEngine
from apps.api.main import app

client = TestClient(app)

def test_feature_extractor_leakage_free():
    """Verify that StreamingFeatureExtractor updates state sequentially, preventing future leakage."""
    ext = StreamingFeatureExtractor()
    
    event_1 = {
        "transaction_id": "TX_TEST_101",
        "customer_id": "C_test_101",
        "merchant_id": "M_TEST_101",
        "timestamp": "2026-08-01T12:00:00Z",
        "amount_inr": 5000.0,
        "device": {
            "device_id": "dev_1",
            "ip_hash": "ip_1",
            "geo_city": "Mumbai",
            "user_agent_hash": "ua_1"
        },
        "payment_method": {
            "type": "card",
            "fingerprint_hash": "fp_1",
            "card_network": "visa"
        }
    }
    
    # 1st transaction features should be zero velocity
    f1 = ext.extract_features(event_1)
    assert f1["cust_tx_1h"] == 0
    assert f1["dev_tx_1h"] == 0
    
    # Update status for transaction 1
    ext.update_state(event_1)
    
    # 2nd transaction immediately after should increment velocity
    event_2 = event_1.copy()
    event_2["transaction_id"] = "TX_TEST_102"
    event_2["merchant_id"] = "M_TEST_101"
    event_2["timestamp"] = "2026-08-01T12:00:30Z"
    
    f2 = ext.extract_features(event_2)
    assert f2["cust_tx_1h"] == 1
    assert f2["dev_tx_1h"] == 1

def test_entity_graph_logic():
    """Verify that EntityGraphEngine links entities correctly and computes risk components."""
    graph = EntityGraphEngine(window_seconds=3600)
    
    event_1 = {
        "customer_id": "C_101",
        "timestamp": "2026-08-01T12:00:00Z",
        "device": {
            "device_id": "dev_1",
            "ip_hash": "ip_1"
        },
        "payment_method": {
            "fingerprint_hash": "fp_1"
        }
    }
    
    # Initially 0 risk
    feats_1 = graph.get_features(event_1)
    assert feats_1["linked_accounts_count"] == 0
    assert feats_1["graph_risk_score"] == 0.0
    
    # Update graph with 1st event
    graph.update_graph(event_1)
    
    # Second customer shares the same device
    event_2 = {
        "customer_id": "C_102",
        "timestamp": "2026-08-01T12:10:00Z",
        "device": {
            "device_id": "dev_1", # shares dev_1
            "ip_hash": "ip_2"
        },
        "payment_method": {
            "fingerprint_hash": "fp_2"
        }
    }
    
    feats_2 = graph.get_features(event_2)
    assert feats_2["linked_accounts_count"] == 1
    assert feats_2["shared_infra_count"] == 1
    assert feats_2["graph_risk_score"] > 0

def test_policy_engine_guardrails():
    """Verify that PolicyEngine scales correctly to canonical action bands."""
    policy = PolicyEngine()
    
    assert policy.evaluate(30.0) == "ALLOW"
    assert policy.evaluate(55.0) == "MONITOR"
    assert policy.evaluate(80.0) == "STEP_UP_AUTH"
    assert policy.evaluate(95.0) == "TEMPORARY_HOLD"

def test_http_api_endpoints():
    """End-to-end sandbox pipeline check via FastAPI TestClient."""
    # 1. Health check
    res_health = client.get("/api/v1/health")
    assert res_health.status_code == 200
    assert res_health.json()["status"] == "HEALTHY"
    
    # 2. Risk detection run
    test_txn = {
        "timestamp": "2026-08-01T12:30:00Z",
        "merchant_id": "M_test_merch",
        "customer_id": "C_sandbox_999",
        "amount_inr": 15000.0,
        "payment_method": {
            "type": "card",
            "fingerprint_hash": "fp_sandbox_999",
            "card_network": "mastercard"
        },
        "device": {
            "device_id": "dev_sandbox_999",
            "ip_hash": "ip_sandbox_999",
            "geo_city": "Chennai",
            "user_agent_hash": "ua_chrome"
        }
    }
    
    res_detect = client.post("/api/v1/detect", json=test_txn)
    assert res_detect.status_code == 200
    data = res_detect.json()
    assert "transaction_id" in data
    assert "risk_score" in data
    assert "decision" in data
    assert "breakdown" in data
    
    tx_id = data["transaction_id"]
    
    # 3. Retrieve transactions logs
    res_txs = client.get("/api/v1/transactions?limit=5")
    assert res_txs.status_code == 200
    txs_list = res_txs.json()
    assert len(txs_list) > 0
    # The first element returned is the latest since we return evaluated_transactions[::-1]
    assert txs_list[0]["transaction_id"] == tx_id
    
    # 4. API Graph nodes
    res_graph = client.get("/api/v1/graph")
    assert res_graph.status_code == 200
    graph_data = res_graph.json()
    assert "nodes" in graph_data
    assert "edges" in graph_data
    
    # 5. Run agent investigation escalation
    res_investigate = client.post("/api/v1/investigate", json={"transaction_id": tx_id})
    assert res_investigate.status_code == 200
    agent_data = res_investigate.json()
    assert agent_data["transaction_id"] == tx_id
    assert "final_memo" in agent_data
    assert "policy_decision" in agent_data
    assert "shap_attributions" in agent_data
    
    # 6. Retrieve metrics
    res_metrics = client.get("/api/v1/metrics")
    assert res_metrics.status_code == 200
    metrics_data = res_metrics.json()
    assert "total_evaluations" in metrics_data
    assert metrics_data["total_evaluations"] >= 1
    assert "pattern_distribution" in metrics_data
    assert "score_histogram" in metrics_data
    assert "model_agreement_rate_pct" in metrics_data


def test_rule_engine_detailed_and_pattern_inference():
    """Verify RuleEngine detailed rule attribution and pattern inference helper."""
    from detection.rules import RuleEngine, infer_risk_pattern

    engine = RuleEngine()
    feats = {
        "cust_tx_1m": 11,
        "cust_tx_5m": 12,
        "accounts_per_device_1h": 5,
        "cards_per_device_1h": 1,
        "accounts_per_ip_1h": 2,
        "amount_inr": 15000.0,
        "cust_avg_amount_diff": 7000.0,
        "city_change_1h": 1,
    }
    detailed = engine.evaluate_detailed(feats)
    assert detailed["score"] == engine.evaluate(feats)
    assert detailed["score"] == 100.0
    assert detailed["raw_score"] > 100.0
    rule_ids = {r["rule_id"] for r in detailed["triggered_rules"]}
    assert "CUST_VELOCITY_1M_CRITICAL" in rule_ids
    assert "SHARED_DEVICE_ACCOUNTS_ELEVATED" in rule_ids
    assert "GEO_RAPID_CITY_CHANGE" in rule_ids
    assert infer_risk_pattern(feats, {"linked_accounts_count": 4, "shared_infra_count": 1}) == "shared_device"


def test_upgraded_detect_investigate_feedback_batch_and_simulation():
    """Verify enriched /detect, /detect/batch, /feedback, focused /graph, /investigate, and /simulate-policy."""
    base_txn = {
        "timestamp": "2026-08-01T14:00:00Z",
        "merchant_id": "M_upgrade_1",
        "customer_id": "C_upgrade_999",
        "amount_inr": 25000.0,
        "payment_method": {
            "type": "card",
            "fingerprint_hash": "fp_upgrade_999",
            "card_network": "visa"
        },
        "device": {
            "device_id": "dev_upgrade_999",
            "ip_hash": "ip_upgrade_999",
            "geo_city": "Mumbai",
            "user_agent_hash": "ua_chrome"
        }
    }

    # 1. Enriched /detect
    res_detect = client.post("/api/v1/detect", json=base_txn)
    assert res_detect.status_code == 200
    detect_data = res_detect.json()
    for key in ["risk_tier", "detected_pattern", "triggered_rules", "top_shap_drivers", "graph_context", "streaming_signals", "latency_ms"]:
        assert key in detect_data
    assert any(r["rule_id"] == "HIGH_TICKET_AMOUNT" for r in detect_data["triggered_rules"])
    tx_id = detect_data["transaction_id"]

    # 2. Transaction detail & focused graph
    res_detail = client.get(f"/api/v1/transactions/{tx_id}")
    assert res_detail.status_code == 200
    assert res_detail.json()["transaction_id"] == tx_id

    res_focused_graph = client.get(f"/api/v1/graph?transaction_id={tx_id}")
    assert res_focused_graph.status_code == 200
    node_ids = {n["id"] for n in res_focused_graph.json()["nodes"]}
    assert "C_upgrade_999" in node_ids

    # 3. Enriched /investigate
    res_inv = client.post("/api/v1/investigate", json={"transaction_id": tx_id})
    assert res_inv.status_code == 200
    inv = res_inv.json()
    assert "baseline_comparison" in inv
    assert "model_agreement" in inv
    assert "recommended_playbook" in inv and len(inv["recommended_playbook"]) >= 1
    assert "confidence_pct" in inv["final_memo"]

    # 4. Analyst feedback
    res_fb = client.post(
        f"/api/v1/transactions/{tx_id}/feedback",
        json={"verdict": "CONFIRMED_FRAUD", "analyst_note": "Verified ring activity"}
    )
    assert res_fb.status_code == 200
    fb_data = res_fb.json()
    assert fb_data["is_fraud"] == 1
    assert fb_data["analyst_feedback"]["verdict"] == "CONFIRMED_FRAUD"
    assert fb_data["metrics"]["feedback_summary"]["confirmed_fraud"] >= 1

    # 5. Batch detect
    txn_2 = {**base_txn, "timestamp": "2026-08-01T14:00:10Z", "amount_inr": 1200.0}
    res_batch = client.post("/api/v1/detect/batch", json={"transactions": [base_txn, txn_2]})
    assert res_batch.status_code == 200
    batch_data = res_batch.json()
    assert batch_data["count"] == 2
    assert len(batch_data["results"]) == 2
    assert "avg_latency_ms" in batch_data["summary"]

    # 6. Policy simulation
    res_sim = client.post("/api/v1/simulate-policy", json={
        "w_rules": 0.25,
        "w_iforest": 0.15,
        "w_lgb": 0.35,
        "w_graph": 0.25,
        "monitor_threshold": 35.0,
        "step_up_threshold": 70.0,
        "hold_threshold": 88.0,
        "fp_cost_inr": 150.0,
    })
    assert res_sim.status_code == 200
    sim_data = res_sim.json()
    assert "operating_metrics" in sim_data
    assert "cost_delta_vs_baseline_inr" in sim_data["operating_metrics"]

    # Invalid weights should return 400
    res_bad_sim = client.post("/api/v1/simulate-policy", json={
        "w_rules": 0.5,
        "w_iforest": 0.5,
        "w_lgb": 0.5,
        "w_graph": 0.5,
    })
    assert res_bad_sim.status_code == 400
