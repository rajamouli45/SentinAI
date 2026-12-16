#!/usr/bin/env python
import urllib.request
import urllib.error
import json
import sys
import time

API_BASE = "http://localhost:8000"

def log_step(name, status, details=""):
    marker = "✓" if status else "✗"
    details_str = f" ({details})" if details else ""
    print(f"{marker} {name}{details_str}")

def run_test():
    print("SentinAI Docker Smoke Test")
    print("──────────────────────────")
    
    # 1. API Health Check
    health_url = f"{API_BASE}/api/v1/health"
    try:
        with urllib.request.urlopen(health_url) as res:
            if res.status != 200:
                log_step("API health", False, f"HTTP status {res.status}")
                sys.exit(1)
            data = json.loads(res.read().decode('utf-8'))
            assert "status" in data, "No status field in health response"
            log_step("API health", True, f"status: {data['status']}")
    except Exception as e:
        log_step("API health", False, str(e))
        sys.exit(1)

    # 2. Ingest Transaction
    detect_url = f"{API_BASE}/api/v1/detect"
    payload = {
        "timestamp": "2026-08-27T11:45:00Z",
        "merchant_id": "M_merch_smoke",
        "customer_id": "C_smoke_test",
        "amount_inr": 75000.0,
        "payment_method": {
            "type": "card",
            "fingerprint_hash": "fp_card_smoke",
            "card_network": "mastercard"
        },
        "device": {
            "device_id": "dev_smoke",
            "ip_hash": "ip_smoke",
            "geo_city": "Mumbai",
            "user_agent_hash": "ua_smoke"
        }
    }
    
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(detect_url, data=json.dumps(payload).encode('utf-8'), headers=headers)
    
    try:
        with urllib.request.urlopen(req) as res:
            if res.status != 200:
                log_step("Transaction detection", False, f"HTTP status {res.status}")
                sys.exit(1)
            detect_data = json.loads(res.read().decode('utf-8'))
            
            assert "transaction_id" in detect_data, "Missing transaction_id"
            assert "risk_score" in detect_data, "Missing risk_score"
            assert "decision" in detect_data, "Missing decision"
            
            tx_id = detect_data["transaction_id"]
            risk_score = detect_data["risk_score"]
            decision = detect_data["decision"]
            
            log_step("Transaction detection", True, f"Tx ID: {tx_id}")
            log_step("Risk score", True, f"Score: {risk_score:.1f}%")
            log_step("Policy decision", True, f"Decision: {decision}")
    except Exception as e:
        log_step("Transaction detection", False, str(e))
        sys.exit(1)
        
    # 3. Running Agent Investigation on the generated transaction ID
    time.sleep(1) # Simple brief pause before calling investigative agents
    investigate_url = f"{API_BASE}/api/v1/investigate"
    inv_payload = {"transaction_id": tx_id}
    inv_req = urllib.request.Request(investigate_url, data=json.dumps(inv_payload).encode('utf-8'), headers=headers)
    
    try:
        with urllib.request.urlopen(inv_req) as res:
            if res.status != 200:
                log_step("Agent investigation", False, f"HTTP status {res.status}")
                sys.exit(1)
            inv_data = json.loads(res.read().decode('utf-8'))
            
            assert "shap_attributions" in inv_data, "Missing shap_attributions"
            assert "graph_context" in inv_data, "Missing graph_context"
            assert "final_memo" in inv_data, "Missing final_memo"
            
            log_step("SHAP evidence", True, "Feature attribution verified")
            log_step("Entity graph", True, "Infrastructure relationships verified")
            
            ass_memo = inv_data["final_memo"]
            assert "analyst_memo" in ass_memo, "Missing analyst_memo"
            assert "recommendation" in ass_memo, "Missing recommendation"
            
            log_step("Agent investigation", True, f"Rec: {ass_memo['recommendation']}")
    except Exception as e:
        log_step("Agent investigation", False, str(e))
        sys.exit(1)

    print("──────────────────────────")
    print("ALL CHECKS PASSED")
    sys.exit(0)

if __name__ == "__main__":
    run_test()
