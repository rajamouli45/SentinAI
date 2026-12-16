import os
import json
import random
import argparse
import hashlib
from datetime import datetime, timedelta

def hash_str(val: str) -> str:
    """Helper to generate a SHA-256 hash for anonymity simulator."""
    return hashlib.sha256(val.encode('utf-8')).hexdigest()[:16]

def generate_transactions(num_events: int, seed: int, output_file: str):
    random.seed(seed)
    
    # 1. Initialize static entities
    num_customers = 5000
    num_merchants = 200
    
    cities = ["Mumbai", "Delhi", "Bengaluru", "Hyderabad", "Ahmedabad", "Chennai", "Kolkata", "Pune"]
    card_networks = ["visa", "mastercard", "rupay", "amex"]
    
    merchants = [f"M_{i:03d}" for i in range(num_merchants)]
    
    # Generate Customer profiles
    customers = []
    for i in range(num_customers):
        cust_id = f"C_{i:04d}"
        device_id = f"dev_{hash_str(f'dev_{cust_id}')}"
        ip_hash = f"ip_{hash_str(f'ip_{cust_id}')}"
        geo_city = random.choice(cities)
        ua_hash = f"ua_{hash_str(f'ua_{cust_id}')}"
        card_fingerprint = f"fp_{hash_str(f'card_{cust_id}')}"
        
        customers.append({
            "customer_id": cust_id,
            "device_id": device_id,
            "ip_hash": ip_hash,
            "geo_city": geo_city,
            "user_agent_hash": ua_hash,
            "fingerprint_hash": card_fingerprint,
            "card_network": random.choice(card_networks),
            "base_amount_mean": random.uniform(200, 3000),
            "base_amount_std": random.uniform(50, 800),
            "txn_interval_hours_mean": random.uniform(12, 120),  # normal customers transact every 12 to 120 hours
        })
        
    # 2. Timeline Generation
    # Start time
    start_time = datetime(2026, 8, 1, 0, 0, 0)
    
    # We will generate raw events and then sort them.
    # To hit ~num_events, we will generate ~85% normal events and inject 15% fraud events belonging to different patterns.
    target_normal_events = int(num_events * 0.85)
    events = []
    
    # Generate normal transactions per customer
    for cust in customers:
        current_time = start_time + timedelta(hours=random.uniform(0, 48))
        # Keep generating normal transactions for this customer within 30 days
        while len(events) < target_normal_events * 1.5:  # generate excess to trim/merge later
            current_time += timedelta(hours=random.expovariate(1.0 / cust["txn_interval_hours_mean"]))
            if current_time > start_time + timedelta(days=30):
                break
            
            amount = max(10, random.normalvariate(cust["base_amount_mean"], cust["base_amount_std"]))
            merchant_id = random.choice(merchants)
            
            payload = {
                "timestamp": current_time.isoformat() + "Z",
                "merchant_id": merchant_id,
                "customer_id": cust["customer_id"],
                "amount_inr": round(float(amount), 2),
                "payment_method": {
                    "type": "card",
                    "fingerprint_hash": cust["fingerprint_hash"],
                    "card_network": cust["card_network"]
                },
                "device": {
                    "device_id": cust["device_id"],
                    "ip_hash": cust["ip_hash"],
                    "geo_city": cust["geo_city"],
                    "user_agent_hash": cust["user_agent_hash"]
                },
                "metadata": {
                    "is_fraud": 0,
                    "pattern": "normal"
                }
            }
            events.append((current_time, payload))
            
    # Sort events chronologically to allow pattern injection relative to normal stream
    events.sort(key=lambda x: x[0])
    
    # Trim normal events down to target_normal_events
    normal_events = events[:target_normal_events]
    final_events = list(normal_events)
    
    # Helper to find a point in time
    def get_random_timestamp():
        offset_seconds = random.randint(0, int(30 * 24 * 3600))
        return start_time + timedelta(seconds=offset_seconds)
    
    # Generate Fraud patterns
    # A. Velocity spike (e.g. normal is 10-20 tx/min, attack is 100+ tx/min)
    # We will inject 30 velocity spikes. Each spike contains 120 rapid txs.
    num_velocity_spikes = 25
    for spike_idx in range(num_velocity_spikes):
        spike_time = get_random_timestamp()
        target_cust = random.choice(customers)
        target_merchant = random.choice(merchants)
        
        # 120 transactions in 3 minutes
        for j in range(120):
            txn_time = spike_time + timedelta(seconds=random.uniform(0, 180))
            payload = {
                "timestamp": txn_time.isoformat() + "Z",
                "merchant_id": target_merchant,
                "customer_id": target_cust["customer_id"],
                "amount_inr": round(random.uniform(5000, 12000), 2),
                "payment_method": {
                    "type": "card",
                    "fingerprint_hash": target_cust["fingerprint_hash"],
                    "card_network": target_cust["card_network"]
                },
                "device": {
                    "device_id": target_cust["device_id"],
                    "ip_hash": target_cust["ip_hash"],
                    "geo_city": target_cust["geo_city"],
                    "user_agent_hash": target_cust["user_agent_hash"]
                },
                "metadata": {
                    "is_fraud": 1,
                    "pattern": "velocity_spike"
                }
            }
            final_events.append((txn_time, payload))

    # B. Shared device abuse (10 accounts sharing the same device)
    # We inject 15 shared device incidents (each generates 150 txs overall)
    num_shared_device_incidents = 15
    for inc_idx in range(num_shared_device_incidents):
        base_time = get_random_timestamp()
        shared_device = f"dev_shared_{hash_str(f'shared_device_{inc_idx}')}"
        shared_ua = f"ua_shared_{hash_str(f'shared_ua_{inc_idx}')}"
        shared_ip = f"ip_shared_{hash_str(f'shared_ip_{inc_idx}')}"
        
        # Pick 10 random customer IDs
        linked_customers = random.sample(customers, 10)
        for i_cust, cust in enumerate(linked_customers):
            # Generate 15 transactions per customer
            for _ in range(15):
                txn_time = base_time + timedelta(minutes=random.uniform(0, 120))
                payload = {
                    "timestamp": txn_time.isoformat() + "Z",
                    "merchant_id": random.choice(merchants),
                    "customer_id": cust["customer_id"],
                    "amount_inr": round(random.uniform(1000, 8000), 2),
                    "payment_method": {
                        "type": "card",
                        "fingerprint_hash": cust["fingerprint_hash"],
                        "card_network": cust["card_network"]
                    },
                    "device": {
                        "device_id": shared_device,
                        "ip_hash": shared_ip, # shared or distinct, let's keep IP same to show high risk linkage
                        "geo_city": cust["geo_city"],
                        "user_agent_hash": shared_ua
                    },
                    "metadata": {
                        "is_fraud": 1,
                        "pattern": "shared_device"
                    }
                }
                final_events.append((txn_time, payload))

    # C. Shared IP abuse (15 accounts sharing the same IP)
    # We inject 12 shared IP incidents (15 accounts, 12 txs each)
    num_shared_ip_incidents = 12
    for inc_idx in range(num_shared_ip_incidents):
        base_time = get_random_timestamp()
        shared_ip = f"ip_abuse_{hash_str(f'shared_ip_{inc_idx}')}"
        linked_customers = random.sample(customers, 15)
        for cust in linked_customers:
            for _ in range(12):
                txn_time = base_time + timedelta(minutes=random.uniform(0, 180))
                payload = {
                    "timestamp": txn_time.isoformat() + "Z",
                    "merchant_id": random.choice(merchants),
                    "customer_id": cust["customer_id"],
                    "amount_inr": round(random.uniform(500, 6000), 2),
                    "payment_method": {
                        "type": "card",
                        "fingerprint_hash": cust["fingerprint_hash"],
                        "card_network": cust["card_network"]
                    },
                    "device": {
                        "device_id": cust["device_id"],
                        "ip_hash": shared_ip,
                        "geo_city": cust["geo_city"],
                        "user_agent_hash": cust["user_agent_hash"]
                    },
                    "metadata": {
                        "is_fraud": 1,
                        "pattern": "shared_ip"
                    }
                }
                final_events.append((txn_time, payload))

    # D. Payment fingerprint reuse (multiple accounts using the same card fingerprint)
    # We inject 20 occurrences: 5 accounts transact using one card fingerprint
    num_fingerprint_reuse_incidents = 20
    for inc_idx in range(num_fingerprint_reuse_incidents):
        base_time = get_random_timestamp()
        shared_fp = f"fp_stolen_{hash_str(f'shared_fp_{inc_idx}')}"
        linked_customers = random.sample(customers, 5)
        for cust in linked_customers:
            for _ in range(10):
                txn_time = base_time + timedelta(minutes=random.uniform(0, 90))
                payload = {
                    "timestamp": txn_time.isoformat() + "Z",
                    "merchant_id": random.choice(merchants),
                    "customer_id": cust["customer_id"],
                    "amount_inr": round(random.uniform(2000, 15000), 2),
                    "payment_method": {
                        "type": "card",
                        "fingerprint_hash": shared_fp,
                        "card_network": "visa"
                    },
                    "device": {
                        "device_id": cust["device_id"],
                        "ip_hash": cust["ip_hash"],
                        "geo_city": cust["geo_city"],
                        "user_agent_hash": cust["user_agent_hash"]
                    },
                    "metadata": {
                        "is_fraud": 1,
                        "pattern": "fingerprint_reuse"
                    }
                }
                final_events.append((txn_time, payload))

    # E. Coordinated abuse ring (combination: shared device + shared IP + fingerprint reuse + velocity spike + unusual amounts)
    # We inject 10 coordinated rings. Each ring: 12 customers, 1 shared device, 1 shared IP, 1 card fingerprint, 15 transactions each in 30 minutes, large amounts.
    num_abuse_rings = 10
    for inc_idx in range(num_abuse_rings):
        base_time = get_random_timestamp()
        shared_device = f"dev_ring_{hash_str(f'ring_device_{inc_idx}')}"
        shared_ip = f"ip_ring_{hash_str(f'ring_ip_{inc_idx}')}"
        shared_fp = f"fp_ring_{hash_str(f'ring_fp_{inc_idx}')}"
        shared_ua = f"ua_ring_{hash_str(f'ring_ua_{inc_idx}')}"
        
        linked_customers = random.sample(customers, 12)
        for cust in linked_customers:
            for _ in range(15):
                txn_time = base_time + timedelta(minutes=random.uniform(0, 30))
                payload = {
                    "timestamp": txn_time.isoformat() + "Z",
                    "merchant_id": random.choice(merchants),
                    "customer_id": cust["customer_id"],
                    "amount_inr": round(random.uniform(8500, 12000), 2),
                    "payment_method": {
                        "type": "card",
                        "fingerprint_hash": shared_fp,
                        "card_network": "visa"
                    },
                    "device": {
                        "device_id": shared_device,
                        "ip_hash": shared_ip,
                        "geo_city": cust["geo_city"],
                        "user_agent_hash": shared_ua
                    },
                    "metadata": {
                        "is_fraud": 1,
                        "pattern": "coordinated_abuse_ring"
                    }
                }
                final_events.append((txn_time, payload))
                
    # 3. Final Sort & Slice
    final_events.sort(key=lambda x: x[0])
    
    # Slice to write exactly num_events
    trimmed_events = final_events[:num_events]
    
    # 4. Generate transaction_id and save
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    stats = {
        "total": len(trimmed_events),
        "normal": 0,
        "velocity_spike": 0,
        "shared_device": 0,
        "shared_ip": 0,
        "fingerprint_reuse": 0,
        "coordinated_abuse_ring": 0
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, (t, payload) in enumerate(trimmed_events):
            payload["transaction_id"] = f"TX{idx+1:06d}"
            
            pattern = payload["metadata"]["pattern"]
            stats[pattern] += 1
            
            f.write(json.dumps(payload) + "\n")
            
    print(f"Data generation complete! Written {len(trimmed_events)} transactions to {output_file}.")
    print("Class breakdown stats:")
    for pat, count in stats.items():
        if pat == "total":
            continue
        pct = (count / len(trimmed_events)) * 100
        print(f" - {pat.ljust(25)}: {count:6d} ({pct:.2f}%)")
    print(f" - Total Fraud            : {len(trimmed_events) - stats['normal']:6d} ({(1 - stats['normal']/len(trimmed_events))*100:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SentinAI Transaction Stream Generator")
    parser.add_argument("--events", type=int, default=100000, help="Number of events to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for replication")
    parser.add_argument("--output", type=str, default="data/generated/transactions.jsonl", help="Output JSONL path")
    args = parser.parse_args()
    
    generate_transactions(args.events, args.seed, args.output)
