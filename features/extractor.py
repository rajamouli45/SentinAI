import json
import argparse
import math
from datetime import datetime
from typing import Dict, Any, List, Tuple
from features.schemas import TransactionEvent, FeatureVector

def parse_ts(ts_str: str) -> datetime:
    """Helper to parse ISO-formatted timestamp with 'Z' suffix safely."""
    if ts_str.endswith('Z'):
        ts_str = ts_str[:-1]
    # Handle optional milliseconds/microseconds
    if '.' in ts_str:
        base, fraction = ts_str.split('.')
        fraction = fraction[:6]  # limit to microsecond precision
        ts_str = f"{base}.{fraction}"
    return datetime.fromisoformat(ts_str)

class StreamingFeatureExtractor:
    def __init__(self):
        # We prune transactions older than 3600 seconds (1 hour).
        # cust_txs: customer_id -> list of datetime timestamps
        self.cust_txs: Dict[str, List[datetime]] = {}
        
        # dev_txs: device_id -> list of tuples (timestamp, customer_id, card_fingerprint)
        self.dev_txs: Dict[str, List[Tuple[datetime, str, str]]] = {}
        
        # ip_txs: ip_hash -> list of tuples (timestamp, customer_id)
        self.ip_txs: Dict[str, List[Tuple[datetime, str]]] = {}
        
        # Running customer stats (lifetime)
        self.cust_running_count: Dict[str, int] = {}
        self.cust_running_sum: Dict[str, float] = {}
        
        # Last txn details for interval and geographical changes
        # cust_last_txn: customer_id -> (timestamp, city)
        self.cust_last_txn: Dict[str, Tuple[datetime, str]] = {}

    def extract_features(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract features for the incoming event based solely on the state up to t-1.
        Does NOT modify the extractor state.
        """
        cust_id = event["customer_id"]
        dev_id = event["device"]["device_id"]
        ip_hash = event["device"]["ip_hash"]
        card_fp = event["payment_method"]["fingerprint_hash"]
        amount = event["amount_inr"]
        city = event["device"]["geo_city"]
        
        t = parse_ts(event["timestamp"])
        
        # Hour of day / Day of week
        hour_of_day = t.hour
        day_of_week = t.weekday()
        
        # Amount log
        amount_log = float(round(math.log1p(amount), 4))
        
        # Initialize velocity counters
        cust_tx_1m = 0
        cust_tx_5m = 0
        cust_tx_1h = 0
        
        dev_tx_1m = 0
        dev_tx_5m = 0
        dev_tx_1h = 0
        
        ip_tx_1m = 0
        ip_tx_5m = 0
        ip_tx_1h = 0
        
        # 1. Customer Velocities
        if cust_id in self.cust_txs:
            for ts in self.cust_txs[cust_id]:
                diff = (t - ts).total_seconds()
                if diff <= 60:
                    cust_tx_1m += 1
                if diff <= 300:
                    cust_tx_5m += 1
                if diff <= 3600:
                    cust_tx_1h += 1
                    
        # 2. Device Velocities
        if dev_id in self.dev_txs:
            for ts, _, _ in self.dev_txs[dev_id]:
                diff = (t - ts).total_seconds()
                if diff <= 60:
                    dev_tx_1m += 1
                if diff <= 300:
                    dev_tx_5m += 1
                if diff <= 3600:
                    dev_tx_1h += 1
                    
        # 3. IP Velocities
        if ip_hash in self.ip_txs:
            for ts, _ in self.ip_txs[ip_hash]:
                diff = (t - ts).total_seconds()
                if diff <= 60:
                    ip_tx_1m += 1
                if diff <= 300:
                    ip_tx_5m += 1
                if diff <= 3600:
                    ip_tx_1h += 1
                    
        # 4. Entity reuse in the last 1 hour (from state 0...t-1)
        # Distinct accounts per device
        distinct_dev_accounts = set()
        distinct_dev_cards = set()
        if dev_id in self.dev_txs:
            for ts, c_id, fp in self.dev_txs[dev_id]:
                if (t - ts).total_seconds() <= 3600:
                    distinct_dev_accounts.add(c_id)
                    distinct_dev_cards.add(fp)
        accounts_per_device_1h = len(distinct_dev_accounts)
        cards_per_device_1h = len(distinct_dev_cards)
        
        # Distinct accounts per IP
        distinct_ip_accounts = set()
        if ip_hash in self.ip_txs:
            for ts, c_id in self.ip_txs[ip_hash]:
                if (t - ts).total_seconds() <= 3600:
                    distinct_ip_accounts.add(c_id)
        accounts_per_ip_1h = len(distinct_ip_accounts)
        
        # 5. Behavioral features
        # Running average deviation
        cust_total_count = self.cust_running_count.get(cust_id, 0)
        if cust_total_count > 0:
            avg_amount = self.cust_running_sum[cust_id] / cust_total_count
            cust_avg_amount_diff = float(round(amount - avg_amount, 2))
        else:
            cust_avg_amount_diff = 0.0
            
        # Time interval since last txn
        if cust_id in self.cust_last_txn:
            last_ts, last_city = self.cust_last_txn[cust_id]
            cust_tx_interval = float((t - last_ts).total_seconds())
            
            # City changes within 1 hour
            if (t - last_ts).total_seconds() <= 3600 and last_city != city:
                city_change_1h = 1
            else:
                city_change_1h = 0
        else:
            cust_tx_interval = -1.0  # Represents no baseline
            city_change_1h = 0
            
        # Labeling mapping if metadata exists
        is_fraud = 0
        pattern = "normal"
        if "metadata" in event and event["metadata"]:
            is_fraud = event["metadata"].get("is_fraud", 0)
            pattern = event["metadata"].get("pattern", "normal")
            
        return {
            "transaction_id": event["transaction_id"],
            "timestamp": event["timestamp"],
            "customer_id": cust_id,
            "merchant_id": event["merchant_id"],
            "amount_inr": amount,
            "amount_log": amount_log,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "cust_tx_1m": cust_tx_1m,
            "cust_tx_5m": cust_tx_5m,
            "cust_tx_1h": cust_tx_1h,
            "dev_tx_1m": dev_tx_1m,
            "dev_tx_5m": dev_tx_5m,
            "dev_tx_1h": dev_tx_1h,
            "ip_tx_1m": ip_tx_1m,
            "ip_tx_5m": ip_tx_5m,
            "ip_tx_1h": ip_tx_1h,
            "accounts_per_device_1h": accounts_per_device_1h,
            "accounts_per_ip_1h": accounts_per_ip_1h,
            "cards_per_device_1h": cards_per_device_1h,
            "cust_avg_amount_diff": cust_avg_amount_diff,
            "cust_tx_interval": cust_tx_interval,
            "city_change_1h": city_change_1h,
            "is_fraud": is_fraud,
            "pattern": pattern
        }

    def update_state(self, event: Dict[str, Any]):
        """
        Update the feature extractor's memory with the current transaction context.
        Applies a 1-hour window pruning optimization to prevent excessive memory usage.
        """
        cust_id = event["customer_id"]
        dev_id = event["device"]["device_id"]
        ip_hash = event["device"]["ip_hash"]
        card_fp = event["payment_method"]["fingerprint_hash"]
        amount = event["amount_inr"]
        city = event["device"]["geo_city"]
        
        t = parse_ts(event["timestamp"])
        
        # 1. Update customer tx times
        if cust_id not in self.cust_txs:
            self.cust_txs[cust_id] = []
        self.cust_txs[cust_id].append(t)
        
        # Prune customer txs older than 1h
        self.cust_txs[cust_id] = [ts for ts in self.cust_txs[cust_id] if (t - ts).total_seconds() <= 3600]
        
        # 2. Update device history
        if dev_id not in self.dev_txs:
            self.dev_txs[dev_id] = []
        self.dev_txs[dev_id].append((t, cust_id, card_fp))
        
        # Prune device txs older than 1h
        self.dev_txs[dev_id] = [(ts, cid, fp) for ts, cid, fp in self.dev_txs[dev_id] if (t - ts).total_seconds() <= 3600]
        
        # 3. Update IP history
        if ip_hash not in self.ip_txs:
            self.ip_txs[ip_hash] = []
        self.ip_txs[ip_hash].append((t, cust_id))
        
        # Prune IP txs older than 1h
        self.ip_txs[ip_hash] = [(ts, cid) for ts, cid in self.ip_txs[ip_hash] if (t - ts).total_seconds() <= 3600]
        
        # 4. Update running sum/counts
        self.cust_running_count[cust_id] = self.cust_running_count.get(cust_id, 0) + 1
        self.cust_running_sum[cust_id] = self.cust_running_sum.get(cust_id, 0.0) + amount
        
        # 5. Update last txn info
        self.cust_last_txn[cust_id] = (t, city)

def process_file(input_file: str, output_file: str):
    """Utility to process all events in a jsonl file chronologically."""
    extractor = StreamingFeatureExtractor()
    total_processed = 0
    
    # Standard output directory setup
    import os
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    with open(input_file, 'r', encoding='utf-8') as fin, open(output_file, 'w', encoding='utf-8') as fout:
        for line in fin:
            if not line.strip():
                continue
            event = json.loads(line)
            
            # 1. Extract feature vector based on state up to t-1
            features = extractor.extract_features(event)
            
            # 2. Update state with transaction t
            extractor.update_state(event)
            
            # 3. Write output
            fout.write(json.dumps(features) + "\n")
            
            total_processed += 1
            if total_processed % 20000 == 0:
                print(f"Processed {total_processed} events...")
                
    print(f"Done! Extracted features for {total_processed} events. Output saved to {output_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Streaming Feature Extractor Pipeline")
    parser.add_argument("--input", type=str, default="data/generated/transactions.jsonl", help="Input transaction jsonl")
    parser.add_argument("--output", type=str, default="data/generated/features.jsonl", help="Output feature vector jsonl")
    args = parser.parse_args()
    
    process_file(args.input, args.output)
