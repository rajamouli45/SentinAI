from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class PaymentMethod(BaseModel):
    type: str
    fingerprint_hash: str
    card_network: str

class DeviceInfo(BaseModel):
    device_id: str
    ip_hash: str
    geo_city: str
    user_agent_hash: str

class TransactionEvent(BaseModel):
    transaction_id: str
    timestamp: str
    merchant_id: str
    customer_id: str
    amount_inr: float
    payment_method: PaymentMethod
    device: DeviceInfo
    metadata: Optional[Dict[str, Any]] = None

class FeatureVector(BaseModel):
    transaction_id: str
    timestamp: str
    customer_id: str
    merchant_id: str
    amount_inr: float
    amount_log: float
    hour_of_day: int
    day_of_week: int
    
    # Velocity features
    cust_tx_1m: int
    cust_tx_5m: int
    cust_tx_1h: int
    dev_tx_1m: int
    dev_tx_5m: int
    dev_tx_1h: int
    ip_tx_1m: int
    ip_tx_5m: int
    ip_tx_1h: int
    
    # Entity reuse features
    accounts_per_device_1h: int
    accounts_per_ip_1h: int
    cards_per_device_1h: int
    
    # Behavioral features
    cust_avg_amount_diff: float
    cust_tx_interval: float
    city_change_1h: int
    
    # Target label (only for training / validation)
    is_fraud: int = 0
    pattern: str = "normal"
