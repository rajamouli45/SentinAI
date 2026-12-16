import collections
import networkx as nx
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple
from features.extractor import parse_ts

class EntityGraphEngine:
    def __init__(self, window_seconds: int = 3600):
        # Bi-partite entity relationship graph
        self.graph = nx.Graph()
        
        # Double-ended queue for fast chronological popping: (timestamp, sorted_edge)
        self.edge_history = collections.deque()
        
        # Edge occurrence counts to deduplicate multiple transactions on same edge
        self.edge_counts = collections.Counter()
        
        self.window_seconds = window_seconds

    def get_features(self, event: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract graph risk features for the transaction at time t based strictly on history up to t-1.
        Does NOT modify the graph state.
        """
        cust_id = event["customer_id"]
        dev_id = event["device"]["device_id"]
        ip_hash = event["device"]["ip_hash"]
        card_fp = event["payment_method"]["fingerprint_hash"]
        
        # 1. Accounts per device/IP/card (linked accounts count)
        linked_accounts = set()
        
        if self.graph.has_node(cust_id):
            # Find all nodes in the connected component
            component = nx.node_connected_component(self.graph, cust_id)
            for node in component:
                if node != cust_id and (node.startswith("C_") or node.startswith("cust_")):
                    linked_accounts.add(node)
        else:
            # If customer not in graph, look at neighbors of the referenced infrastructure
            for entity in [dev_id, ip_hash, card_fp]:
                if self.graph.has_node(entity):
                    for neighbor in self.graph.neighbors(entity):
                        if neighbor != cust_id and (neighbor.startswith("C_") or neighbor.startswith("cust_")):
                            linked_accounts.add(neighbor)
                            
        linked_accounts_count = len(linked_accounts)
        
        # 2. Shared infrastructure count
        shared_infra_count = 0
        for entity in [dev_id, ip_hash, card_fp]:
            if self.graph.has_node(entity):
                cust_neighbors = [
                    neighbor for neighbor in self.graph.neighbors(entity)
                    if neighbor.startswith("C_") or neighbor.startswith("cust_")
                ]
                if len(cust_neighbors) > 0 and cust_id not in cust_neighbors:
                    shared_infra_count += 1
                elif len(cust_neighbors) > 1 and cust_id in cust_neighbors:
                    shared_infra_count += 1
                    
        # Compute graph risk score (0 to 100)
        parent_score = (linked_accounts_count / 15.0 * 60.0) + (shared_infra_count / 3.0 * 40.0)
        graph_risk_score = float(min(max(parent_score, 0.0), 100.0))
        
        return {
            "linked_accounts_count": linked_accounts_count,
            "shared_infra_count": shared_infra_count,
            "graph_risk_score": graph_risk_score
        }

    def update_graph(self, event: Dict[str, Any]):
        """
        Dynamically insert edges and prune expired ones in O(1) amortized time.
        """
        cust_id = event["customer_id"]
        dev_id = event["device"]["device_id"]
        ip_hash = event["device"]["ip_hash"]
        card_fp = event["payment_method"]["fingerprint_hash"]
        
        t = parse_ts(event["timestamp"])
        
        # Undirected graph edges: sort the tuple so representation is deterministic
        new_edges = [
            (min(cust_id, dev_id), max(cust_id, dev_id)),
            (min(cust_id, ip_hash), max(cust_id, ip_hash)),
            (min(cust_id, card_fp), max(cust_id, card_fp))
        ]
        
        # Add new edges to graph if not present, and increment counts
        for edge in new_edges:
            if self.edge_counts[edge] == 0:
                self.graph.add_edge(*edge)
            self.edge_counts[edge] += 1
            self.edge_history.append((t, edge))
            
        # Prune expired edges from the left side of the queue
        cutoff = t - timedelta(seconds=self.window_seconds)
        while self.edge_history and self.edge_history[0][0] < cutoff:
            _, edge = self.edge_history.popleft()
            self.edge_counts[edge] -= 1
            if self.edge_counts[edge] == 0:
                # Remove edge from networkx representation
                self.graph.remove_edge(*edge)
                del self.edge_counts[edge]
                
        # Clean up isolated nodes (nodes with 0 degree)
        # Note: NetworkX graph.remove_edge does not delete nodes automatically.
        # We can occasionally prune nodes or check degrees, but having degree=0 nodes
        # doesn't affect bfs/dfs reachability of connected components. To prevent memory
        # leak, we can remove the nodes:
        for node in [cust_id, dev_id, ip_hash, card_fp]:
            if self.graph.has_node(node) and self.graph.degree(node) == 0:
                self.graph.remove_node(node)

if __name__ == "__main__":
    # Smoke test graph update
    engine = EntityGraphEngine()
    
    mock_txn = {
        "customer_id": "C_001",
        "timestamp": "2026-08-01T12:00:00Z",
        "payment_method": {"fingerprint_hash": "card_A"},
        "device": {
            "device_id": "dev_X",
            "ip_hash": "ip_Y",
            "geo_city": "Mumbai"
        }
    }
    
    feats = engine.get_features(mock_txn)
    print("Initial Features:", feats)
    engine.update_graph(mock_txn)
    
    mock_txn_2 = {
        "customer_id": "C_002",
        "timestamp": "2026-08-01T12:10:00Z",
        "payment_method": {"fingerprint_hash": "card_B"},
        "device": {
            "device_id": "dev_X", # shares dev_X
            "ip_hash": "ip_Z",
            "geo_city": "Mumbai"
        }
    }
    
    feats_2 = engine.get_features(mock_txn_2)
    print("Second Txn Features (sharing dev_X):", feats_2)
