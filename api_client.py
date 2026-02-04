#!/usr/bin/env python3
"""
SkyNet API Client - Command line tool for monitoring SkyNet cluster
"""
import requests
import json
import sys
import time
from datetime import datetime

class SkyNetAPIClient:
    def __init__(self, api_base_url="http://localhost:5000"):
        self.api_base_url = api_base_url.rstrip('/')
        
    def make_request(self, endpoint):
        """Make an API request and return the response"""
        try:
            url = f"{self.api_base_url}/api{endpoint}"
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.ConnectionError:
            print(f"❌ Cannot connect to SkyNet API at {self.api_base_url}")
            print("   Make sure the SkyNet server is running with API enabled.")
            return None
        except requests.exceptions.Timeout:
            print(f"⏱️  Timeout connecting to {self.api_base_url}")
            return None
        except requests.exceptions.RequestException as e:
            print(f"❌ API Error: {e}")
            return None
        except json.JSONDecodeError:
            print("❌ Invalid JSON response from API")
            return None
    
    def format_uptime(self, seconds):
        """Format uptime in a human-readable way"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        seconds = int(seconds % 60)
        
        if hours > 0:
            return f"{hours}h {minutes}m {seconds}s"
        elif minutes > 0:
            return f"{minutes}m {seconds}s"
        else:
            return f"{seconds}s"
    
    def print_status(self):
        """Print system status"""
        data = self.make_request('/status')
        if not data:
            return False
            
        print(f"\n🌌 SkyNet Cluster Status")
        print(f"{'='*50}")
        print(f"Status: {'🟢 Online' if data.get('model_ready') else '🟡 Initializing'}")
        print(f"Model: {data.get('model_name', 'Not loaded')}")
        print(f"Timestamp: {data.get('timestamp', 'Unknown')}")
        
        processing = data.get('processing', {})
        if processing.get('active'):
            print(f"Processing: 🔄 Layer {processing.get('current_layer', '?')}/{processing.get('total_layers', '?')}")
        else:
            print(f"Processing: 💤 Idle")
        
        return True
    
    def print_nodes(self):
        """Print nodes information"""
        data = self.make_request('/nodes')
        if not data:
            return False
            
        print(f"\n🔗 Connected Nodes")
        print(f"{'='*50}")
        print(f"Total Nodes: {data.get('total_nodes', 0)}")
        print(f"Active Nodes: {data.get('active_nodes', 0)}")
        print(f"Total Neurons: {data.get('total_neurons', 0)}")
        
        nodes = data.get('nodes', [])
        if nodes:
            print(f"\nNode Details:")
            print(f"{'ID':>3} {'Status':>8} {'Cluster':>7} {'Neurons':>7} {'Address'}")
            print(f"{'-'*45}")
            for node in nodes:
                status = '🟢 Active' if node.get('active') else '🔴 Offline'
                print(f"{node.get('node_id', '?'):>3} {status:>8} {node.get('cluster_id', '?'):>7} {node.get('neurons_assigned', 0):>7} {node.get('address', 'unknown')}")
        
        return True
    
    def print_clusters(self):
        """Print cluster information"""
        data = self.make_request('/clusters')
        if not data:
            return False
            
        print(f"\n🔄 Cluster Information")
        print(f"{'='*50}")
        print(f"Total Clusters: {data.get('total_clusters', 0)}")
        
        clusters = data.get('clusters', [])
        if clusters:
            print(f"\nCluster Details:")
            print(f"{'ID':>3} {'Nodes':>7} {'Active':>6} {'Neurons':>7} {'Node IDs'}")
            print(f"{'-'*45}")
            for cluster in clusters:
                node_ids = ', '.join(map(str, cluster.get('node_ids', [])))
                print(f"{cluster.get('cluster_id', '?'):>3} {cluster.get('total_nodes', 0):>7} {cluster.get('active_nodes', 0):>6} {cluster.get('total_neurons', 0):>7} [{node_ids}]")
        
        return True
    
    def print_model(self):
        """Print model information"""
        data = self.make_request('/model')
        if not data:
            return False
            
        print(f"\n🧠 Model Information")
        print(f"{'='*50}")
        print(f"Model Name: {data.get('model_name', 'Not loaded')}")
        print(f"Model Type: {data.get('model_type', 'Unknown')}")
        print(f"Layers: {data.get('num_layers', 0)}")
        print(f"Hidden Size: {data.get('hidden_size', 0)}")
        print(f"MLP Size: {data.get('mlp_size', 0)}")
        print(f"Vocab Size: {data.get('vocab_size', 0)}")
        print(f"Ready: {'✅ Yes' if data.get('model_ready') else '❌ No'}")
        
        return True
    
    def print_performance(self):
        """Print performance metrics"""
        data = self.make_request('/performance')
        if not data:
            return False
            
        print(f"\n📊 Performance Metrics")
        print(f"{'='*50}")
        print(f"Node Utilization: {data.get('node_utilization', '0%')}")
        print(f"Requests Processed: {data.get('total_requests_processed', 0)}")
        print(f"Currently Processing: {'Yes' if data.get('current_processing') else 'No'}")
        print(f"Model Ready: {'Yes' if data.get('model_ready') else 'No'}")
        print(f"Uptime: {self.format_uptime(data.get('uptime_seconds', 0))}")
        
        return True
    
    def print_node_detail(self, node_id):
        """Print detailed information for a specific node"""
        data = self.make_request(f'/node/{node_id}')
        if not data:
            return False
            
        print(f"\n🖥️ Node {node_id} Details")
        print(f"{'='*50}")
        print(f"Node ID: {data.get('node_id', '?')}")
        print(f"Status: {'🟢 Active' if data.get('active') else '🔴 Offline'}")
        print(f"Address: {data.get('address', 'Unknown')}")
        print(f"Cluster ID: {data.get('cluster_id', '?')}")
        print(f"Neurons Assigned: {data.get('neurons_assigned', 0)}")
        print(f"Processing Layers: {data.get('processing_layers', [])}")
        print(f"Last Active: {data.get('last_active', 'Unknown')}")
        
        return True
    
    def monitor(self, interval=2):
        """Start continuous monitoring"""
        print(f"🔄 Starting continuous monitoring (refresh every {interval}s)")
        print(f"Press Ctrl+C to stop")
        
        try:
            while True:
                # Clear screen (works on most terminals)
                print("\033[2J\033[H", end="")
                
                print(f"SkyNet Cluster Monitor - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                
                # Show all information
                success = True
                success &= self.print_status()
                success &= self.print_nodes()
                success &= self.print_performance()
                
                if not success:
                    print("\n❌ Failed to get data. Check if SkyNet server is running.")
                    break
                
                time.sleep(interval)
                
        except KeyboardInterrupt:
            print(f"\n\n👋 Monitoring stopped.")
    
    def health_check(self):
        """Simple health check"""
        data = self.make_request('/health')
        if data and data.get('status') == 'healthy':
            print("✅ SkyNet API is healthy")
            return True
        else:
            print("❌ SkyNet API health check failed")
            return False

def main():
    """Main CLI interface"""
    if len(sys.argv) < 2:
        print("""
SkyNet API Client - Monitor your distributed neural network cluster

Usage:
    python api_client.py <command> [options]

Commands:
    status      - Show system status
    nodes       - Show connected nodes information
    clusters    - Show cluster information
    model       - Show model information
    performance - Show performance metrics
    node <id>   - Show specific node details
    monitor     - Start continuous monitoring (Ctrl+C to stop)
    health      - Health check
    all         - Show all information

Examples:
    python api_client.py status
    python api_client.py nodes
    python api_client.py node 0
    python api_client.py monitor
""")
        sys.exit(1)
    
    # Parse API base URL from environment or use default
    import os
    api_url = os.getenv('SKYNET_API_URL', 'http://localhost:5000')
    
    client = SkyNetAPIClient(api_url)
    command = sys.argv[1].lower()
    
    if command == 'health':
        client.health_check()
    elif command == 'status':
        client.print_status()
    elif command == 'nodes':
        client.print_nodes()
    elif command == 'clusters':
        client.print_clusters()
    elif command == 'model':
        client.print_model()
    elif command == 'performance':
        client.print_performance()
    elif command == 'node':
        if len(sys.argv) < 3:
            print("❌ Please specify node ID. Example: python api_client.py node 0")
            sys.exit(1)
        try:
            node_id = int(sys.argv[2])
            client.print_node_detail(node_id)
        except ValueError:
            print("❌ Node ID must be a number")
            sys.exit(1)
    elif command == 'monitor':
        interval = 2
        if len(sys.argv) >= 3:
            try:
                interval = int(sys.argv[2])
            except ValueError:
                print("❌ Interval must be a number")
                sys.exit(1)
        client.monitor(interval)
    elif command == 'all':
        client.print_status()
        client.print_nodes()
        client.print_clusters()
        client.print_model()
        client.print_performance()
    else:
        print(f"❌ Unknown command: {command}")
        print("Use 'python api_client.py' for help")
        sys.exit(1)

if __name__ == "__main__":
    main()