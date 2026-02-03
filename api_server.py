# SKYNET WEB API SERVER
import json
import socket
import threading
import time
from datetime import datetime
from flask import Flask, jsonify, request
from flask_cors import CORS
from core.skycore import SkyNet

class SkyNetAPI:
    """
    Web API service for monitoring SkyNet distributed neural network cluster.
    Provides real-time information about connected nodes, clusters, and processing status.
    """
    
    def __init__(self, skynet_instance, api_host='0.0.0.0', api_port=5000):
        self.skynet = skynet_instance
        self.api_host = api_host
        self.api_port = api_port
        
        # Initialize Flask app
        self.app = Flask(__name__)
        CORS(self.app)  # Enable CORS for web interfaces
        
        # Monitoring data
        self.node_stats = {}
        self.cluster_stats = {}
        self.processing_status = {
            'active': False,
            'current_layer': None,
            'total_layers': 0,
            'start_time': None,
            'requests_processed': 0
        }
        
        # Setup routes
        self.setup_routes()
    
    def setup_routes(self):
        """Configure API endpoints"""
        
        @self.app.route('/api/status', methods=['GET'])
        def get_system_status():
            """Get overall system status"""
            return jsonify({
                'status': 'online',
                'timestamp': datetime.now().isoformat(),
                'model_ready': self.skynet.model_ready,
                'model_name': self.skynet.modelname,
                'processing': self.processing_status
            })
        
        @self.app.route('/api/nodes', methods=['GET'])
        def get_nodes_info():
            """Get information about all connected nodes"""
            nodes_info = []
            total_neurons = 0
            
            for node_id, conn in enumerate(self.skynet.nodes):
                # Assume connection is active if it exists in the list
                # Don't modify socket timeout as it breaks the connection!
                active = conn is not None
                
                # Get node stats
                node_data = {
                    'node_id': node_id,
                    'active': active,
                    'address': getattr(conn, '_address', 'unknown'),
                    'cluster_id': self.get_node_cluster(node_id),
                    'neurons_assigned': self.get_node_neurons(node_id),
                    'processing_layers': self.get_node_layers(node_id)
                }
                
                total_neurons += node_data['neurons_assigned']
                nodes_info.append(node_data)
            
            return jsonify({
                'total_nodes': len(self.skynet.nodes),
                'active_nodes': sum(1 for node in nodes_info if node['active']),
                'total_neurons': total_neurons,
                'nodes': nodes_info
            })
        
        @self.app.route('/api/clusters', methods=['GET'])
        def get_clusters_info():
            """Get information about node clusters"""
            clusters_info = []
            
            for cluster_id, cluster_nodes in self.skynet.clusters.items():
                cluster_neurons = 0
                active_nodes = 0
                
                for node_id, conn in cluster_nodes:
                    # Assume active if connection exists - don't modify socket!
                    if conn is not None:
                        active_nodes += 1
                    cluster_neurons += self.get_node_neurons(node_id)
                
                clusters_info.append({
                    'cluster_id': cluster_id,
                    'total_nodes': len(cluster_nodes),
                    'active_nodes': active_nodes,
                    'total_neurons': cluster_neurons,
                    'node_ids': [node_id for node_id, _ in cluster_nodes]
                })
            
            return jsonify({
                'total_clusters': len(self.skynet.clusters),
                'clusters': clusters_info
            })
        
        @self.app.route('/api/model', methods=['GET'])
        def get_model_info():
            """Get information about the loaded model"""
            if not self.skynet.model or not self.skynet.config:
                return jsonify({'error': 'Model not loaded'}), 404
            
            # Get layer information
            try:
                layers = self.skynet.get_model_layers()
                num_layers = len(layers)
                
                if num_layers > 0:
                    input_size, hidden_size = self.skynet.get_mlp_dimensions(layers[0])
                else:
                    input_size = hidden_size = 0
            except:
                num_layers = getattr(self.skynet.config, 'num_hidden_layers', 0)
                input_size = getattr(self.skynet.config, 'hidden_size', 0)
                hidden_size = getattr(self.skynet.config, 'intermediate_size', 0)
            
            return jsonify({
                'model_name': self.skynet.modelname,
                'model_type': self.skynet.model_type,
                'num_layers': num_layers,
                'hidden_size': input_size,
                'mlp_size': hidden_size,
                'vocab_size': getattr(self.skynet.config, 'vocab_size', 0),
                'model_ready': self.skynet.model_ready
            })
        
        @self.app.route('/api/performance', methods=['GET'])
        def get_performance_metrics():
            """Get performance and processing metrics"""
            # Calculate distribution efficiency
            total_nodes = len(self.skynet.nodes)
            effective_nodes = sum(1 for cluster in self.skynet.clusters.values() 
                                for _ in cluster)
            
            efficiency = (effective_nodes / total_nodes * 100) if total_nodes > 0 else 0
            
            return jsonify({
                'node_utilization': f"{efficiency:.1f}%",
                'total_requests_processed': self.processing_status['requests_processed'],
                'current_processing': self.processing_status['active'],
                'model_ready': self.skynet.model_ready,
                'uptime_seconds': time.time() - getattr(self, 'start_time', time.time())
            })
        
        @self.app.route('/api/node/<int:node_id>', methods=['GET'])
        def get_node_detail(node_id):
            """Get detailed information about a specific node"""
            if node_id >= len(self.skynet.nodes):
                return jsonify({'error': 'Node not found'}), 404
            
            conn = self.skynet.nodes[node_id]
            # Don't modify socket timeout - it breaks the connection!
            active = conn is not None
            address = getattr(conn, '_address', 'unknown')
            
            return jsonify({
                'node_id': node_id,
                'active': active,
                'address': address,
                'cluster_id': self.get_node_cluster(node_id),
                'neurons_assigned': self.get_node_neurons(node_id),
                'processing_layers': self.get_node_layers(node_id),
                'last_active': datetime.now().isoformat()
            })
        
        @self.app.route('/api/health', methods=['GET'])
        def health_check():
            """Simple health check endpoint"""
            return jsonify({
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'service': 'SkyNet API'
            })
    
    def get_node_cluster(self, node_id):
        """Get the cluster ID for a specific node"""
        for cluster_id, cluster_nodes in self.skynet.clusters.items():
            for nid, _ in cluster_nodes:
                if nid == node_id:
                    return cluster_id
        return None
    
    def get_node_neurons(self, node_id):
        """Calculate number of neurons assigned to a node"""
        if not self.skynet.model_ready or not self.skynet.clusters:
            return 0
        
        try:
            layers = self.skynet.get_model_layers()
            if len(layers) > 0:
                _, hidden_size = self.skynet.get_mlp_dimensions(layers[0])
                effective_nodes = len([n for cluster in self.skynet.clusters.values() 
                                     for n in cluster])
                neurons_per_node = hidden_size // effective_nodes
                remainder = hidden_size % effective_nodes
                
                # Check if this node gets an extra neuron
                return neurons_per_node + (1 if node_id < remainder else 0)
        except:
            pass
        
        return 0
    
    def get_node_layers(self, node_id):
        """Get list of layers this node processes"""
        if not self.skynet.model_ready:
            return []
        
        try:
            layers = self.skynet.get_model_layers()
            return list(range(len(layers)))  # All nodes process all layers in current architecture
        except:
            return []
    
    def update_processing_status(self, active=False, layer=None, total_layers=0):
        """Update processing status for monitoring"""
        self.processing_status.update({
            'active': active,
            'current_layer': layer,
            'total_layers': total_layers
        })
        
        if active and self.processing_status['start_time'] is None:
            self.processing_status['start_time'] = time.time()
        elif not active:
            self.processing_status['start_time'] = None
            if active is False:  # Completed processing
                self.processing_status['requests_processed'] += 1
    
    def start(self):
        """Start the API server"""
        self.start_time = time.time()
        print(f"Starting SkyNet API server on {self.api_host}:{self.api_port}")
        print(f"API endpoints available:")
        print(f"  - GET /api/status - System status")
        print(f"  - GET /api/nodes - Connected nodes info")
        print(f"  - GET /api/clusters - Cluster information") 
        print(f"  - GET /api/model - Model information")
        print(f"  - GET /api/performance - Performance metrics")
        print(f"  - GET /api/node/<id> - Specific node details")
        print(f"  - GET /api/health - Health check")
        
        self.app.run(
            host=self.api_host, 
            port=self.api_port, 
            debug=False,
            threaded=True
        )

def create_api_server(skynet_instance, api_port=5000):
    """Factory function to create an API server for a SkyNet instance"""
    return SkyNetAPI(skynet_instance, api_port=api_port)

if __name__ == "__main__":
    # Demo usage - you would typically integrate this with your existing SkyNet server
    print("SkyNet API Server - Demo Mode")
    print("To integrate with your SkyNet server, use:")
    print("  from api_server import SkyNetAPI")
    print("  api = SkyNetAPI(your_skynet_instance)")
    print("  # Start API in a separate thread")
    print("  import threading")
    print("  threading.Thread(target=api.start, daemon=True).start()")
    
    # Create a minimal SkyNet instance for demo
    demo_skynet = SkyNet()
    api = SkyNetAPI(demo_skynet)
    api.start()