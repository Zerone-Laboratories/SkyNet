# SKYNODE - Distributed Neural Network Node
import socket
import pickle
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

class Perceptron(nn.Module):
    """Single perceptron unit with swish activation"""
    def __init__(self, input_size):
        super().__init__()
        self.up = nn.Linear(input_size, 1, bias=False)
        self.gate = nn.Linear(input_size, 1, bias=False)
        self.down = nn.Linear(1, input_size, bias=False)
    
    def forward(self, x):
        # SwiGLU for single neuron: up(x) * swish(gate(x))
        up_out = self.up(x)
        gate_out = self.gate(x)
        hidden = up_out * F.silu(gate_out)
        return self.down(hidden)

class PerceptronBank(nn.Module):
    """Bank of perceptrons - can hold 1 or many neurons"""
    def __init__(self, input_size, num_neurons):
        super().__init__()
        self.input_size = input_size
        self.num_neurons = num_neurons
        # Up/gate/down projections for all neurons at once
        self.up_proj = nn.Linear(input_size, num_neurons, bias=False)
        self.gate_proj = nn.Linear(input_size, num_neurons, bias=False)
        self.down_proj = nn.Linear(num_neurons, input_size, bias=False)
    
    def forward(self, x):
        # SwiGLU: up_proj(x) * swish(gate_proj(x))
        up = self.up_proj(x)
        gate = self.gate_proj(x)
        hidden = up * F.silu(gate)
        return self.down_proj(hidden)

class SkyNode:
    """
    SkyNode - A distributed compute node in the SkyNet cluster.
    
    Architecture:
    - Each node belongs to a Cluster ID
    - All nodes with the same Cluster ID form a single MLP layer
    - Each node can have 1 or many perceptrons (neurons)
    - Nodes in the same cluster aggregate their outputs
    """
    def __init__(self, server_host='http://35.184.98.47', server_port=3001, node_id=0):
        self.server_host = server_host
        self.server_port = server_port  # None = use default port (443 for https, 80 for http)
        self.node_id = node_id
        self.cluster_id = None  # Will be assigned by server
        self.perceptron_bank = None  # PerceptronBank for this node
        self.layer_banks = {}  # layer_idx -> PerceptronBank
    
    def send_large_data(self, conn, data):
        pickled = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
        size = len(pickled)
        header = b'M' + size.to_bytes(8, 'big')
        conn.send(header)
        conn.sendall(pickled)
    
    def recv_large_data(self, conn):
        msg_type = conn.recv(1)
        if not msg_type:
            return None

        layer_idx = None
        if msg_type == b'W':
            layer_bytes = b''
            while len(layer_bytes) < 4:
                chunk = conn.recv(4 - len(layer_bytes))
                if not chunk:
                    return None
                layer_bytes += chunk
            layer_idx = int.from_bytes(layer_bytes, 'big')

            size_bytes = b''
            while len(size_bytes) < 8:
                chunk = conn.recv(8 - len(size_bytes))
                if not chunk:
                    return None
                size_bytes += chunk
        else:
            size_bytes = b''
            while len(size_bytes) < 8:
                chunk = conn.recv(8 - len(size_bytes))
                if not chunk:
                    return None
                size_bytes += chunk
        
        size = int.from_bytes(size_bytes, 'big')
        
        # Sanity check - reject suspiciously large sizes (> 500MB)
        if size > 500 * 1024 * 1024:
            raise ValueError(f"Received suspicious size: {size} bytes (raw: {size_bytes.hex()})")
        
        # Also check for zero or negative-looking sizes
        if size == 0:
            raise ValueError(f"Received zero size (raw: {size_bytes.hex()})")
        
        data = b''
        last_pct = -1
        while len(data) < size:
            remaining = size - len(data)
            chunk = conn.recv(min(remaining, 1048576))
            if not chunk:
                raise ConnectionError(f"Connection closed while receiving (got {len(data)}/{size} bytes)")
            data += chunk

            if msg_type == b'W' and size > 0:
                pct = int(len(data) * 100 / size)
                if pct != last_pct:
                    last_pct = pct
                    bar_len = 30
                    filled = int(bar_len * pct / 100)
                    bar = "#" * filled + "-" * (bar_len - filled)
                    label = f"Layer {layer_idx}" if layer_idx is not None else "Weights"
                    sys.stdout.write(f"\r>>> {label} download [{bar}] {pct}%")
                    sys.stdout.flush()
        if msg_type == b'W':
            sys.stdout.write("\n")
            sys.stdout.flush()
        
        try:
            return pickle.loads(data)
        except Exception as e:
            # Debug: show first bytes of received data
            preview = data[:50].hex() if len(data) >= 50 else data.hex()
            raise ValueError(f"Pickle failed (size={size}, preview={preview}): {e}")
        
    def register(self):
        import time
        from urllib.parse import urlparse
        max_retries = 10
        retry_delay = 2
        
        # Parse the server host URL
        parsed = urlparse(self.server_host)
        if parsed.scheme:
            # URL format (e.g., https://example.com)
            host = parsed.hostname
            if self.server_port is not None:
                port = self.server_port
            elif parsed.port:
                port = parsed.port
            else:
                port = 443 if parsed.scheme == 'https' else 80
        else:
            # Plain hostname/IP
            host = self.server_host
            port = self.server_port if self.server_port is not None else 6000
        
        for attempt in range(max_retries):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((host, port))
                sock.send(b"REGISTER_NODE")
                
                # Only receive the exact "OK" response (2 bytes) to avoid
                # consuming data from subsequent messages
                response = sock.recv(2).decode()
                if response == "OK":
                    print(f">>> SkyNode {self.node_id} registered")
                    self.connection = sock
                    return True
                return False
            except ConnectionRefusedError:
                print(f">>> Connection refused, retrying in {retry_delay}s... ({attempt+1}/{max_retries})")
                time.sleep(retry_delay)
            except Exception as e:
                print(f">>> Connection error: {e}")
                return False
        
        print(f">>> Failed to connect after {max_retries} attempts")
        return False
    
    def wait_for_work(self):
        print(f">>> SkyNode {self.node_id} waiting...")
        while True:
            try:
                task = self.recv_large_data(self.connection)
                if not task:
                    print(f">>> Connection closed, reconnecting...")
                    self.connection.close()
                    if self.register():
                        continue
                    else:
                        break
                    
                if task['cmd'] == 'CONFIGURE_NODE':
                    self.configure_node(task)
                elif task['cmd'] == 'LOAD_WEIGHTS':
                    self.load_weights(task)
                elif task['cmd'] == 'COMPUTE':
                    result = self.compute(task)
                    self.send_large_data(self.connection, result)
                elif task['cmd'] == 'PING':
                    # Respond to health check
                    pong = {'cmd': 'PONG', 'node_id': self.node_id, 'timestamp': task.get('timestamp')}
                    self.send_large_data(self.connection, pong)
            except ConnectionError as e:
                print(f">>> Connection error: {e}, reconnecting...")
                try:
                    self.connection.close()
                except:
                    pass
                if self.register():
                    continue
                else:
                    break
            except Exception as e:
                print(f">>> Error: {e}")
                import traceback
                traceback.print_exc()
                break
    
    def configure_node(self, config):
        """Configure this node with cluster assignment and perceptron count"""
        self.cluster_id = config['cluster_id']
        num_neurons = config['num_neurons']
        input_size = config['input_size']
        layers_config = config.get('layers', {})
        
        print(f">>> SkyNode {self.node_id} assigned to Cluster {self.cluster_id}")
        print(f">>> Creating {num_neurons} perceptron(s) per layer...")
        
        # Create perceptron banks for each layer
        for layer_idx, layer_config in layers_config.items():
            layer_input_size = layer_config.get('input_size', input_size)
            layer_neurons = layer_config.get('num_neurons', num_neurons)
            self.layer_banks[layer_idx] = PerceptronBank(layer_input_size, layer_neurons)
            print(f">>>   Layer {layer_idx}: {layer_neurons} neurons (input: {layer_input_size})")
        
        print(f">>> SkyNode {self.node_id} ready! (Cluster {self.cluster_id})")
    
    def load_weights(self, task):
        """Load pretrained weights into a layer's PerceptronBank"""
        layer_idx = task['layer_idx']
        weights = task['weights']
        
        if layer_idx not in self.layer_banks:
            print(f">>> ERROR: Layer {layer_idx} not configured")
            return
        
        bank = self.layer_banks[layer_idx]
        
        # Verify shapes match
        expected_shapes = {
            'up_proj': bank.up_proj.weight.shape,
            'gate_proj': bank.gate_proj.weight.shape,
            'down_proj': bank.down_proj.weight.shape
        }
        
        for name, expected in expected_shapes.items():
            received = weights[name].shape
            if received != expected:
                print(f">>> ERROR: Shape mismatch for {name}: expected {expected}, got {received}")
                return
        
        # Load the weight slices into the PerceptronBank
        with torch.no_grad():
            bank.up_proj.weight.data.copy_(weights['up_proj'])
            bank.gate_proj.weight.data.copy_(weights['gate_proj'])
            bank.down_proj.weight.data.copy_(weights['down_proj'])
        
        # Verify weights were loaded (check they're not all zeros)
        up_mean = bank.up_proj.weight.data.abs().mean().item()
        gate_mean = bank.gate_proj.weight.data.abs().mean().item()
        down_mean = bank.down_proj.weight.data.abs().mean().item()
        
        print(f">>> Layer {layer_idx}: Loaded {weights['up_proj'].shape[0]} neurons (mean abs: up={up_mean:.4f}, gate={gate_mean:.4f}, down={down_mean:.4f})")
    
    def compute(self, task):
        """Compute forward pass through this node's perceptrons"""
        layer_idx = task['layer']
        cluster_id = task.get('cluster_id', self.cluster_id)
        x = task['input'].detach()
        
        # Only compute if this task is for our cluster
        if cluster_id != self.cluster_id:
            return {'layer': layer_idx, 'output': None, 'cluster_id': self.cluster_id}
        
        if layer_idx not in self.layer_banks:
            raise ValueError(f"Layer {layer_idx} not configured on this node")
        
        with torch.no_grad():
            output = self.layer_banks[layer_idx](x)
        
        return {
            'layer': layer_idx,
            'output': output.detach(),
            'cluster_id': self.cluster_id,
            'node_id': self.node_id
        }


if __name__ == "__main__":
    import sys
    node_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    node = SkyNode(node_id=node_id)
    if node.register():
        node.wait_for_work()
