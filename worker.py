# DEMO WORKER
import socket
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicMLP(nn.Module):
    """Dynamic MLP with up/gate/down projections and swish activation"""
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.up_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.gate_proj = nn.Linear(input_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, input_size, bias=False)
    
    def forward(self, x):
        # SwiGLU: up_proj(x) * swish(gate_proj(x))
        up = self.up_proj(x)
        gate = self.gate_proj(x)
        hidden = up * F.silu(gate)  # SiLU is swish
        output = self.down_proj(hidden)
        return output

class Worker:
    def __init__(self, server_host='localhost', server_port=6000, worker_id=0):
        self.server_host = server_host
        self.server_port = server_port
        self.worker_id = worker_id
        self.mlp_layers = {}  # layer_idx -> DynamicMLP
    
    def send_large_data(self, conn, data):
        pickled = pickle.dumps(data)
        size = len(pickled)
        conn.send(size.to_bytes(8, 'big'))
        conn.sendall(pickled)
    
    def recv_large_data(self, conn):
        size_bytes = b''
        while len(size_bytes) < 8:
            chunk = conn.recv(8 - len(size_bytes))
            if not chunk:
                return None
            size_bytes += chunk
        
        size = int.from_bytes(size_bytes, 'big')
        data = b''
        while len(data) < size:
            chunk = conn.recv(min(size - len(data), 1048576))
            if not chunk:
                raise ConnectionError(f"Connection closed")
            data += chunk
        return pickle.loads(data)
        
    def register(self):
        import time
        max_retries = 10
        retry_delay = 2
        
        for attempt in range(max_retries):
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.connect((self.server_host, self.server_port))
                sock.send(b"REGISTER_WORKER")
                
                response = sock.recv(1024).decode()
                if response == "OK":
                    print(f">>> Worker {self.worker_id} registered")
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
        print(f">>> Worker {self.worker_id} waiting...")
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
                    
                if task['cmd'] == 'CONFIGURE_MLP':
                    self.configure_mlp(task)
                elif task['cmd'] == 'COMPUTE':
                    result = self.compute_mlp(task)
                    self.send_large_data(self.connection, result)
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
    
    def configure_mlp(self, config):
        """Configure MLP layers with specified sizes"""
        layers_config = config['layers']  # {layer_idx: {'input_size': X, 'hidden_size': Y}}
        
        print(f">>> Configuring {len(layers_config)} MLP layers...")
        for layer_idx, sizes in layers_config.items():
            input_size = sizes['input_size']
            hidden_size = sizes['hidden_size']
            self.mlp_layers[layer_idx] = DynamicMLP(input_size, hidden_size)
            print(f">>>   Layer {layer_idx}: {input_size} -> {hidden_size} -> {input_size}")
        
        print(f">>> Worker {self.worker_id} configured and ready!")
    
    def compute_mlp(self, task):
        """Compute MLP forward pass"""
        layer_idx = task['layer']
        x = task['input'].detach()
        
        if layer_idx not in self.mlp_layers:
            raise ValueError(f"Layer {layer_idx} not configured")
        
        with torch.no_grad():
            output = self.mlp_layers[layer_idx](x)
        
        return {
            'layer': layer_idx,
            'output': output.detach()
        }


if __name__ == "__main__":
    import sys
    worker_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    worker = Worker(worker_id=worker_id)
    if worker.register():
        worker.wait_for_work()
