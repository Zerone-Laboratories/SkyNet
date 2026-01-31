import socket
import pickle
import sys

class InferenceClient:
    def __init__(self, server_host='localhost', server_port=6000):
        self.server_host = server_host
        self.server_port = server_port
    
    def recv_large_data(self, conn):
        """Receive size-prefixed data matching server protocol"""
        # First read 8 bytes for size
        size_bytes = b''
        while len(size_bytes) < 8:
            chunk = conn.recv(8 - len(size_bytes))
            if not chunk:
                return None
            size_bytes += chunk
        
        size = int.from_bytes(size_bytes, 'big')
        
        # Then read the actual data
        data = b''
        while len(data) < size:
            chunk = conn.recv(min(4096, size - len(data)))
            if not chunk:
                return None
            data += chunk
        
        return pickle.loads(data)
    
    def infer(self, text, max_tokens=20):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((self.server_host, self.server_port))
        
        # Send inference request with max_tokens
        sock.send(f"INFERENCE:{max_tokens}:{text}".encode())
        
        # Try to receive - first check if it's an error (plain text)
        first_bytes = sock.recv(8)
        
        if first_bytes.startswith(b"ERROR:"):
            # Read the rest of the error
            rest = sock.recv(1024)
            error_msg = (first_bytes + rest).decode()
            sock.close()
            raise RuntimeError(f"Server error: {error_msg}")
        
        # Otherwise it's size-prefixed data
        size = int.from_bytes(first_bytes, 'big')
        data = b''
        while len(data) < size:
            chunk = sock.recv(min(4096, size - len(data)))
            if not chunk:
                break
            data += chunk
        
        sock.close()
        
        result = pickle.loads(data)
        return result

if __name__ == "__main__":
    text = sys.argv[1] if len(sys.argv) > 1 else "Hello world"
    max_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    
    client = InferenceClient()
    print(f">>> Sending inference request: {text}")
    print(f">>> Max tokens: {max_tokens}")
    
    result = client.infer(text, max_tokens=max_tokens)
    
    print(f"\n>>> Input: {result['input']}")
    print(f">>> Generated: {result['generated']}")
