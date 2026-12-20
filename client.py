import socket
import pickle
import sys
import argparse

class InferenceClient:
    def __init__(self, server_host='35.184.98.47', server_port=3001):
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
    
    def init_weights(self):
        """Trigger weight distribution on the server"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect((self.server_host, self.server_port))
        
        sock.send(b"INIT_WEIGHTS")
        
        response = sock.recv(1024).decode()
        sock.close()
        
        if response.startswith("OK"):
            if response == "OK:ALREADY_DONE":
                print(">>> Weights were already distributed")
            else:
                print(">>> Weights distributed successfully")
            return True
        else:
            print(f">>> Failed to init weights: {response}")
            return False
    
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
    parser = argparse.ArgumentParser(description='SkyNet Inference Client')
    parser.add_argument('--init-weights', action='store_true', 
                        help='Trigger weight distribution to nodes')
    parser.add_argument('--host', type=str, default='35.184.98.47',
                        help='Server host (default: localhost)')
    parser.add_argument('--port', type=int, default=3001,
                        help='Server port (default: 3001)')
    parser.add_argument('--max-tokens', type=int, default=20,
                        help='Maximum tokens to generate (default: 20)')
    parser.add_argument('text', nargs='?', default=None,
                        help='Text prompt for inference')
    
    args = parser.parse_args()
    
    client = InferenceClient(server_host=args.host, server_port=args.port)
    
    if args.init_weights:
        client.init_weights()
    elif args.text:
        print(f">>> Sending inference request: {args.text}")
        print(f">>> Max tokens: {args.max_tokens}")
        
        result = client.infer(args.text, max_tokens=args.max_tokens)
        
        print(f"\n>>> Input: {result['input']}")
        print(f">>> Generated: {result['generated']}")
    else:
        parser.print_help()
