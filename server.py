# DEMO SERVER
import socket
import sys
import threading
from core.skycore import SkyNet
from api_server import SkyNetAPI

class SkyServer(SkyNet):
    def __init__(self, host='0.0.0.0', port=3001, api_port=5000):
        super().__init__(host, port)
        self.api_port = api_port
        self.api_server = None
        self.logger.info("Zerone Laboratories\nSkyNet")
        self.logger.info(f"Initializing SkyServer on {host}:{port}")
        self.logger.info(f"Web API will be available on port {api_port}")
    

    
    def start_api_server(self):
        """Start the web API server in a separate thread"""
        self.api_server = SkyNetAPI(self, api_port=self.api_port)
        api_thread = threading.Thread(target=self.api_server.start, daemon=True)
        api_thread.start()
        self.logger.info(f"✓ Web API server started on port {self.api_port}")
    
    def start(self):
        self.logger.info("Loading model...")
        self.load_model()
        
        # Start the web API server
        self.start_api_server()
        
        # Start health monitoring
        self.start_health_monitor()
        
        self.logger.info("Waiting for SkyNodes to connect...")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(10)
        self.logger.info(f"✓ Listening on {self.host}:{self.port}")
        self.logger.info(f"✓ Web API available at http://localhost:{self.api_port}/api/status")
        
        try:
            while True:
                conn, addr = sock.accept()
                try:
                    data = conn.recv(1024).decode()
                except UnicodeDecodeError:
                    self.logger.warning(f"Invalid data from {addr} (non-UTF8), closing connection")
                    conn.close()
                    continue
                except Exception as e:
                    self.logger.warning(f"Error receiving from {addr}: {e}")
                    conn.close()
                    continue
                
                if data == "REGISTER_NODE":
                    self.nodes.append(conn)
                    node_id = len(self.nodes) - 1
                    self.logger.info(f"✓ SkyNode {node_id} registered from {addr}")
                    conn.send(b"OK")
                    
                    node_count = len(self.nodes)
                    
                    if not self.model_ready and node_count >= 4:
                        self.logger.info(f"Minimum nodes reached ({node_count}) - configuring clusters...")
                        self.skysplit()
                        self.current_node_count = node_count
                    elif self.model_ready and node_count != self.current_node_count:
                        # Cancel any pending rebalance timer
                        if self.rebalance_timer:
                            self.rebalance_timer.cancel()
                        
                        # Schedule a delayed rebalance to wait for network to stabilize
                        self.logger.info(f"Node count changed: {self.current_node_count} -> {node_count}, waiting {self.rebalance_delay}s to stabilize...")
                        
                        def delayed_rebalance(target_count):
                            # Only rebalance if node count is still the same
                            current = len(self.nodes)
                            if current == target_count and current >= 4:
                                self.logger.info(f"Network stabilized at {current} nodes - rebalancing...")
                                self.skysplit()
                                self.current_node_count = current
                                self.logger.info("✓ Rebalancing complete - clusters reconfigured")
                            elif current < 4:
                                self.model_ready = False
                                self.logger.warning(f"Not enough nodes ({current}/4) - waiting for more")
                            else:
                                self.logger.info(f"Node count changed during stabilization ({target_count} -> {current}), rescheduling...")
                        
                        self.rebalance_timer = threading.Timer(self.rebalance_delay, delayed_rebalance, args=[node_count])
                        self.rebalance_timer.daemon = True
                        self.rebalance_timer.start()
                    elif not self.model_ready:
                        self.logger.info(f"Waiting for minimum 4 nodes ({node_count}/4)")
                
                elif data == "INIT_WEIGHTS":
                    if len(self.nodes) < 4:
                        self.logger.error("Cannot init weights - not enough nodes")
                        conn.send(b"ERROR:NOT_ENOUGH_NODES")
                        conn.close()
                        continue
                    
                    if not self.nodes_configured:
                        self.logger.error("Cannot init weights - nodes not configured")
                        conn.send(b"ERROR:NODES_NOT_CONFIGURED")
                        conn.close()
                        continue
                    
                    if self.weights_distributed:
                        self.logger.info("Weights already distributed")
                        conn.send(b"OK:ALREADY_DONE")
                        conn.close()
                        continue
                    
                    self.logger.info("Distributing weights to nodes (triggered by client)...")
                    self.distribute_weights()
                    conn.send(b"OK")
                    conn.close()
                
                elif data.startswith("INFERENCE:"):
                    if not self.model_ready:
                        self.logger.error("Model not ready - no nodes available")
                        conn.send(b"ERROR:NO_NODES")
                        conn.close()
                        continue
                    
                    # Parse format: INFERENCE:max_tokens:text
                    parts = data.split(":", 2)
                    if len(parts) == 3:
                        max_tokens = int(parts[1])
                        text = parts[2]
                    else:
                        max_tokens = 20
                        text = data.split(":", 1)[1]
                    
                    self.logger.info(f">>> Inference request: '{text[:50]}...' (max_tokens={max_tokens})")
                    
                    try:
                        # Update API processing status
                        if self.api_server:
                            self.api_server.update_processing_status(active=True)
                        
                        result = self.run_inference(text, max_tokens=max_tokens)
                        self.send_large_data(conn, result)
                        self.logger.info("✓ Inference complete")
                        
                        # Mark processing complete
                        if self.api_server:
                            self.api_server.update_processing_status(active=False)
                            
                    except Exception as e:
                        import traceback
                        self.logger.error(f"Inference failed: {e}")
                        self.logger.error(traceback.format_exc())
                        conn.send(b"ERROR:INFERENCE_FAILED")
                        
                        # Mark processing failed
                        if self.api_server:
                            self.api_server.update_processing_status(active=False)
                    
                    conn.close()
                
                else:
                    self.logger.warning(f"Unknown command from {addr}: {data[:50]}")
                    conn.close()
        
        except KeyboardInterrupt:
            self.logger.info("\n>>> Shutting down server...")
            sock.close()
            sys.exit(0)
    
    def run_inference(self, text, max_tokens=20):
        import torch
        
        # Set inference active flag
        with self.inference_lock:
            self.inference_active = True
            self.inference_cancelled = False
        
        try:
            self.logger.info(f"Tokenizing input...")
            inputs = self.tokenizer(text, return_tensors="pt")
            input_ids = inputs.input_ids
            
            if self.model_type == 'encoder':
                self.logger.error("Encoder-only models don't support text generation")
                return {'input': text, 'generated': text, 'error': 'encoder_only'}
            
            # Disable gradient tracking for inference
            with torch.inference_mode():
                for token_idx in range(max_tokens):
                    # Check if inference was cancelled
                    if self.inference_cancelled:
                        self.logger.warning("Inference cancelled due to node failure")
                        generated_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
                        return {
                            'input': text,
                            'generated': generated_text,
                            'error': 'cancelled',
                            'tokens_generated': token_idx
                        }
                    
                    self.logger.info(f"  Generating token {token_idx + 1}/{max_tokens}...")
                    
                    # Use the new forward_with_distributed_mlp method
                    logits = self.forward_with_distributed_mlp(input_ids)
                    
                    if logits is None:
                        self.logger.error("Forward pass failed - likely node failure")
                        generated_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
                        return {
                            'input': text,
                            'generated': generated_text,
                            'error': 'forward_failed',
                            'tokens_generated': token_idx
                        }
                    
                    next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                    input_ids = torch.cat([input_ids, next_token], dim=-1)
                    
                    if self.tokenizer.eos_token_id and next_token.item() == self.tokenizer.eos_token_id:
                        self.logger.info("EOS token reached")
                        break
                
                generated_text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
            
            return {
                'input': text,
                'generated': generated_text
            }
        finally:
            # Clear inference active flag
            with self.inference_lock:
                self.inference_active = False
                self.inference_cancelled = False

if __name__ == "__main__":
    server = SkyServer()
    server.start()
