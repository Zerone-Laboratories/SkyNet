import socket
import pickle
import torch
import threading
import time
import os
from dotenv import load_dotenv
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM
)
from core.logger import SkyLog

class SkyNet:
    def __init__(self, host='localhost', port=6000):
        # Load environment variables
        load_dotenv()
        
        self.modelname = "Qwen/Qwen2.5-0.5B"
        self.host = host
        self.port = port
        self.tokenizer = None
        self.model = None
        self.model_type = None
        self.config = None
        self.nodes = []  # All connected SkyNodes
        self.clusters = {}  # cluster_id -> list of (node_id, conn)
        self.model_ready = False
        self.nodes_configured = False  # True when nodes have been configured (neurons initialized)
        self.weights_distributed = False  # True when weights have been sent to nodes
        self.auto_init_data = os.getenv('AUTO_INIT_DATA', 'true').lower() == 'true'
        self.current_node_count = 0
        self.logger = SkyLog()
        self.mlp_configs = {}  # layer_idx -> MLP configuration
        
        # Health monitoring
        self.node_health = {}  # node_id -> {'last_seen': timestamp, 'alive': bool}
        self.health_check_interval = 5  # seconds
        self.health_timeout = 10  # seconds before marking node dead
        self.health_thread = None
        self.running = True
        
        # Inference control
        self.inference_active = False
        self.inference_lock = threading.Lock()
        self.inference_cancelled = False
        
        # Configuration control
        self.configuring_nodes = False  # True when distributing weights
        self.rebalance_timer = None  # Timer for delayed rebalancing
        self.rebalance_delay = 3  # Seconds to wait for network to stabilize

    def load_model(self):
        self.logger.info(f"Loading model: {self.modelname}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.modelname)
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            config = AutoConfig.from_pretrained(self.modelname)
            
            if config.is_encoder_decoder:
                self.model = AutoModelForSeq2SeqLM.from_pretrained(self.modelname)
                self.model_type = 'seq2seq'
            elif hasattr(config, 'model_type'):
                if 'gpt' in config.model_type or 'opt' in config.model_type or 'llama' in config.model_type:
                    self.model = AutoModelForCausalLM.from_pretrained(self.modelname)
                    self.model_type = 'causal'
                elif 'bert' in config.model_type or 'roberta' in config.model_type:
                    self.model = AutoModel.from_pretrained(self.modelname)
                    self.model_type = 'encoder'
                else:
                    self.model = AutoModelForCausalLM.from_pretrained(self.modelname)
                    self.model_type = 'causal'
            else:
                self.model = AutoModel.from_pretrained(self.modelname)
                self.model_type = 'encoder'
            
            self.model.eval()
            self.config = config
            self.logger.info(f"✓ Loaded {self.model_type} model: {config.model_type}")
            self.logger.info(f"✓ Layers: {config.num_hidden_layers}, Hidden: {config.hidden_size}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise
    
    def start_health_monitor(self):
        """Start the background health monitoring thread"""
        if self.health_thread is not None:
            return
        
        def health_monitor():
            while self.running:
                try:
                    # Skip health checks during active inference to avoid socket conflicts
                    with self.inference_lock:
                        if self.inference_active:
                            time.sleep(1)
                            continue
                    self.check_all_nodes_health()
                except Exception as e:
                    self.logger.error(f"Health monitor error: {e}")
                time.sleep(self.health_check_interval)
        
        self.health_thread = threading.Thread(target=health_monitor, daemon=True)
        self.health_thread.start()
        self.logger.info("✓ Health monitor started")
    
    def check_all_nodes_health(self):
        """Check health of all connected nodes"""
        # Don't check during inference or configuration
        with self.inference_lock:
            if self.inference_active:
                return
        
        if self.configuring_nodes:
            return
        
        dead_nodes = []
        current_time = time.time()
        
        for node_id in range(len(self.nodes)):
            if not self.ping_node(node_id):
                # Node didn't respond
                if node_id in self.node_health:
                    last_seen = self.node_health[node_id].get('last_seen', 0)
                    if current_time - last_seen > self.health_timeout:
                        dead_nodes.append(node_id)
                        self.node_health[node_id]['alive'] = False
                else:
                    # First time checking this node and it failed
                    self.node_health[node_id] = {'last_seen': 0, 'alive': False}
                    dead_nodes.append(node_id)
            else:
                # Node is alive
                self.node_health[node_id] = {
                    'last_seen': current_time,
                    'alive': True
                }
        
        # Handle dead nodes
        if dead_nodes:
            self.handle_dead_nodes(dead_nodes)
    
    def ping_node(self, node_id):
        """Send a ping to a node and wait for pong"""
        if node_id >= len(self.nodes):
            return False
        
        conn = self.nodes[node_id]
        if conn is None:
            return False
        
        try:
            # Set a short timeout for ping
            conn.settimeout(2.0)
            ping_msg = {'cmd': 'PING', 'timestamp': time.time()}
            self.send_large_data(conn, ping_msg)
            
            response = self.recv_large_data(conn)
            conn.settimeout(None)  # Reset timeout
            
            if response and response.get('cmd') == 'PONG':
                return True
            return False
        except Exception as e:
            try:
                conn.settimeout(None)
            except:
                pass
            return False
    
    def handle_dead_nodes(self, dead_node_ids):
        """Handle dead nodes - cancel inference if active, schedule reinitialize"""
        self.logger.warning(f"Dead nodes detected: {dead_node_ids}")
        
        # Cancel any active inference
        with self.inference_lock:
            if self.inference_active:
                self.logger.warning("Cancelling active inference due to node failure")
                self.inference_cancelled = True
        
        # Remove dead nodes
        for node_id in sorted(dead_node_ids, reverse=True):
            self.deregister_node_by_id(node_id)
        
        # Schedule delayed rebalance to let network stabilize
        if self.rebalance_timer:
            self.rebalance_timer.cancel()
        
        node_count = len(self.nodes)
        self.logger.info(f"Scheduling rebalance in {self.rebalance_delay}s (current nodes: {node_count})")
        
        def delayed_rebalance(target_count):
            current = len(self.nodes)
            if current >= 4:
                self.logger.info(f"Reinitializing cluster with {current} nodes...")
                self.skysplit()
                self.current_node_count = current
            else:
                self.model_ready = False
                self.logger.warning(f"Not enough nodes ({current}/4) - waiting for more")
        
        self.rebalance_timer = threading.Timer(self.rebalance_delay, delayed_rebalance, args=[node_count])
        self.rebalance_timer.daemon = True
        self.rebalance_timer.start()
    
    def deregister_node_by_id(self, node_id):
        """Remove a specific node from the cluster"""
        if node_id >= len(self.nodes):
            return
        
        self.logger.info(f"Deregistering node {node_id}")
        
        # Close connection
        try:
            conn = self.nodes[node_id]
            if conn:
                conn.close()
        except:
            pass
        
        # Remove from nodes list
        self.nodes.pop(node_id)
        
        # Remove from health tracking
        if node_id in self.node_health:
            del self.node_health[node_id]
        
        # Update cluster assignments (will be rebuilt on skysplit)
        self.clusters = {}
        self.current_node_count = len(self.nodes)
        
        self.logger.info(f"Node {node_id} deregistered. Remaining nodes: {len(self.nodes)}")
    
    def send_large_data(self, conn, data):
        try:
            serialized = pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL)
            size = len(serialized)

            if isinstance(data, dict) and data.get('cmd') == 'LOAD_WEIGHTS':
                msg_type = b'W'
                layer_idx = int(data.get('layer_idx', 0))
                header = msg_type + layer_idx.to_bytes(4, 'big') + size.to_bytes(8, 'big')
            else:
                msg_type = b'M'
                header = msg_type + size.to_bytes(8, 'big')

            # Combine into single send to prevent interleaving
            message = header + serialized
            conn.sendall(message)
            return True
        except Exception as e:
            self.logger.error(f"Send failed: {e}")
            return False
    
    def recv_large_data(self, conn):
        """Receive large data - uses blocking mode"""
        try:
            msg_type = conn.recv(1)
            if not msg_type:
                return None

            if msg_type == b'W':
                layer_bytes = b''
                while len(layer_bytes) < 4:
                    chunk = conn.recv(4 - len(layer_bytes))
                    if not chunk:
                        return None
                    layer_bytes += chunk
                # layer_idx = int.from_bytes(layer_bytes, 'big')  # currently unused on server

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
            data = b''
            while len(data) < size:
                chunk = conn.recv(min(4096, size - len(data)))
                if not chunk:
                    return None
                data += chunk
            
            return pickle.loads(data)
        except Exception as e:
            self.logger.error(f"Receive failed: {e}")
            return None
    
    def get_model_layers(self):
        if self.model_type == 'causal':
            if hasattr(self.model, 'transformer'):
                return self.model.transformer.h  # GPT-2
            elif hasattr(self.model, 'model'):
                return self.model.model.layers  # LLaMA
        elif self.model_type == 'seq2seq':
            return self.model.model.encoder.layer
        elif self.model_type == 'encoder':
            return self.model.encoder.layer
        raise ValueError(f"Cannot extract layers from {self.model_type}")
    
    def get_mlp_dimensions(self, layer):
        """Extract MLP dimensions from a transformer layer"""
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                if any(x in name.lower() for x in ['mlp', 'ffn', 'fc1', 'c_fc', 'up_proj']):
                    # Found the expansion layer
                    input_size = module.in_features
                    hidden_size = module.out_features
                    return input_size, hidden_size
        raise ValueError("Could not determine MLP dimensions")
    
    def extract_mlp_weights(self, layer):
        """Extract MLP weights (up_proj, gate_proj, down_proj) from a transformer layer"""
        weights = {}
        
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Linear):
                # Qwen2.5/LLaMA style: up_proj, gate_proj, down_proj
                if 'up_proj' in name:
                    weights['up_proj'] = module.weight.data.clone()
                elif 'gate_proj' in name:
                    weights['gate_proj'] = module.weight.data.clone()
                elif 'down_proj' in name:
                    weights['down_proj'] = module.weight.data.clone()
                # GPT-2 style: c_fc (expansion), c_proj (projection)
                elif 'c_fc' in name:
                    weights['up_proj'] = module.weight.data.clone()
                elif 'c_proj' in name:
                    weights['down_proj'] = module.weight.data.clone()
        
        if 'up_proj' not in weights or 'down_proj' not in weights:
            raise ValueError(f"Could not extract MLP weights from layer")
        
        # For GPT-2, it doesn't have gate_proj, so we'll use up_proj as gate_proj
        if 'gate_proj' not in weights:
            weights['gate_proj'] = weights['up_proj'].clone()
        
        return weights

    def skysplit(self):
        """Configure distributed MLP processing across nodes organized into clusters.
        
        Architecture:
        - Each transformer layer's MLP = 1 Cluster
        - Nodes in the same cluster share the MLP computation
        - Total neurons are split across nodes in the cluster
        
        Note: This only configures nodes (initializes neurons). Weight distribution
        is controlled by AUTO_INIT_DATA env var or manual client trigger.
        """
        # Set configuring flag to prevent health checks during setup
        self.configuring_nodes = True
        self.model_ready = False
        self.nodes_configured = False
        self.weights_distributed = False
        
        try:
            self.logger.info("Configuring SkyNet cluster architecture...")
            
            num_nodes = len(self.nodes)
            if num_nodes == 0:
                self.logger.error("No nodes available")
                return
            
            layers = self.get_model_layers()
            num_layers = len(layers)
            
            # Get MLP dimensions from first layer
            input_size, hidden_size = self.get_mlp_dimensions(layers[0])
            
            self.logger.info(f"Model: {num_layers} layers, MLP: {input_size} -> {hidden_size}")
            self.logger.info(f"Nodes available: {num_nodes}")
            
            # Validate: need at least as many nodes as we can distribute
            # Each node gets at least 1 neuron
            if num_nodes > hidden_size:
                self.logger.warning(f"More nodes ({num_nodes}) than neurons ({hidden_size})")
                self.logger.warning(f"Some nodes will be idle")
                effective_nodes = hidden_size
            else:
                effective_nodes = num_nodes
            
            # Validate matrix math: hidden_size should be distributable
            neurons_per_node = hidden_size // effective_nodes
            remainder = hidden_size % effective_nodes
            
            if neurons_per_node == 0:
                self.logger.error("Not enough neurons to distribute")
                return
            
            self.logger.info(f"Distribution: {neurons_per_node} neurons/node (+{remainder} for some)")
            
            # Store distribution info for later weight distribution
            self._effective_nodes = effective_nodes
            self._neurons_per_node = neurons_per_node
            self._remainder = remainder
            self._hidden_size = hidden_size
            
            # Create cluster assignments
            # All nodes belong to a single cluster (cluster 0) for MLP computation
            # This can be extended to multiple clusters for pipeline parallelism
            self.clusters = {0: []}
            
            # Configure each node
            for node_id in range(effective_nodes):
                conn = self.nodes[node_id]
                
                # Calculate neurons for this node
                node_neurons = neurons_per_node + (1 if node_id < remainder else 0)
                
                # Assign to cluster 0
                self.clusters[0].append((node_id, conn))
                
                # Build layer configuration
                layers_config = {}
                for layer_idx in range(num_layers):
                    layers_config[layer_idx] = {
                        'input_size': input_size,
                        'num_neurons': node_neurons
                    }
                
                config = {
                    'cmd': 'CONFIGURE_NODE',
                    'cluster_id': 0,
                    'num_neurons': node_neurons,
                    'input_size': input_size,
                    'layers': layers_config
                }
                
                self.send_large_data(conn, config)
                self.logger.info(f"  [+] Node {node_id} -> Cluster 0: {node_neurons} neurons")
            
            # Mark idle nodes if any
            for node_id in range(effective_nodes, num_nodes):
                self.logger.info(f"  [-] Node {node_id}: idle (insufficient neurons)")
            
            self.nodes_configured = True
            self.logger.info(f"✓ Cluster configuration complete")
            self.logger.info(f"  Cluster 0: {len(self.clusters[0])} nodes, {hidden_size} total neurons")
            
            # Check if we should auto-distribute weights
            if self.auto_init_data:
                self.logger.info("AUTO_INIT_DATA=true, distributing weights automatically...")
                self.distribute_weights()
            else:
                self.logger.info("AUTO_INIT_DATA=false, waiting for 'python client.py --init-weights' to distribute weights")
                
        except Exception as e:
            self.logger.error(f"Error during cluster configuration: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
        finally:
            # Clear configuring flag
            self.configuring_nodes = False
    
    def distribute_weights(self):
        """Distribute pretrained weights to configured nodes.
        
        Called automatically if AUTO_INIT_DATA=true, or manually via client.py --init-weights
        """
        if not self.nodes_configured:
            self.logger.error("Cannot distribute weights - nodes not configured")
            return False
        
        if self.weights_distributed:
            self.logger.info("Weights already distributed")
            return True
        
        self.configuring_nodes = True
        
        try:
            layers = self.get_model_layers()
            num_layers = len(layers)
            effective_nodes = self._effective_nodes
            neurons_per_node = self._neurons_per_node
            remainder = self._remainder
            
            self.logger.info("Distributing pretrained weights to nodes...")
            
            for layer_idx in range(num_layers):
                layer = layers[layer_idx]
                mlp_weights = self.extract_mlp_weights(layer)
                
                # Slice weights across nodes
                neuron_offset = 0
                for node_id in range(effective_nodes):
                    conn = self.nodes[node_id]
                    node_neurons = neurons_per_node + (1 if node_id < remainder else 0)
                    
                    # Slice the weights for this node's neurons
                    # up_proj and gate_proj: slice output dimension (neurons)
                    # down_proj: slice input dimension (neurons)
                    weight_slice = {
                        'up_proj': mlp_weights['up_proj'][neuron_offset:neuron_offset+node_neurons, :].clone(),
                        'gate_proj': mlp_weights['gate_proj'][neuron_offset:neuron_offset+node_neurons, :].clone(),
                        'down_proj': mlp_weights['down_proj'][:, neuron_offset:neuron_offset+node_neurons].clone()
                    }
                    
                    # Send weights to node
                    weights_msg = {
                        'cmd': 'LOAD_WEIGHTS',
                        'layer_idx': layer_idx,
                        'weights': weight_slice
                    }
                    
                    self.send_large_data(conn, weights_msg)
                    neuron_offset += node_neurons
                
                if (layer_idx + 1) % 5 == 0 or layer_idx == num_layers - 1:
                    self.logger.info(f"  Weights distributed for layers 0-{layer_idx}")
            
            self.weights_distributed = True
            self.model_ready = True
            self.logger.info(f"✓ All pretrained weights distributed")
            return True
            
        except Exception as e:
            self.logger.error(f"Error during weight distribution: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False
        finally:
            self.configuring_nodes = False
    
    def process_layer_with_distributed_mlp(self, layer_idx, hidden_states, attention_mask=None, position_ids=None):
        """Process one transformer layer with distributed MLP"""
        self.logger.info(f"Processing layer {layer_idx}...")
        
        # Notify API server if available
        if hasattr(self, 'api_server') and self.api_server:
            layers = self.get_model_layers()
            self.api_server.update_processing_status(
                active=True, 
                layer=layer_idx, 
                total_layers=len(layers)
            )
        
        # Step 1: Compute attention locally on server
        layers = self.get_model_layers()
        layer = layers[layer_idx]
        
        with torch.no_grad():
            residual = hidden_states
            
            # Pre-attention layer norm
            if hasattr(layer, 'input_layernorm'):
                hidden_states = layer.input_layernorm(hidden_states)
            elif hasattr(layer, 'ln_1'):
                hidden_states = layer.ln_1(hidden_states)
            
            # Compute attention with proper arguments
            if hasattr(layer, 'self_attn'):  # LLaMA/Qwen style
                # Compute position embeddings once per layer
                if hasattr(self.model.model, 'rotary_emb'):
                    # Get rotary embeddings - pass hidden_states and position_ids tensor
                    cos, sin = self.model.model.rotary_emb(hidden_states, position_ids)
                    position_embeddings = (cos, sin)
                else:
                    position_embeddings = None
                
                # Call attention
                attn_output = layer.self_attn(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    position_embeddings=position_embeddings
                )[0]
                    
            elif hasattr(layer, 'attn'):  # GPT-2 style
                attn_output = layer.attn(hidden_states)[0]
            else:
                attn_output = hidden_states
            
            # Add residual connection
            hidden_states = residual + attn_output
            
            # Pre-MLP layer norm
            residual = hidden_states
            if hasattr(layer, 'post_attention_layernorm'):
                mlp_input = layer.post_attention_layernorm(hidden_states)
            elif hasattr(layer, 'ln_2'):
                mlp_input = layer.ln_2(hidden_states)
            else:
                mlp_input = hidden_states
        
        # Step 2: Send to all nodes in cluster 0 for distributed MLP
        cluster_id = 0
        cluster_nodes = self.clusters.get(cluster_id, [])
        self.logger.info(f"  Distributing MLP to Cluster {cluster_id} ({len(cluster_nodes)} nodes)...")
        
        task = {
            'cmd': 'COMPUTE',
            'layer': layer_idx,
            'cluster_id': cluster_id,
            'input': mlp_input.detach()
        }
        
        # Send to all nodes in the cluster
        failed_nodes = []
        for node_id, conn in cluster_nodes:
            if not self.send_large_data(conn, task):
                failed_nodes.append(node_id)
                self.logger.error(f"Failed to send to node {node_id}")
        
        # Handle failed sends
        if failed_nodes:
            self.logger.warning(f"Node failures during send: {failed_nodes}")
            self.handle_dead_nodes(failed_nodes)
            return None  # Signal failure to caller
        
        # Step 3: Collect results from all nodes and aggregate
        mlp_outputs = []
        for node_id, conn in cluster_nodes:
            try:
                conn.settimeout(30.0)  # 30 second timeout for compute
                result = self.recv_large_data(conn)
                conn.settimeout(None)
                
                if result and result.get('output') is not None:
                    mlp_outputs.append(result['output'])
                else:
                    self.logger.error(f"Node {node_id} returned invalid result")
                    failed_nodes.append(node_id)
            except Exception as e:
                self.logger.error(f"Failed to receive from node {node_id}: {e}")
                failed_nodes.append(node_id)
                try:
                    conn.settimeout(None)
                except:
                    pass
        
        # Handle failed receives
        if failed_nodes:
            self.logger.warning(f"Node failures during receive: {failed_nodes}")
            self.handle_dead_nodes(failed_nodes)
            return None  # Signal failure to caller
        
        if len(mlp_outputs) != len(cluster_nodes):
            self.logger.error(f"Missing outputs: got {len(mlp_outputs)}/{len(cluster_nodes)}")
            return None
        
        # Sum all node outputs (each computed a slice of neurons)
        mlp_output = torch.sum(torch.stack(mlp_outputs), dim=0)
        
        # Step 4: Apply residual connection
        with torch.no_grad():
            hidden_states = residual + mlp_output
        
        self.logger.info(f"  ✓ Layer {layer_idx} complete")
        return hidden_states
    
    def forward_with_distributed_mlp(self, input_ids):
        """Full forward pass with layer-by-layer distributed MLP"""
        if not self.model_ready:
            self.logger.error("Model not ready")
            return None
        
        self.logger.info("Starting forward pass...")
        
        with torch.no_grad():
            # Get embeddings locally
            if hasattr(self.model, 'model'):
                hidden_states = self.model.model.embed_tokens(input_ids)
            elif hasattr(self.model, 'transformer'):
                hidden_states = self.model.transformer.wte(input_ids)
                # Add position embeddings for GPT-2
                if hasattr(self.model.transformer, 'wpe'):
                    positions = torch.arange(input_ids.size(1), device=input_ids.device)
                    hidden_states = hidden_states + self.model.transformer.wpe(positions)
            else:
                hidden_states = input_ids
            
            # Create attention mask (causal mask for autoregressive generation)
            batch_size, seq_len = input_ids.shape
            # Don't pass attention_mask - let the model handle causal masking internally
            attention_mask = None
            
            # Generate position IDs
            position_ids = torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
            
            # Process each layer sequentially
            layers = self.get_model_layers()
            for layer_idx in range(len(layers)):
                # Check if inference was cancelled
                if self.inference_cancelled:
                    self.logger.warning("Inference cancelled, aborting forward pass")
                    return None
                
                hidden_states = self.process_layer_with_distributed_mlp(
                    layer_idx, 
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids
                )
                
                # Check for layer processing failure
                if hidden_states is None:
                    self.logger.error(f"Layer {layer_idx} processing failed")
                    return None
            
            # Final layer norm
            if hasattr(self.model, 'model') and hasattr(self.model.model, 'norm'):
                hidden_states = self.model.model.norm(hidden_states)
            elif hasattr(self.model, 'transformer') and hasattr(self.model.transformer, 'ln_f'):
                hidden_states = self.model.transformer.ln_f(hidden_states)
            
            # Get final logits locally
            if hasattr(self.model, 'lm_head'):
                logits = self.model.lm_head(hidden_states)
            else:
                logits = hidden_states
        
        self.logger.info("✓ Forward pass complete")
        return logits

    def register_node(self):
        self.current_node_count += 1
        self.logger.info(f"SkyNode registered. Total nodes: {self.current_node_count}")

    def deregister_node(self):
        if self.current_node_count > 0:
            self.current_node_count -= 1
        self.logger.info(f"SkyNode deregistered. Total nodes: {self.current_node_count}")