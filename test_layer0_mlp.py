#!/usr/bin/env python3
"""Compare first layer outputs: original vs what distributed should produce"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch.nn.functional as F

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B')
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
model.eval()

text = "My name is "
inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs.input_ids

print(f"Input: '{text}'")
print(f"Token IDs: {input_ids}")

with torch.no_grad():
    # Get embeddings
    hidden_states = model.model.embed_tokens(input_ids)
    print(f"\nEmbedding output shape: {hidden_states.shape}")
    print(f"Embedding mean: {hidden_states.mean().item():.6f}, std: {hidden_states.std().item():.6f}")
    
    # Process layer 0
    layer0 = model.model.layers[0]
    
    # Attention + residual
    residual = hidden_states
    hidden_states_norm = layer0.input_layernorm(hidden_states)
    
    attn_output = layer0.self_attn(
        hidden_states_norm,
        attention_mask=None,
        position_ids=None
    )[0]
    
    hidden_states = residual + attn_output
    print(f"\nAfter attention (layer 0):")
    print(f"  Shape: {hidden_states.shape}")
    print(f"  Mean: {hidden_states.mean().item():.6f}, std: {hidden_states.std().item():.6f}")
    
    # MLP prep
    residual = hidden_states
    mlp_input = layer0.post_attention_layernorm(hidden_states)
    print(f"\nMLP input (after post_attn norm):")
    print(f"  Shape: {mlp_input.shape}")
    print(f"  Mean: {mlp_input.mean().item():.6f}, std: {mlp_input.std().item():.6f}")
    
    # Original MLP
    mlp_output_original = layer0.mlp(mlp_input)
    print(f"\nOriginal MLP output:")
    print(f"  Shape: {mlp_output_original.shape}")
    print(f"  Mean: {mlp_output_original.mean().item():.6f}, std: {mlp_output_original.std().item():.6f}")
    
    # Simulate distributed MLP (2 nodes for testing)
    up_proj = layer0.mlp.up_proj.weight.data
    gate_proj = layer0.mlp.gate_proj.weight.data
    down_proj = layer0.mlp.down_proj.weight.data
    
    # Split at 2432 (half of 4864)
    split = 2432
    
    # Node 1: neurons 0-2432
    up1 = F.linear(mlp_input, up_proj[0:split, :])
    gate1 = F.linear(mlp_input, gate_proj[0:split, :])
    hidden1 = up1 * F.silu(gate1)
    out1 = F.linear(hidden1, down_proj[:, 0:split])
    
    # Node 2: neurons 2432-4864
    up2 = F.linear(mlp_input, up_proj[split:, :])
    gate2 = F.linear(mlp_input, gate_proj[split:, :])
    hidden2 = up2 * F.silu(gate2)
    out2 = F.linear(hidden2, down_proj[:, split:])
    
    # Aggregate
    mlp_output_distributed = out1 + out2
    
    print(f"\nDistributed MLP output:")
    print(f"  Shape: {mlp_output_distributed.shape}")
    print(f"  Mean: {mlp_output_distributed.mean().item():.6f}, std: {mlp_output_distributed.std().item():.6f}")
    
    print(f"\nDifference (original - distributed):")
    diff = (mlp_output_original - mlp_output_distributed).abs()
    print(f"  Max: {diff.max().item():.6e}")
    print(f"  Mean: {diff.mean().item():.6e}")
    
    if torch.allclose(mlp_output_original, mlp_output_distributed, rtol=1e-5, atol=1e-5):
        print("  ✓ MLP outputs match!")
    else:
        print("  ✗ MLP outputs DO NOT match!")
