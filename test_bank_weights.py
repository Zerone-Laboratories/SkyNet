#!/usr/bin/env python3
"""Test if a single node computes correctly with loaded weights"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

print("Loading Qwen model...")
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B')
layer0 = model.model.layers[0]

# Get the original MLP weights
original_up = layer0.mlp.up_proj.weight.data
original_gate = layer0.mlp.gate_proj.weight.data
original_down = layer0.mlp.down_proj.weight.data

print(f"Original weights shapes:")
print(f"  up_proj: {original_up.shape}")
print(f"  gate_proj: {original_gate.shape}")
print(f"  down_proj: {original_down.shape}")

# Create a test PerceptronBank with first 811 neurons
class PerceptronBank(nn.Module):
    def __init__(self, input_size, num_neurons):
        super().__init__()
        self.up_proj = nn.Linear(input_size, num_neurons, bias=False)
        self.gate_proj = nn.Linear(input_size, num_neurons, bias=False)
        self.down_proj = nn.Linear(num_neurons, input_size, bias=False)
    
    def forward(self, x):
        up = self.up_proj(x)
        gate = self.gate_proj(x)
        hidden = up * F.silu(gate)
        return self.down_proj(hidden)

# Create bank and load weights
bank = PerceptronBank(896, 811)
print(f"\nPerceptronBank created with shapes:")
print(f"  up_proj: {bank.up_proj.weight.shape}")
print(f"  gate_proj: {bank.gate_proj.weight.shape}")
print(f"  down_proj: {bank.down_proj.weight.shape}")

# Load sliced weights
with torch.no_grad():
    bank.up_proj.weight.data.copy_(original_up[0:811, :])
    bank.gate_proj.weight.data.copy_(original_gate[0:811, :])
    bank.down_proj.weight.data.copy_(original_down[:, 0:811])

print(f"\nWeights loaded. Verifying...")
print(f"  up_proj mean: {bank.up_proj.weight.data.abs().mean().item():.4f}")
print(f"  gate_proj mean: {bank.gate_proj.weight.data.abs().mean().item():.4f}")
print(f"  down_proj mean: {bank.down_proj.weight.data.abs().mean().item():.4f}")

# Test with random input
x = torch.randn(1, 5, 896)
print(f"\nTesting with input shape: {x.shape}")

with torch.no_grad():
    # Original MLP (first 811 neurons only)
    original_up_out = F.linear(x, original_up[0:811, :])
    original_gate_out = F.linear(x, original_gate[0:811, :])
    original_hidden = original_up_out * F.silu(original_gate_out)
    # down_proj is (896, 4864), we need [:, 0:811] which is (896, 811)
    # F.linear expects weight of shape (out_features, in_features)
    # So we need (896, 811) which is correct - no transpose needed!
    original_out = F.linear(original_hidden, original_down[:, 0:811])
    
    # PerceptronBank
    bank_out = bank(x)

print(f"\nOriginal output shape: {original_out.shape}")
print(f"Bank output shape: {bank_out.shape}")
print(f"Max difference: {(original_out - bank_out).abs().max().item()}")

if torch.allclose(original_out, bank_out, rtol=1e-5, atol=1e-5):
    print("✓ PerceptronBank matches original computation!")
else:
    print("✗ PerceptronBank DOES NOT match!")
