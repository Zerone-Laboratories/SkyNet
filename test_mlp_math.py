#!/usr/bin/env python3
"""Test if distributed MLP produces same output as original"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# Simulate original MLP
class OriginalMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(896, 4864, bias=False)
        self.gate_proj = nn.Linear(896, 4864, bias=False)
        self.down_proj = nn.Linear(4864, 896, bias=False)
    
    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

# Simulate distributed MLP (2 nodes for simplicity)
class DistributedMLP(nn.Module):
    def __init__(self, original_mlp):
        super().__init__()
        # Split into 2 nodes
        split = 4864 // 2
        
        # Node 1: neurons 0-2432
        self.up1 = nn.Linear(896, split, bias=False)
        self.gate1 = nn.Linear(896, split, bias=False)
        self.down1 = nn.Linear(split, 896, bias=False)
        
        # Node 2: neurons 2432-4864
        self.up2 = nn.Linear(896, split, bias=False)
        self.gate2 = nn.Linear(896, split, bias=False)
        self.down2 = nn.Linear(split, 896, bias=False)
        
        # Copy weights from original
        with torch.no_grad():
            self.up1.weight.data = original_mlp.up_proj.weight.data[0:split, :].clone()
            self.gate1.weight.data = original_mlp.gate_proj.weight.data[0:split, :].clone()
            self.down1.weight.data = original_mlp.down_proj.weight.data[:, 0:split].clone()
            
            self.up2.weight.data = original_mlp.up_proj.weight.data[split:, :].clone()
            self.gate2.weight.data = original_mlp.gate_proj.weight.data[split:, :].clone()
            self.down2.weight.data = original_mlp.down_proj.weight.data[:, split:].clone()
    
    def forward(self, x):
        # Node 1
        out1 = self.down1(F.silu(self.gate1(x)) * self.up1(x))
        # Node 2
        out2 = self.down2(F.silu(self.gate2(x)) * self.up2(x))
        # Aggregate
        return out1 + out2

# Test
print("Creating MLPs...")
original = OriginalMLP()
distributed = DistributedMLP(original)

print("Testing with random input...")
x = torch.randn(1, 10, 896)  # (batch, seq, hidden)

with torch.no_grad():
    out_original = original(x)
    out_distributed = distributed(x)

print(f"Original output shape: {out_original.shape}")
print(f"Distributed output shape: {out_distributed.shape}")
print(f"Max difference: {(out_original - out_distributed).abs().max().item()}")
print(f"Mean difference: {(out_original - out_distributed).abs().mean().item()}")

if torch.allclose(out_original, out_distributed, rtol=1e-5, atol=1e-5):
    print("✓ Outputs match!")
else:
    print("✗ Outputs DO NOT match!")
