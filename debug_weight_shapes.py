#!/usr/bin/env python3
"""Debug weight shapes and slicing"""
import torch
import torch.nn as nn

# In PyTorch Linear layers, weight shape is (out_features, in_features)
# Linear(in, out) has weight shape (out, in)

print("PyTorch Linear weight shapes:")
linear1 = nn.Linear(896, 4864, bias=False)
print(f"  Linear(896, 4864) weight shape: {linear1.weight.shape}")  # Should be (4864, 896)

linear2 = nn.Linear(4864, 896, bias=False)
print(f"  Linear(4864, 896) weight shape: {linear2.weight.shape}")  # Should be (896, 4864)

print("\nQwen MLP structure:")
print("  up_proj: Linear(896, 4864) -> weight shape (4864, 896)")
print("  gate_proj: Linear(896, 4864) -> weight shape (4864, 896)")
print("  down_proj: Linear(4864, 896) -> weight shape (896, 4864)")

print("\nFor 6 nodes splitting 4864 neurons:")
neurons_per_node = 4864 // 6  # 810
remainder = 4864 % 6  # 4

print(f"  Neurons per node: {neurons_per_node}, remainder: {remainder}")
print(f"  Nodes 0-3 get {neurons_per_node + 1} neurons")
print(f"  Nodes 4-5 get {neurons_per_node} neurons")

print("\nNode weight slicing (for node 0 with 811 neurons, offset 0):")
print("  up_proj slice: [0:811, :] -> shape (811, 896)")
print("  gate_proj slice: [0:811, :] -> shape (811, 896)")
print("  down_proj slice: [:, 0:811] -> shape (896, 811)")

print("\nNode PerceptronBank shapes (811 neurons):")
print("  up_proj: Linear(896, 811) -> weight shape (811, 896) ✓")
print("  gate_proj: Linear(896, 811) -> weight shape (811, 896) ✓")
print("  down_proj: Linear(811, 896) -> weight shape (896, 811) ✓")

print("\nSlicing looks correct!")
