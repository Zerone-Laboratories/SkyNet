#!/usr/bin/env python3
"""Test if distributed weights produce same output as original model"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import socket
import pickle

# Load the original model
print("Loading Qwen model...")
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B')
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
model.eval()

# Test input
text = "Hello "
inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs.input_ids

print(f"\nInput: {text}")
print(f"Input IDs: {input_ids}")

# Get one token from original model
with torch.no_grad():
    outputs = model(input_ids)
    logits = outputs.logits
    next_token = logits[:, -1, :].argmax(dim=-1)
    print(f"Original model next token: {next_token.item()} = '{tokenizer.decode([next_token.item()])}'")

# Get one token from distributed system
print("\nTesting distributed system...")
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.connect(('localhost', 6000))
sock.send(f"INFERENCE:1:{text}".encode())

# Receive response
size_bytes = sock.recv(8)
size = int.from_bytes(size_bytes, 'big')
data = b''
while len(data) < size:
    chunk = sock.recv(min(4096, size - len(data)))
    if not chunk:
        break
    data += chunk

sock.close()
result = pickle.loads(data)
print(f"Distributed system output: {result['generated']}")

# Extract just the new token
distributed_output = result['generated'].replace(text, '')
print(f"New token: '{distributed_output}'")
