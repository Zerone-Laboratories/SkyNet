#!/usr/bin/env python3
"""Compare distributed forward pass vs original model"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Test with the original model
print("Loading original model...")
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B')
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
model.eval()

text = "My name is "
print(f"\nInput text: '{text}'")

inputs = tokenizer(text, return_tensors="pt")
input_ids = inputs.input_ids
print(f"Input IDs: {input_ids}")
print(f"Tokens: {[tokenizer.decode([t]) for t in input_ids[0]]}")

# Forward pass with original model
with torch.no_grad():
    outputs = model(input_ids)
    logits = outputs.logits
    
    print(f"\nLogits shape: {logits.shape}")
    print(f"Last position logits: {logits[:, -1, :].shape}")
    
    # Get top 10 tokens
    last_logits = logits[:, -1, :]
    top_values, top_indices = torch.topk(last_logits, 10)
    
    print(f"\nTop 10 predicted tokens:")
    for i, (val, idx) in enumerate(zip(top_values[0], top_indices[0])):
        token = tokenizer.decode([idx.item()])
        print(f"  {i+1}. Token {idx.item():5d} ('{token}'): logit = {val.item():.4f}")
    
    # Argmax
    next_token = last_logits.argmax(dim=-1)
    print(f"\nArgmax token: {next_token.item()} = '{tokenizer.decode([next_token.item()])}'")
    
    # Generate full sequence with one more token
    new_input_ids = torch.cat([input_ids, next_token.unsqueeze(1)], dim=-1)
    print(f"\nNew sequence: '{tokenizer.decode(new_input_ids[0], skip_special_tokens=True)}'")
