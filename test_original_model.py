#!/usr/bin/env python3
"""Test the original model directly to see if it works"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("Loading Qwen2.5-0.5B...")
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B')
tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
model.eval()

# Test same inputs
test_cases = [
    "Hello ",
    "Hello world",
    "My name is "
]

for text in test_cases:
    print(f"\nInput: '{text}'")
    inputs = tokenizer(text, return_tensors="pt")
    
    with torch.no_grad():
        # Generate 1 token
        outputs = model.generate(
            inputs.input_ids,
            max_new_tokens=2,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"Generated: '{generated}'")
    
    # Also show token IDs
    print(f"Token IDs: {outputs[0].tolist()}")
