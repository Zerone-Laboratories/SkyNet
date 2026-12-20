# Testing and Debugging

This project includes scripts that validate the distributed MLP math and weight slicing.

## Core Math Validation

- [test_mlp_math.py](../test_mlp_math.py)
  - Verifies that splitting neurons across nodes and summing results matches the original MLP output.

- [test_layer0_mlp.py](../test_layer0_mlp.py)
  - Compares layer-0 MLP output with a two-way split using real model weights.

## Weight Slicing and Shapes

- [debug_weight_shapes.py](../debug_weight_shapes.py)
  - Prints expected tensor shapes and slice rules for up, gate, and down projections.

- [test_bank_weights.py](../test_bank_weights.py)
  - Ensures `PerceptronBank` computation matches the original MLP slice.

## End-to-End Checks

- [test_forward_pass.py](../test_forward_pass.py)
  - Inspects logits from the original model to validate token generation expectations.

- [test_weights.py](../test_weights.py)
  - Compares a one-token output from the distributed system to the original model.

## Logs

The server and nodes use [core/logger.py](../core/logger.py) to append logs to `skylog.txt`.
