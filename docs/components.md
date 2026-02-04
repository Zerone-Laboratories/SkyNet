# System Components

This section maps the main files and their responsibilities.

## Core Runtime

- [core/skycore.py](../core/skycore.py)
  - `SkyNet` core class
  - Model loading and type detection
  - Cluster configuration (`skysplit`)
  - Weight distribution (`distribute_weights`)
  - Distributed forward pass and inference
  - Health monitoring and rebalancing

- [server.py](../server.py)
  - `SkyServer` extends `SkyNet`
  - Socket server that accepts node registration and inference requests
  - Starts the web API and health monitor

- [skynode.py](../skynode.py)
  - `SkyNode` worker process
  - Holds per-layer `PerceptronBank`
  - Executes distributed MLP computation
  - Handles weight loading and health pings

- [client.py](../client.py)
  - Inference client
  - Triggers weight distribution
  - Sends inference requests and receives generated text

- [core/logger.py](../core/logger.py)
  - Basic file logger used throughout the server

## Web API and Monitoring

- [api_server.py](../api_server.py)
  - Flask API for system status, nodes, clusters, model info, performance
  - Runs in a separate thread alongside the server

- [api_client.py](../api_client.py)
  - Command-line client for API endpoints
  - Monitoring, node status, and performance metrics

## Utilities and Debugging

- [debug_weight_shapes.py](../debug_weight_shapes.py)
  - Prints weight shape expectations and slicing rules

- [test_mlp_math.py](../test_mlp_math.py)
  - Validates distributed MLP equals original MLP for a split

- [test_layer0_mlp.py](../test_layer0_mlp.py)
  - Compares MLP output for layer 0 using actual model weights

- [test_forward_pass.py](../test_forward_pass.py)
  - Inspects logits from the original model

- [test_weights.py](../test_weights.py)
  - Compares distributed inference with original model for one token

- [test_bank_weights.py](../test_bank_weights.py)
  - Verifies `PerceptronBank` output equals original slice

- [visualization.py](../visualization.py)
  - Visualizes MLP structure for a separate model

## Experimental and Prototype Code

- [core/prototyping](../core/prototyping)
  - Earlier experiments with BERT/GPT-2 splitting, swarm simulation, and worker orchestration
  - Not used by the main runtime
