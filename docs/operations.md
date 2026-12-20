# Operations and Deployment

This section covers how to run the system using the provided scripts.

## Requirements

Install dependencies from [requirements.txt](../requirements.txt).

Key dependencies:
- PyTorch
- Transformers
- Flask and Flask-CORS (web API)
- Requests (API client)
- Python 3.10+

## Environment Variables

- `AUTO_INIT_DATA` (default: `true`)
  - If `true`, weights are distributed automatically after node configuration.
  - If `false`, call `python client.py --init-weights` to distribute weights.

## Start the Server

The server loads the model, starts the API thread, and listens for node connections.

```
python server.py
```

Ports:
- Inference server default: 3001
- Web API default: 5000

## Start Nodes

Start nodes in separate processes. Each node will register and then wait for tasks.

```
python skynode.py 0
python skynode.py 1
python skynode.py 2
python skynode.py 3
```

A minimum of 4 nodes is required for automatic configuration in the current server logic.

## Distribute Weights (Manual)

If `AUTO_INIT_DATA=false`:

```
python client.py --init-weights
```

## Run Inference

```
python client.py "Hello world" --max-tokens 10
```

## Scaling Nodes

- Adding or removing nodes triggers a delayed rebalance.
- Rebalance reconfigures neuron assignments and redistributes weights.
- Health monitoring will deregister unresponsive nodes and schedule rebalancing.

## Production Considerations

- The current implementation uses Python pickle and raw sockets. This is suitable for development and experimentation but not hardened for untrusted environments.
- For production, consider authentication, encryption, and robust serialization.
