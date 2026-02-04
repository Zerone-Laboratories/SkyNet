# Network Protocols

SkyNet uses plain TCP sockets with a size-prefixed binary message format for structured payloads.

## Size-Prefixed Messages

All structured messages are serialized with `pickle` and sent as:

- 8-byte big-endian length prefix
- payload bytes

Both server and nodes implement `send_large_data` and `recv_large_data` for this format.

## Server Control Messages (Plain Text)

The server receives these plain-text commands on new connections:

- `REGISTER_NODE` (from `skynode.py`)
- `INIT_WEIGHTS` (from `client.py`)
- `INFERENCE:max_tokens:text` (from `client.py`)

## Node Control Commands (Pickle)

These commands are sent from server to node as structured payloads:

### CONFIGURE_NODE

```json
{
  "cmd": "CONFIGURE_NODE",
  "cluster_id": 0,
  "num_neurons": 811,
  "input_size": 896,
  "layers": {
    "0": {"input_size": 896, "num_neurons": 811},
    "1": {"input_size": 896, "num_neurons": 811}
  }
}
```

### LOAD_WEIGHTS

```json
{
  "cmd": "LOAD_WEIGHTS",
  "layer_idx": 0,
  "weights": {
    "up_proj": "Tensor [m_i, d]",
    "gate_proj": "Tensor [m_i, d]",
    "down_proj": "Tensor [d, m_i]"
  }
}
```

### COMPUTE

```json
{
  "cmd": "COMPUTE",
  "layer": 0,
  "cluster_id": 0,
  "input": "Tensor [B, T, d]"
}
```

### PING/PONG

```json
{"cmd": "PING", "timestamp": 123456.78}
```

Node replies:

```json
{"cmd": "PONG", "node_id": 0, "timestamp": 123456.78}
```

## Inference Response

When an inference request completes, the server sends a size-prefixed pickle payload:

```json
{
  "input": "text prompt",
  "generated": "generated text",
  "error": null
}
```

If inference fails, the server may return a plain text error (`ERROR:...`) or a structured payload with `error`.
