# Architecture

SkyNet is a distributed inference framework that performs transformer attention on the server and distributes the MLP (feed-forward) computation across multiple nodes. The design is a form of tensor parallelism applied to MLP neurons.

## High-Level Flow

1. Server loads a transformer model and tokenizer.
2. Nodes connect and register with the server.
3. Server computes MLP dimensions and splits neuron ranges across nodes.
4. Server configures each node with per-layer MLP shapes.
5. Server distributes pretrained MLP weights to each node.
6. For each transformer layer:
   - Server computes attention locally.
   - Server broadcasts MLP input to all nodes.
   - Each node computes its partial MLP output.
   - Server aggregates partial outputs and applies the residual.
7. Server computes final logits and generates tokens.

## Key Design Choices

- **Tensor parallelism on MLP only**: Each node holds a slice of MLP neurons for all layers. Attention and embedding layers remain centralized.
- **Single cluster**: Current implementation uses one cluster (cluster 0) containing all active nodes. This can be extended to multiple clusters.
- **Size-prefixed message protocol**: All complex messages are pickle-serialized with an 8-byte big-endian size prefix to avoid interleaving.

## Node Lifecycle

- Register node: the node connects and sends `REGISTER_NODE`.
- Configure node: server sends `CONFIGURE_NODE` with per-layer neuron count.
- Load weights: server sends `LOAD_WEIGHTS` with sliced MLP matrices.
- Compute: server sends `COMPUTE` tasks during inference.
- Health: server periodically sends `PING` and expects `PONG`.

## Rebalancing and Health

- Health monitoring runs in a background thread and is paused during inference or weight distribution.
- Nodes that fail to respond are deregistered and removed from the cluster.
- A delayed rebalance is scheduled to avoid reacting to transient network changes.
- Minimum node count is 4 for the current configuration.

## Model Support

The server detects model type and layer layout via the Transformers configuration:

- Causal: `AutoModelForCausalLM` (GPT, LLaMA/Qwen style)
- Encoder-decoder: `AutoModelForSeq2SeqLM`
- Encoder-only: `AutoModel`

Layer extraction is model-type specific and uses the appropriate container (for example, `model.model.layers` or `model.transformer.h`).
