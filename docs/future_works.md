# Future Work and Known Gaps

This section captures likely criticisms and concrete follow-up work to address them.

## Security

**Concern**: pickle over raw sockets with no authentication or encryption.

**Planned work**:
- Replace pickle with a safer, versioned serialization format.
- Add mutual authentication between server and nodes.
- Add TLS for transport encryption.
- Introduce message integrity checks and replay protection.

## Central Bottleneck

**Concern**: server performs attention and final aggregation, limiting scale.

**Planned work**:
- Add hierarchical or tree-based reductions for MLP outputs.
- Support pipeline parallelism so layers can be staged across clusters.
- Explore attention sharding or multi-server coordination.

## Network Overhead and Latency

**Concern**: every layer broadcasts inputs and gathers outputs.

**Planned work**:
- Compress or quantize activation tensors in transit.
- Batch multiple layers or tokens per round trip where safe.
- Use asynchronous or overlapping compute/communication.

## Fault Tolerance

**Concern**: node failure cancels inference with coarse recovery.

**Planned work**:
- Retry or re-route computations to healthy nodes.
- Partial aggregation when a minority of nodes fail.
- Add checkpointing for token-level progress.

## Scheduling and Topology

**Concern**: single cluster with no topology-aware scheduling.

**Planned work**:
- Support multiple clusters with explicit layer or shard assignments.
- Add topology-aware placement to reduce cross-network hops.
- Integrate a scheduler to balance load based on node capacity.

## Production Readiness

**Concern**: limited metrics, tracing, and error handling.

**Planned work**:
- Structured logging with log levels and correlation IDs.
- Metrics and tracing for latency, throughput, and node health.
- Robust error taxonomy and backoff strategies.

## Model and Licensing

**Concern**: redistribution and usage constraints on model weights.

**Planned work**:
- Document model license and usage terms explicitly.
- Provide a mechanism for users to bring their own model.
- Add checks to prevent accidental redistribution of restricted weights.