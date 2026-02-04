# Prototyping Artifacts

The `core/prototyping` folder contains experimental code and earlier explorations that are not part of the current SkyNet runtime.

## Contents

- [core/prototyping/splitting.py](../core/prototyping/splitting.py)
  - Demonstrates tensor-parallel splitting of a BERT query matrix into shards.

- [core/prototyping/swarm.py](../core/prototyping/swarm.py)
  - Simulates a single shard worker performing partial inference.

- [core/prototyping/master_inference.py](../core/prototyping/master_inference.py)
  - End-to-end simulation of distributing a BERT query layer across multiple workers.

- [core/prototyping/server.py](../core/prototyping/server.py)
  - Experimental GPT-2 pipeline + tensor parallel server.

- [core/prototyping/spawn_nodes.sh](../core/prototyping/spawn_nodes.sh)
- [core/prototyping/spawn_workers.sh](../core/prototyping/spawn_workers.sh)
  - Helper scripts for spawning large numbers of nodes for stress tests.

## Relationship to Main System

These scripts explore concepts that informed the current design, but they do not integrate with the `SkyNet` runtime in [core/skycore.py](../core/skycore.py).
