# Web API

SkyNet includes a Flask-based API for monitoring cluster status, nodes, and performance. The API runs alongside the server.

## Startup

The API server is started by [server.py](../server.py) through `SkyServer.start_api_server()`.

Default API host and port:
- Host: 0.0.0.0
- Port: 5000

## Endpoints

- `GET /api/status`
  - Cluster status, model readiness, and processing info

- `GET /api/health`
  - Health check

- `GET /api/nodes`
  - All nodes and their assignments

- `GET /api/node/<id>`
  - Detailed information for a specific node

- `GET /api/clusters`
  - Cluster configuration and statistics

- `GET /api/model`
  - Model metadata and sizes

- `GET /api/performance`
  - Utilization and requests processed

## Client

The CLI client is in [api_client.py](../api_client.py).

Example usage:

```
python api_client.py status
python api_client.py nodes
python api_client.py performance
python api_client.py monitor
```

## Data Sources

The API reads live state directly from the `SkyNet` instance:

- `skynet.nodes` for connectivity
- `skynet.clusters` for assignments
- `skynet.model` and `skynet.config` for model metadata
- `processing_status` updated during inference

## Notes

- The API is intended for monitoring and control in trusted environments.
- CORS is enabled by default.
