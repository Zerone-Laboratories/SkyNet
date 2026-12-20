# Math and Parallelism

SkyNet distributes the MLP portion of each transformer layer by splitting the intermediate neuron dimension across nodes. This is a form of tensor parallelism.

## MLP Structure

For models following a SwiGLU-style MLP (Qwen/LLaMA), the MLP is:

$$
\mathrm{MLP}(x) = W_{\text{down}} \big( W_{\text{up}} x \odot \mathrm{SiLU}(W_{\text{gate}} x) \big)
$$

Where:
- $x \in \mathbb{R}^{d}$ is the layer input
- $W_{\text{up}} \in \mathbb{R}^{m \times d}$
- $W_{\text{gate}} \in \mathbb{R}^{m \times d}$
- $W_{\text{down}} \in \mathbb{R}^{d \times m}$
- $m$ is the intermediate size (number of MLP neurons)

## Neuron Partitioning

Split $m$ neurons across $N$ nodes. For node $i$, let its neuron slice be $m_i$ and the corresponding row slice of $W_{\text{up}}$ and $W_{\text{gate}}$ and column slice of $W_{\text{down}}$.

Define:

- $W_{\text{up}}^{(i)} \in \mathbb{R}^{m_i \times d}$
- $W_{\text{gate}}^{(i)} \in \mathbb{R}^{m_i \times d}$
- $W_{\text{down}}^{(i)} \in \mathbb{R}^{d \times m_i}$

Each node computes:

$$
\mathrm{MLP}^{(i)}(x) = W_{\text{down}}^{(i)} \big( W_{\text{up}}^{(i)} x \odot \mathrm{SiLU}(W_{\text{gate}}^{(i)} x) \big)
$$

The server aggregates:

$$
\mathrm{MLP}(x) = \sum_{i=1}^{N} \mathrm{MLP}^{(i)}(x)
$$

This is valid because $W_{\text{down}}$ is a linear map over the concatenated intermediate vector, and the intermediate vector is partitioned along the neuron dimension.

## Weight Slicing Alignment

PyTorch `Linear(in, out)` uses a weight matrix of shape $(out, in)$. The correct slices are:

- $W_{\text{up}}$: slice rows by neuron range
- $W_{\text{gate}}$: slice rows by neuron range
- $W_{\text{down}}$: slice columns by neuron range

In code:

- `up_proj[neuron_offset:neuron_offset+node_neurons, :]`
- `gate_proj[neuron_offset:neuron_offset+node_neurons, :]`
- `down_proj[:, neuron_offset:neuron_offset+node_neurons]`

## Complexity and Communication

Each node receives the full $x$ tensor and returns a partial output of the same shape as $x$. The server performs a sum reduction across nodes.

Network cost per layer:

- Input broadcast: $B \cdot T \cdot d$ floats to each node
- Output gather: $B \cdot T \cdot d$ floats from each node

Where $B$ is batch size and $T$ is sequence length.

## Model-Specific Notes

- Qwen2.5-0.5B uses $d = 896$ and $m = 4864$.
- For $N$ nodes, each node has approximately $\lfloor m / N \rfloor$ neurons with remainder distributed to the first nodes.

## Verification Tests

The repository contains tests demonstrating that the distributed MLP output matches the original MLP output when weights are sliced correctly.
