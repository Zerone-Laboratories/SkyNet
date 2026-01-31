import torch
from transformers import AutoModelForCausalLM
import networkx as nx
import matplotlib.pyplot as plt

def visualize_smollm_mlp():
    # 1. Load the specific model to get exact dimensions
    model_id = "HuggingFaceTB/SmolLM2-135M-Instruct"
    print(f"Loading config from {model_id}...")
    model = AutoModelForCausalLM.from_pretrained(model_id)
    
    # Extract the MLP block from the first layer
    mlp = model.model.layers[0].mlp
    
    # Get dimensions dynamically
    hidden_size = mlp.gate_proj.in_features
    intermediate_size = mlp.gate_proj.out_features
    
    print(f"Detected Dimensions - Hidden: {hidden_size}, Intermediate: {intermediate_size}")

    # 2. Initialize Directed Graph
    G = nx.DiGraph()

    # 3. Define Nodes with specific labels matching the SwiGLU pattern
    nodes = {
        "Input": f"Input\n(1x{hidden_size})",
        "RMS": "RMSNorm",
        "Gate": f"Gate_Proj\n(Linear {hidden_size}→{intermediate_size})",
        "Up": f"Up_Proj\n(Linear {hidden_size}→{intermediate_size})",
        "SiLU": "Activation\n(SiLU)",
        "Mult": "Element-wise\nMultiply",
        "Down": f"Down_Proj\n(Linear {intermediate_size}→{hidden_size})",
        "Output": f"Output\n(1x{hidden_size})"
    }

    # Add nodes to graph
    for key, label in nodes.items():
        G.add_node(key, label=label)

    # 4. Define Edges (The Flow)
    edges = [
        ("Input", "RMS"),
        ("RMS", "Gate"),
        ("RMS", "Up"),
        ("Gate", "SiLU"),
        ("SiLU", "Mult"),
        ("Up", "Mult"),
        ("Mult", "Down"),
        ("Down", "Output")
    ]
    G.add_edges_from(edges)

    # 5. Define Positions (Layout) for a clean flowchart look
    # (x, y) coordinates
    pos = {
        "Input":  (0, 8),
        "RMS":    (0, 7),
        "Gate":   (-2, 5), # Left branch
        "Up":     (2, 5),  # Right branch
        "SiLU":   (-2, 3), 
        "Mult":   (0, 1.5), # Merge point
        "Down":   (0, 0),
        "Output": (0, -1.5)
    }

    # 6. Draw the Graph
    plt.figure(figsize=(10, 12))
    
    # Draw Nodes
    nx.draw_networkx_nodes(G, pos, node_size=6000, node_color='lightblue', edgecolors='black')
    
    # Draw Edges
    nx.draw_networkx_edges(G, pos, arrowstyle='->', arrowsize=20, edge_color='gray', width=2)
    
    # Draw Labels
    labels = nx.get_node_attributes(G, 'label')
    nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight="bold")

    plt.title(f"MLP Block Structure: {model_id}\n(SwiGLU Architecture)", fontsize=14)
    plt.axis('off')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # visualize_smollm_mlp()

    ## Heatmap
    import matplotlib.pyplot as plt
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
    mlp = model.model.layers[0].mlp

    # Plotting the three internal matrices of the MLP
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Gate Projection
    axes[0].imshow(mlp.gate_proj.weight.detach().numpy(), aspect='auto', cmap='viridis')
    axes[0].set_title(f"Gate Proj\n{mlp.gate_proj.weight.shape}")

    # Up Projection
    axes[1].imshow(mlp.up_proj.weight.detach().numpy(), aspect='auto', cmap='magma')
    axes[1].set_title(f"Up Proj\n{mlp.up_proj.weight.shape}")

    # Down Projection
    axes[2].imshow(mlp.down_proj.weight.detach().numpy(), aspect='auto', cmap='plasma')
    axes[2].set_title(f"Down Proj\n{mlp.down_proj.weight.shape}")

    plt.suptitle("Neuron Weights Visualization (Layer 0 MLP)", fontsize=16)
    plt.tight_layout()
    plt.show()