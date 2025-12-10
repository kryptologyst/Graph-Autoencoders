"""Streamlit demo for Graph Autoencoder link prediction."""

import streamlit as st
import torch
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import networkx as nx
from pyvis.network import Network

from src.graph_autoencoders.data.loader import load_cora_dataset, generate_synthetic_graph, to_networkx_graph
from src.graph_autoencoders.models.gae import create_gae_model, create_vgae_model
from src.graph_autoencoders.train.trainer import Trainer
from src.graph_autoencoders.eval.metrics import evaluate_model
from src.graph_autoencoders.utils.device import set_seed, get_device


@st.cache_data
def load_data_and_model(dataset_name: str, encoder_type: str):
    """Load data and trained model."""
    set_seed(42)
    device = get_device()
    
    # Load data
    if dataset_name == "Cora":
        data, _ = load_cora_dataset()
    else:
        data = generate_synthetic_graph()
    
    # Create and train model
    if encoder_type == "VGAE":
        model = create_vgae_model(
            in_channels=data.num_node_features,
            hidden_channels=64,
            out_channels=32,
            dropout=0.0,
        )
    else:
        model = create_gae_model(
            encoder_type=encoder_type.lower(),
            in_channels=data.num_node_features,
            hidden_channels=64,
            out_channels=32,
            num_layers=2,
            dropout=0.0,
        )
    
    # Train model
    trainer = Trainer(model=model, device=device, lr=0.01)
    trainer.train(data=data, epochs=50, eval_freq=10, verbose=False)
    
    return data, model, device


def visualize_graph(data, max_nodes=100):
    """Create interactive graph visualization."""
    # Convert to NetworkX
    G = to_networkx_graph(data, max_nodes=max_nodes)
    
    # Create PyVis network
    net = Network(height="400px", width="100%", bgcolor="#222222", font_color="white")
    
    # Add nodes
    for node in G.nodes():
        net.add_node(node, label=str(node))
    
    # Add edges
    for edge in G.edges():
        net.add_edge(edge[0], edge[1])
    
    # Generate HTML
    net.save_graph("temp_graph.html")
    
    # Read and return HTML
    with open("temp_graph.html", "r") as f:
        html_content = f.read()
    
    return html_content


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Graph Autoencoder Demo",
        page_icon="🔗",
        layout="wide"
    )
    
    st.title("🔗 Graph Autoencoder Link Prediction Demo")
    st.markdown("Explore graph autoencoders for unsupervised link prediction and node embedding.")
    
    # Sidebar controls
    st.sidebar.header("Configuration")
    
    dataset_name = st.sidebar.selectbox(
        "Dataset",
        ["Cora", "Synthetic"],
        help="Choose the dataset to work with"
    )
    
    encoder_type = st.sidebar.selectbox(
        "Encoder Type",
        ["GCN", "GAT", "GraphSAGE", "VGAE"],
        help="Choose the encoder architecture"
    )
    
    # Load data and model
    with st.spinner("Loading data and training model..."):
        data, model, device = load_data_and_model(dataset_name, encoder_type)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("Graph Visualization")
        
        # Show graph statistics
        st.subheader("Graph Statistics")
        stats = {
            "Nodes": data.num_nodes,
            "Edges": data.edge_index.size(1),
            "Features": data.num_node_features,
            "Classes": data.num_classes if hasattr(data, "num_classes") else "N/A",
        }
        
        for key, value in stats.items():
            st.metric(key, value)
        
        # Interactive graph
        st.subheader("Graph Structure")
        graph_html = visualize_graph(data, max_nodes=200)
        st.components.v1.html(graph_html, height=400)
    
    with col2:
        st.header("Model Performance")
        
        # Evaluate model
        metrics = evaluate_model(model, data, device)
        
        # Display metrics
        col2_1, col2_2 = st.columns(2)
        
        with col2_1:
            st.metric("AUC", f"{metrics['auc']:.4f}")
            st.metric("AP", f"{metrics['ap']:.4f}")
        
        with col2_2:
            st.metric("Parameters", f"{metrics['num_parameters']:,}")
            if "kl_loss" in metrics:
                st.metric("KL Loss", f"{metrics['kl_loss']:.4f}")
        
        # Embedding visualization
        st.subheader("Node Embeddings")
        
        with torch.no_grad():
            x = data.x.to(device)
            train_edge_index = data.train_pos_edge_index.to(device)
            embeddings = model.encode(x, train_edge_index)
            
            # Reduce to 2D for visualization
            from sklearn.manifold import TSNE
            embeddings_2d = TSNE(n_components=2, random_state=42).fit_transform(
                embeddings.cpu().numpy()
            )
            
            # Create scatter plot
            fig = go.Figure()
            
            if hasattr(data, "y") and data.y is not None:
                # Color by class
                colors = data.y.cpu().numpy()
                fig.add_trace(go.Scatter(
                    x=embeddings_2d[:, 0],
                    y=embeddings_2d[:, 1],
                    mode='markers',
                    marker=dict(
                        color=colors,
                        colorscale='viridis',
                        size=5,
                        opacity=0.7
                    ),
                    text=[f"Node {i}" for i in range(len(embeddings_2d))],
                    hovertemplate="Node: %{text}<br>Class: %{marker.color}<extra></extra>"
                ))
            else:
                # Single color
                fig.add_trace(go.Scatter(
                    x=embeddings_2d[:, 0],
                    y=embeddings_2d[:, 1],
                    mode='markers',
                    marker=dict(size=5, opacity=0.7),
                    text=[f"Node {i}" for i in range(len(embeddings_2d))],
                    hovertemplate="Node: %{text}<extra></extra>"
                ))
            
            fig.update_layout(
                title="t-SNE Visualization of Node Embeddings",
                xaxis_title="t-SNE 1",
                yaxis_title="t-SNE 2",
                height=400
            )
            
            st.plotly_chart(fig, use_container_width=True)
    
    # Link prediction section
    st.header("Link Prediction")
    
    col3, col4 = st.columns([1, 1])
    
    with col3:
        st.subheader("Predict Link Probability")
        
        # Node selection
        node1 = st.selectbox(
            "Source Node",
            range(min(100, data.num_nodes)),
            help="Select the source node"
        )
        
        node2 = st.selectbox(
            "Target Node",
            range(min(100, data.num_nodes)),
            help="Select the target node"
        )
        
        if st.button("Predict Link"):
            with torch.no_grad():
                x = data.x.to(device)
                train_edge_index = data.train_pos_edge_index.to(device)
                z = model.encode(x, train_edge_index)
                
                # Get embeddings for selected nodes
                z1 = z[node1].unsqueeze(0)
                z2 = z[node2].unsqueeze(0)
                
                # Calculate link probability
                edge_index = torch.tensor([[node1], [node2]], device=device)
                prob = model.decode(z, edge_index).item()
                
                st.success(f"Link probability: {prob:.4f}")
    
    with col4:
        st.subheader("Top-K Similar Nodes")
        
        k = st.slider("Number of similar nodes", 1, 20, 5)
        
        if st.button("Find Similar Nodes"):
            with torch.no_grad():
                x = data.x.to(device)
                train_edge_index = data.train_pos_edge_index.to(device)
                z = model.encode(x, train_edge_index)
                
                # Calculate cosine similarity
                similarities = torch.cosine_similarity(z[node1:node1+1], z, dim=1)
                
                # Get top-k similar nodes
                top_k_indices = torch.topk(similarities, k+1)[1][1:]  # Exclude self
                
                st.write("Most similar nodes:")
                for i, idx in enumerate(top_k_indices):
                    sim_score = similarities[idx].item()
                    st.write(f"{i+1}. Node {idx.item()}: {sim_score:.4f}")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "This demo showcases Graph Autoencoders for unsupervised link prediction. "
        "The model learns node embeddings by reconstructing the graph structure."
    )


if __name__ == "__main__":
    main()
