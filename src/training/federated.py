"""
Federated learning utilities for data partitioning and model aggregation.
"""
import numpy as np
import copy
import torch


def partition_iid(df, num_clients, random_state=42):
    """
    Partition data into IID (Independent and Identically Distributed) splits across clients.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        num_clients (int): Number of clients.
        random_state (int): Random seed for reproducibility.
    
    Returns:
        list: List of DataFrames, one per client.
    """
    np.random.seed(random_state)
    shuffled_indices = np.random.permutation(len(df))
    splits = np.array_split(shuffled_indices, num_clients)
    return [df.iloc[split].reset_index(drop=True) for split in splits]


def partition_non_iid(df, num_clients, alpha=0.5, random_state=42):
    """
    Partition data into non-IID splits using Dirichlet distribution.
    Creates heterogeneous label distributions across clients.
    
    Args:
        df (pd.DataFrame): Input dataframe.
        num_clients (int): Number of clients.
        alpha (float): Concentration parameter for Dirichlet (lower = more skewed).
        random_state (int): Random seed for reproducibility.
    
    Returns:
        list: List of DataFrames, one per client.
    """
    np.random.seed(random_state)
    labels = df['undernutrition_risk'].values
    unique_labels = np.unique(labels)
    label_indices = {l: np.where(labels == l)[0] for l in unique_labels}
    
    client_indices = [[] for _ in range(num_clients)]
    for l, idxs in label_indices.items():
        np.random.shuffle(idxs)
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        proportions = (proportions * len(idxs)).astype(int)
        proportions[-1] = len(idxs) - proportions[:-1].sum()
        start = 0
        for c, count in enumerate(proportions):
            client_indices[c].extend(idxs[start:start+count])
            start += count
    
    client_dfs = [df.iloc[idxs].reset_index(drop=True) for idxs in client_indices]
    return client_dfs


def aggregate_models(client_updates, client_weights):
    """
    Aggregate client model updates using weighted average (FedAvg).
    
    Args:
        client_updates (list): List of state_dicts from clients.
        client_weights (list): List of weights for each client (normalized).
    
    Returns:
        dict: Aggregated state_dict.
    """
    aggregated = copy.deepcopy(client_updates[0])
    for key in aggregated.keys():
        # Only aggregate floating point parameters
        if aggregated[key].dtype in [torch.float32, torch.float64]:
            aggregated[key] = torch.zeros_like(aggregated[key])
            for upd, w in zip(client_updates, client_weights):
                aggregated[key] += w * upd[key]
        # Non-float parameters (buffers, etc.) are kept from first client
    return aggregated
