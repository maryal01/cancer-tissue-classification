"""Graph neural network for the core / edge / transitory classification.

The graph
    One graph per tissue section. Every spot is a node, "nc" spots included:
    they are never classified, but their expression is real context for the
    spots next to them. Edges join spots that touch on the Visium grid
    (adata.obsp["neighbors"], built in data.py). Sections are never linked to
    each other, so a held-out patient's spots cannot affect training.

The network (GraphSAGE with a mean aggregator)
    each layer:  h_new = ReLU( W_self h  +  W_nbr (mean of h over the touching spots) )
    Two layers, so each prediction uses the spot itself, its neighbours and
    their neighbours. A final linear layer gives one score per class.
    With graph=False the neighbour term is dropped and the same network is a
    plain multilayer perceptron (MLP), which shows what the graph adds.

Node features
    The most variable genes among the training spots (log1p SCT counts) and,
    optionally, the nine CARD cell-type proportions. Each feature is
    standardised with the training spots' mean and SD.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn

from . import CLASSES
from .models import TopVarianceGenes


@dataclass
class GNNSettings:
    """Network settings, fixed in advance. Only the number of epochs is tuned."""

    hidden: int = 64             # units per layer
    n_layers: int = 2            # message-passing layers (2 = neighbours of neighbours)
    dropout: float = 0.5
    learning_rate: float = 0.01
    weight_decay: float = 5e-4   # L2 penalty on the weights
    max_epochs: int = 300
    eval_every: int = 10         # epochs between validation checks
    graph: bool = True           # False = the same network without neighbours (MLP)


# ---- Data ------------------------------------------------------------------

def spot_labels(adata, use_card):
    """Class index for every spot, or -1 for spots that are not classified.

    "nc" spots are never classified. With CARD features, spots that CARD did
    not deconvolve (sample_3's spots without coordinates) are left out too,
    as in make_features() in features.py.
    """
    codes = {name: i for i, name in enumerate(CLASSES)}
    y = pd.Series(adata.obs["region"].astype(str)).map(codes).fillna(-1).to_numpy(dtype=np.int64)
    if use_card:
        y[adata.obsm["card"].isna().any(axis=1).to_numpy()] = -1
    return y


def node_features(adata, fit_on, n_genes, use_card):
    """Feature matrix for every spot. Gene choice and scaling use the fit_on spots only."""
    genes = TopVarianceGenes(n_genes, gene_cols=np.arange(adata.n_vars)).fit(adata.X[fit_on])
    blocks = [genes.transform(adata.X)]
    if use_card:
        blocks.append(adata.obsm["card"].to_numpy(dtype=np.float32))
    x = np.hstack(blocks).astype(np.float32)

    mean = np.nanmean(x[fit_on], axis=0)
    sd = np.nanstd(x[fit_on], axis=0)
    x = (x - mean) / np.where(sd > 0, sd, 1)
    # Spots without CARD proportions get the training mean (0 after scaling).
    # They have no neighbours and are not classified, so this affects nothing.
    return np.nan_to_num(x)


@dataclass
class Graph:
    """Some whole tissue sections: node features, adjacency and labels."""

    nodes: np.ndarray       # positions of these spots in the AnnData
    x: torch.Tensor         # spots x features
    adjacency: torch.Tensor # sparse; each row averages over the touching spots
    y: torch.Tensor         # class index, -1 = not classified

    @property
    def labelled(self):
        return self.y >= 0


def make_graph(x, adjacency, y, nodes):
    """Graph of the given spots. Pass whole sections, so that no edge is cut."""
    sub = sp.coo_matrix(adjacency[nodes][:, nodes])
    indices = torch.from_numpy(np.vstack([sub.row, sub.col]).astype(np.int64))
    values = torch.from_numpy(sub.data.astype(np.float32))
    return Graph(
        nodes=nodes,
        x=torch.from_numpy(x[nodes]),
        adjacency=torch.sparse_coo_tensor(indices, values, sub.shape,
                                          check_invariants=True).coalesce(),
        y=torch.from_numpy(y[nodes]),
    )


# ---- Network ---------------------------------------------------------------

class SAGELayer(nn.Module):
    """h_new = W_self h + W_nbr (mean of h over the touching spots)."""

    def __init__(self, n_in, n_out, graph=True):
        super().__init__()
        self.self_weight = nn.Linear(n_in, n_out)
        self.neighbor_weight = nn.Linear(n_in, n_out, bias=False) if graph else None

    def forward(self, h, adjacency):
        out = self.self_weight(h)
        if self.neighbor_weight is not None:
            # (A h) W equals A (h W); the right-hand side is cheaper.
            out = out + torch.sparse.mm(adjacency, self.neighbor_weight(h))
        return out


class SpotGNN(nn.Module):
    def __init__(self, n_features, settings):
        super().__init__()
        sizes = [n_features] + [settings.hidden] * settings.n_layers
        self.layers = nn.ModuleList(
            SAGELayer(n_in, n_out, settings.graph) for n_in, n_out in zip(sizes, sizes[1:])
        )
        self.output = nn.Linear(settings.hidden, len(CLASSES))
        self.dropout = settings.dropout

    def forward(self, x, adjacency):
        h = x
        for layer in self.layers:
            h = F.dropout(h, self.dropout, self.training)
            h = F.relu(layer(h, adjacency))
        return self.output(F.dropout(h, self.dropout, self.training))


# ---- Training --------------------------------------------------------------

def train(graph, settings, n_epochs, seed=0, val_graph=None):
    """Full-batch training on the labelled spots of `graph`.

    Returns the model and, when val_graph is given, a dict
    {epoch: validation macro-F1} filled every settings.eval_every epochs.
    """
    torch.manual_seed(seed)
    model = SpotGNN(graph.x.shape[1], settings)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings.learning_rate,
                                 weight_decay=settings.weight_decay)

    mask = graph.labelled
    # Balanced class weights, like class_weight="balanced" in models.py.
    counts = torch.bincount(graph.y[mask], minlength=len(CLASSES)).float()
    class_weights = counts.sum() / (len(CLASSES) * counts)

    val_scores = {}
    for epoch in range(1, n_epochs + 1):
        model.train()
        optimiser.zero_grad()
        logits = model(graph.x, graph.adjacency)
        loss = F.cross_entropy(logits[mask], graph.y[mask], weight=class_weights)
        loss.backward()
        optimiser.step()
        if val_graph is not None and epoch % settings.eval_every == 0:
            val_scores[epoch] = macro_f1(model, val_graph)
    return model, val_scores


@torch.no_grad()
def predict(model, graph):
    """Predicted class index for every spot of the graph."""
    model.eval()
    return model(graph.x, graph.adjacency).argmax(dim=1).numpy()


def macro_f1(model, graph):
    """Macro-F1 over the labelled spots of the graph."""
    mask = graph.labelled.numpy()
    return f1_score(graph.y.numpy()[mask], predict(model, graph)[mask], average="macro")
