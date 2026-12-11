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
    With layer="gat" each layer is a graph attention layer instead (GAT,
    Velickovic et al. 2018): the spot and its touching spots are averaged with
    learned attention weights, 4 heads of 16 units (64 in all, as above).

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
    layer: str = "sage"          # "sage" (GraphSAGE, mean) or "gat" (graph attention)


# ---- Data ------------------------------------------------------------------

def spot_labels(adata, decon=None):
    """Class index for every spot, or -1 for spots that are not classified.

    "nc" spots are never classified. With deconvolution features (decon = "card"
    or "stdecon", a key of adata.obsm), spots the method did not deconvolve
    (sample_3's spots without coordinates, for CARD) are left out too, as in
    make_features() in features.py.
    """
    codes = {name: i for i, name in enumerate(CLASSES)}
    y = pd.Series(adata.obs["region"].astype(str)).map(codes).fillna(-1).to_numpy(dtype=np.int64)
    if decon:
        y[adata.obsm[decon].isna().any(axis=1).to_numpy()] = -1
    return y


def node_features(adata, fit_on, n_genes, decon=None):
    """Feature matrix for every spot. Gene choice and scaling use the fit_on spots only."""
    genes = TopVarianceGenes(n_genes, gene_cols=np.arange(adata.n_vars)).fit(adata.X[fit_on])
    blocks = [genes.transform(adata.X)]
    if decon:
        blocks.append(adata.obsm[decon].to_numpy(dtype=np.float32))
    x = np.hstack(blocks).astype(np.float32)

    mean = np.nanmean(x[fit_on], axis=0)
    sd = np.nanstd(x[fit_on], axis=0)
    x = (x - mean) / np.where(sd > 0, sd, 1)
    # Spots without proportions get the training mean (0 after scaling).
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


class GATLayer(nn.Module):
    """Graph attention: h_new(i) = sum over j in {i} and the spots touching i of
    a_ij W h(j), where a_ij = softmax over j of LeakyReLU(a . [W h(i), W h(j)]),
    one set of weights per head. The heads are concatenated."""

    def __init__(self, n_in, n_out, heads=4):
        super().__init__()
        assert n_out % heads == 0
        self.heads, self.dim = heads, n_out // heads
        self.weight = nn.Linear(n_in, n_out, bias=False)
        self.att_self = nn.Parameter(torch.empty(heads, self.dim))
        self.att_nbr = nn.Parameter(torch.empty(heads, self.dim))
        self.bias = nn.Parameter(torch.zeros(n_out))
        nn.init.xavier_uniform_(self.att_self)
        nn.init.xavier_uniform_(self.att_nbr)
        self._edges = None

    def edges(self, adjacency):
        """(target, source) pairs: the touching spots plus a self-loop for every spot."""
        if self._edges is None or self._edges[0] is not adjacency:
            n = adjacency.shape[0]
            target, source = adjacency.coalesce().indices()
            loops = torch.arange(n)
            self._edges = (adjacency, torch.cat([target, loops]), torch.cat([source, loops]))
        return self._edges[1:]

    def forward(self, h, adjacency):
        n = h.shape[0]
        target, source = self.edges(adjacency)
        wh = self.weight(h).view(n, self.heads, self.dim)
        score = F.leaky_relu((wh * self.att_self).sum(-1)[target]
                             + (wh * self.att_nbr).sum(-1)[source], 0.2)       # edges x heads
        # softmax over each spot's incoming edges
        top = torch.full((n, self.heads), -torch.inf).scatter_reduce(
            0, target[:, None].expand_as(score), score, reduce="amax", include_self=True)
        weight = torch.exp(score - top[target])
        total = torch.zeros(n, self.heads).index_add_(0, target, weight)
        weight = weight / total[target]
        out = torch.zeros_like(wh).index_add_(0, target, weight[..., None] * wh[source])
        return out.reshape(n, -1) + self.bias


class SpotGNN(nn.Module):
    def __init__(self, n_features, settings):
        super().__init__()
        sizes = [n_features] + [settings.hidden] * settings.n_layers
        if settings.graph and settings.layer == "gat":
            layers = (GATLayer(n_in, n_out) for n_in, n_out in zip(sizes, sizes[1:]))
        else:
            layers = (SAGELayer(n_in, n_out, settings.graph) for n_in, n_out in zip(sizes, sizes[1:]))
        self.layers = nn.ModuleList(layers)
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
