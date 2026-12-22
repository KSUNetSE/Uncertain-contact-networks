from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn.functional import embedding_bag, mse_loss


class DeepSets(nn.Module):
    """Encodes each distinct history once; codes give the history index of every individual."""

    def __init__(self, histories, outputs):
        super().__init__()
        self.histories = torch.from_numpy(histories)
        self.encoder = nn.Sequential(nn.Linear(histories.shape[1], 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, outputs))

    def forward(self, codes):
        return self.head(embedding_bag(codes, self.encoder(self.histories), mode="mean"))


def fit(histories, codes, targets, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    train, valid = np.split(rng.permutation(len(targets)), [int(0.8 * len(targets))])
    mean, sd = targets[train].mean(axis=0), targets[train].std(axis=0)
    x, y = torch.from_numpy(codes), torch.from_numpy(((targets - mean) / sd).astype(np.float32))
    x_valid, y_valid = x[valid], y[valid]
    model = DeepSets(histories, targets.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, fused=True)
    best, waiting = np.inf, 0
    for epoch in range(200):
        for batch in torch.from_numpy(rng.permutation(train)).split(128):
            optimizer.zero_grad()
            mse_loss(model(x[batch]), y[batch]).backward()
            optimizer.step()
        with torch.no_grad():
            loss = mse_loss(model(x_valid), y_valid).item()
        if loss < best - 1e-5:
            best, waiting, weights = loss, 0, deepcopy(model.state_dict())
        else:
            waiting += 1
            if waiting == 20:
                break
    model.load_state_dict(weights)
    model.mean, model.sd = mean, sd
    model.info = dict(seed=seed, epochs=epoch + 1, validation_loss=best)
    return model


def embed(model, codes):
    with torch.no_grad():
        return model(torch.from_numpy(codes)).numpy() * model.sd + model.mean
