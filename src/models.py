import numpy as np
import torch
import torch.nn as nn


def esn_features(u, hp, layers, units, seed):
    """Leaky deep echo state network. Layer 1 reads the input (scale in_scale), layer l>1 reads layer l-1 (scale inter_scale).
    Recurrent matrices: uniform(-1,1), density 0.1, rescaled to spectral radius rho. Returns concatenated states of all layers."""
    rng = np.random.default_rng(seed)
    T, din = u.shape
    a = hp["leak"]
    Ws, Wins, xs = [], [], []
    for l in range(layers):
        W = rng.uniform(-1, 1, (units, units)) * (rng.random((units, units)) < 0.1)
        rad = np.max(np.abs(np.linalg.eigvals(W))) if W.any() else 1.0
        Ws.append(W * (hp["rho"] / max(rad, 1e-6)))
        k = din if l == 0 else units
        Wins.append(rng.uniform(-1, 1, (units, k)) * (hp["in_scale"] if l == 0 else hp["inter_scale"]))
        xs.append(np.zeros(units))
    out = np.zeros((T, layers * units))
    for t in range(T):
        z = u[t]
        for l in range(layers):
            xs[l] = (1 - a) * xs[l] + a * np.tanh(Wins[l] @ z + Ws[l] @ xs[l])
            z = xs[l]
        out[t] = np.concatenate(xs)
    return out


def ridge_readout(F, y, split, washout, lam):
    X = np.concatenate([F, np.ones((len(F), 1))], 1)
    Xt, yt = X[washout:split], y[washout:split]
    w = np.linalg.solve(Xt.T @ Xt + lam * np.eye(X.shape[1]), Xt.T @ yt)
    return X @ w, X.shape[1]


class GRUNet(nn.Module):
    def __init__(self, din, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(din, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        return self.out(self.rnn(x)[0]).squeeze(-1)
