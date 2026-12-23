"""Four synthetic sequence tasks, generated deterministically. Each returns (inputs (T, d), targets (T,)) with the split
train = [0, 5000), val = [5000, 7000), test = [7000, 10000) of one continuous sequence (state carried across splits)."""
import functools

import numpy as np

N, TRAIN, VAL = 10000, 5000, 7000
WASHOUT = 200


def narma10(seed=1):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, N + 50)
    y = np.zeros(N + 50)
    for t in range(9, N + 49):
        y[t + 1] = 0.3 * y[t] + 0.05 * y[t] * y[t - 9:t + 1].sum() + 1.5 * u[t - 9] * u[t] + 0.1
    return u[50:, None], y[50:]


def mackey_glass(horizon=40, tau=17.0, seed=2):
    """Mackey-Glass (tau 17), Euler dt 0.1, sampled every 1 time unit; predict x(t + horizon)."""
    rng = np.random.default_rng(seed)
    dt, sub = 0.1, 10
    hist = int(tau / dt)
    n_steps = (N + horizon + 1000) * sub
    x = np.zeros(n_steps + hist)
    x[:hist] = 1.2 + 0.05 * rng.standard_normal(hist)
    for i in range(hist, n_steps + hist - 1):
        xt = x[i - hist]
        x[i + 1] = x[i] + dt * (0.2 * xt / (1 + xt ** 10) - 0.1 * x[i])
    s = x[hist::sub][1000:1000 + N + horizon]
    return s[:N, None], s[horizon:horizon + N]


def lorenz(horizon=16, seed=3):
    """Lorenz-63 (sigma 10, rho 28, beta 8/3), RK4 dt 0.01, sampled every 5 steps (0.05); input x,y,z; predict x(t + horizon)."""
    rng = np.random.default_rng(seed)
    f = lambda v: np.array([10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]])
    v = np.array([1.0, 1.0, 1.0]) + 0.1 * rng.standard_normal(3)
    out = np.zeros((N + horizon + 1000, 3))
    dt = 0.01
    for i in range(len(out)):
        for _ in range(5):
            k1 = f(v); k2 = f(v + dt / 2 * k1); k3 = f(v + dt / 2 * k2); k4 = f(v + dt * k3)
            v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[i] = v
    s = out[1000:]
    return s[:N], s[horizon:horizon + N, 0]


def memory(delay=30, seed=4):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1, 1, N)
    y = np.zeros(N)
    y[delay:] = u[:-delay]
    return u[:, None], y


TASKS = {"narma10": narma10, "mackey_glass": mackey_glass, "lorenz": lorenz, "memory30": memory}


@functools.lru_cache(maxsize=None)
def load(task, data_seed=None):
    """data_seed None: the fixed tuning sequence of version 1 (seeds 1-4); otherwise a newly generated sequence."""
    u, y = TASKS[task]() if data_seed is None else TASKS[task](seed=data_seed)
    mu, sd = u[:TRAIN].mean(0), u[:TRAIN].std(0) + 1e-9
    ym, ys = y[:TRAIN].mean(), y[:TRAIN].std() + 1e-9
    return ((u - mu) / sd).astype(np.float64), ((y - ym) / ys).astype(np.float64)


def nrmse(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2) / np.var(y)))
