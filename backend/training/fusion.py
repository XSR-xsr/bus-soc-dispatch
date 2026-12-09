import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

SEED = 42

F18 = ["SOC_last", "剩余时间_s", "经度_当前", "纬度_当前", "经度_终点", "纬度_终点"] + \
      [p + "_" + s for p in ["电机母线电流", "单体压max", "单体压min", "温度min"] for s in ("mean", "last", "std")]

VMAX = np.array([100., 120., 1200., 400., 9000., 120., 150., 600., 5., 5., 80.], dtype=np.float32)

VMIN = np.array([0., 0., 0., -400., 0., -40., -40., 0., 0., 0., -40.], dtype=np.float32)

def set_seed(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(8)

def balanced_weights(vehicles):
    """每辆车总权重相同、车内片段等权，整体平均权重为1。"""
    vehicles = np.asarray(vehicles)
    counts = pd.Series(vehicles).value_counts()
    n_vehicles = len(counts)
    w = np.array([len(vehicles) / (n_vehicles * counts[v]) for v in vehicles], dtype=np.float64)
    return w

def choose_weight(y, a, b, weights):
    """只用内部验证车选择LightGBM权重，采用车辆平衡MAE。"""
    best = (0.5, np.inf)
    for w in np.arange(0, 1.001, 0.05):
        pred = w * a + (1 - w) * b
        mae = float(np.sum(weights * np.abs(y - pred)) / np.sum(weights))
        if mae < best[1]:
            best = (float(round(w, 2)), mae)
    return best

def slim_sequence(raw):
    x = np.clip((np.asarray(raw, dtype=np.float32) - VMIN) / (VMAX - VMIN), 0, 1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    ds = x[:, ::5, :]                       # 19 × 11
    last = x[:, -1:, :]                     # 1 × 11
    seq = np.concatenate([ds, last], axis=1) # 20 × 11
    flat = seq.reshape(len(x), -1)
    stat = np.concatenate([seq.mean(1), seq.std(1), seq[:, 0, :], seq[:, -1, :]], axis=1)
    return np.concatenate([flat, stat], axis=1).astype(np.float32)

def slim_static(tab):
    tab = np.asarray(tab, dtype=np.float32)
    out = np.column_stack([
        np.clip(tab[:, 0] / 7200., 0, 3),
        np.clip(tab[:, 1] / 20., 0, 2),
        np.clip(tab[:, 2] / 100., 0, 1),
        np.clip(np.abs(tab[:, 3]) / 0.15, 0, 2),
        np.clip(tab[:, 4] / 20., 0, 2),
    ])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

class GRUNet(nn.Module):
    def __init__(self, nseq=264, nstat=5, hidden=48):
        super().__init__()
        self.gru = nn.GRU(nseq, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + nstat, 32), nn.ReLU(), nn.Dropout(0.1), nn.Linear(32, 1))

    def forward(self, x, s):
        h, _ = self.gru(x.unsqueeze(1))
        return self.head(torch.cat([h[:, -1, :], s], dim=1)).squeeze(-1)

def fit_gru(x, s, y, fit_idx, w, eval_x, eval_s, eval_y=None, eval_w=None,
            max_epochs=80, patience=8, monitor=True):
    fit_idx = np.asarray(fit_idx, dtype=int)
    w = np.asarray(w, dtype=np.float32)
    xm, xs = x[fit_idx].mean(0), x[fit_idx].std(0) + 1e-6
    sm, ss = s[fit_idx].mean(0), s[fit_idx].std(0) + 1e-6
    smax = np.maximum(np.abs(y[fit_idx]).max(), 1.0)
    xn = np.clip((x[fit_idx] - xm) / xs, -5, 5).astype(np.float32)
    sn = np.clip((s[fit_idx] - sm) / ss, -5, 5).astype(np.float32)
    yn = (y[fit_idx] / smax).astype(np.float32)
    ex = np.clip((eval_x - xm) / xs, -5, 5).astype(np.float32)
    es = np.clip((eval_s - sm) / ss, -5, 5).astype(np.float32)
    ds = TensorDataset(torch.from_numpy(xn), torch.from_numpy(sn), torch.from_numpy(yn), torch.from_numpy(w))
    dl = DataLoader(ds, batch_size=512, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    set_seed()
    net = GRUNet(x.shape[1], s.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=0.1, reduction="none")
    best, best_state, best_epoch, wait = np.inf, None, 0, 0
    xt = torch.from_numpy(ex)
    st = torch.from_numpy(es)
    for ep in range(1, max_epochs + 1):
        net.train()
        for xb, sb, yb, wb in dl:
            opt.zero_grad()
            loss = (loss_fn(net(xb, sb), yb) * wb).sum() / wb.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if monitor:
            net.eval()
            with torch.no_grad():
                pred = (net(xt, st).numpy() * smax).astype(float)
            score = float(np.sum(eval_w * np.abs(eval_y - pred)) / np.sum(eval_w))
            if score < best - 1e-6:
                best, best_epoch, wait = score, ep, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
    if monitor and best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = (net(xt, st).numpy() * smax).astype(float)
    return pred, best_epoch if monitor else max_epochs
