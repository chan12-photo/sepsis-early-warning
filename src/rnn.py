"""LSTM and GRU that output one risk per hour from past and current hours only."""

import numpy as np
import torch
from torch import nn

from data import patient_starts
from metrics import RankMetrics

# oneDNN fails on some small LSTM inputs ("could not create a primitive") in torch 2.16.
torch.backends.mkldnn.set_flags(False)

BATCH = 64
MAX_EPOCHS = 40
PATIENCE = 5


class HourlyRNN(nn.Module):
    def __init__(self, kind, inputs, hidden):
        super().__init__()
        self.drop = nn.Dropout(0.2)
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[kind](inputs, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        # Right padding cannot change earlier outputs because the network is one-directional.
        out, _ = self.rnn(self.drop(x))
        return self.head(self.drop(out)).squeeze(-1)


def make_batches(patient, size=BATCH):
    """Group patients of similar length; each batch is a list of (start, end) rows."""
    starts = patient_starts(patient)
    spans = np.c_[starts, np.r_[starts[1:], len(patient)]]
    spans = spans[np.argsort(spans[:, 1] - spans[:, 0], kind="stable")]
    return [spans[i : i + size] for i in range(0, len(spans), size)]


def pad(spans, x, y):
    longest = int((spans[:, 1] - spans[:, 0]).max())
    xs = torch.zeros(len(spans), longest, x.shape[1])
    ys = torch.zeros(len(spans), longest)
    mask = torch.zeros(len(spans), longest, dtype=torch.bool)
    for i, (start, end) in enumerate(spans):
        xs[i, : end - start] = torch.from_numpy(x[start:end])
        ys[i, : end - start] = torch.from_numpy(y[start:end])
        mask[i, : end - start] = True
    return xs, ys, mask


@torch.no_grad()
def predict(model, x, patient):
    model.eval()
    score = np.empty(len(x), dtype=np.float32)
    dummy = np.zeros(len(x), dtype=np.float32)
    for spans in make_batches(patient, 256):
        xs, _, _ = pad(spans, x, dummy)
        out = torch.sigmoid(model(xs)).numpy()
        for i, (start, end) in enumerate(spans):
            score[start:end] = out[i, : end - start]
    return score


def train(kind, hidden, lr, seed, train_set, val_set):
    """Each set is (inputs, label, patient). Stop early on validation AUPRC."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, y, patient = train_set
    y = y.astype(np.float32)
    batches = [pad(spans, x, y) for spans in make_batches(patient)]
    model = HourlyRNN(kind, x.shape[1], hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    best, best_state, waited = -1.0, None, 0
    for _ in range(MAX_EPOCHS):
        model.train()
        for i in rng.permutation(len(batches)):
            xs, ys, mask = batches[i]
            loss = loss_fn(model(xs)[mask], ys[mask])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        auprc = RankMetrics(val_set[1], predict(model, val_set[0], val_set[2]))()[1]
        if auprc > best:
            best, waited = auprc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited == PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best
