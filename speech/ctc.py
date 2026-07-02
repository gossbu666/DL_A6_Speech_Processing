"""Part 3 / Exercise 2 — CTC on a synthetic frame->character task.

Provides the from-scratch CTC pieces (collapse, forward log-prob), a tiny
BiLSTM+CTC model on synthetic frames, and (Exercise 2c) a training loop that
tracks Character Error Rate via a hand-written edit distance.
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BLANK = '_'
ALPHABET = list('helo wrd')
CHAR2IDX = {c: i + 1 for i, c in enumerate(ALPHABET)}   # 0 reserved for blank
IDX2CHAR = {i + 1: c for i, c in enumerate(ALPHABET)}
VOCAB_SIZE = len(ALPHABET) + 1
N_MELS = 20
WORDS = ['hello', 'world', 'hero', 'red', 'led', 'doer']
NEG_INF = -1e9


def ctc_collapse(alignment):
    """Merge consecutive duplicates, then strip blanks."""
    merged = []
    for ch in alignment:
        if not merged or ch != merged[-1]:
            merged.append(ch)
    return ''.join(ch for ch in merged if ch != BLANK)


def log_add(a, b):
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def ctc_forward_log_prob(log_probs, labels, blank=0):
    """Forward algorithm (log-space): log P_CTC(labels | log_probs). log_probs: (T, V)."""
    T, V = log_probs.shape
    ext = [blank]
    for lab in labels:
        ext += [lab, blank]
    S = len(ext)
    alpha = np.full((T, S), NEG_INF)
    alpha[0, 0] = log_probs[0, ext[0]]
    if S > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            stay = alpha[t - 1, s]
            prev = alpha[t - 1, s - 1] if s - 1 >= 0 else NEG_INF
            skip = NEG_INF
            if s - 2 >= 0 and ext[s] != blank and ext[s] != ext[s - 2]:
                skip = alpha[t - 1, s - 2]
            alpha[t, s] = log_add(log_add(stay, prev), skip) + log_probs[t, ext[s]]
    if S == 1:
        return alpha[T - 1, S - 1]
    return log_add(alpha[T - 1, S - 1], alpha[T - 1, S - 2])


def synthesize_frames(word, frames_per_char=(3, 8)):
    """Each character stretched across a random number of noisy frames."""
    frames = []
    for ch in word:
        n = random.randint(*frames_per_char)
        base = np.zeros(N_MELS)
        base[CHAR2IDX[ch] % N_MELS] = 3.0
        for _ in range(n):
            frames.append(base + np.random.randn(N_MELS) * 0.5)
    return np.stack(frames)


class TinyCTCModel(nn.Module):
    """BiLSTM encoder -> linear -> log-softmax over (blank + alphabet)."""

    def __init__(self, in_dim=N_MELS, hidden=64, vocab=VOCAB_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, vocab)

    def forward(self, x):
        h, _ = self.lstm(x)
        return F.log_softmax(self.fc(h), dim=-1)


def edit_distance(a, b):
    """Levenshtein distance, written from scratch (Exercise 2c)."""
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[n]


def greedy_decode(log_probs):
    """(T, V) log-probs -> decoded word via argmax + CTC collapse."""
    ids = log_probs.argmax(-1).tolist()
    chars = [IDX2CHAR.get(i, BLANK) if i != 0 else BLANK for i in ids]
    return ctc_collapse(chars)


def train_ctc(frames_per_char=(3, 8), steps=300, lr=1e-2, seed=0, device='cpu'):
    """Train TinyCTC on the synthetic task; track CER per step (Exercise 2c)."""
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = TinyCTCModel().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    cer_hist, below10 = [], None
    for step in range(steps):
        feats = [torch.tensor(synthesize_frames(w, frames_per_char), dtype=torch.float32)
                 for w in WORDS]
        lens = torch.tensor([f.shape[0] for f in feats])
        Tmax = int(lens.max())
        X = torch.zeros(len(WORDS), Tmax, N_MELS)
        for i, f in enumerate(feats):
            X[i, :f.shape[0]] = f
        X = X.to(device)
        logp = model(X)
        targets = torch.cat([torch.tensor([CHAR2IDX[c] for c in w]) for w in WORDS]).to(device)
        tgt_len = torch.tensor([len(w) for w in WORDS])
        loss = ctc(logp.transpose(0, 1), targets, lens, tgt_len)
        opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            cers = [edit_distance(greedy_decode(model(X[i:i + 1, :lens[i]])[0]), WORDS[i]) / len(WORDS[i])
                    for i in range(len(WORDS))]
        model.train()
        cer = float(np.mean(cers))
        cer_hist.append(cer)
        if below10 is None and cer < 0.10:
            below10 = step
    return model, cer_hist, below10
