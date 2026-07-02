"""Part 4 / Exercise 3 — wav2vec2 linear probe vs raw-mel baseline on SpeechCommands.

Reads WAVs directly with soundfile (torchaudio 2.11 load() routes through torchcodec,
which fails to load libnppicc here; SpeechCommands are plain 16 kHz WAVs).
"""
import glob

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
import soundfile as sf
from sklearn.model_selection import train_test_split

SC_ROOT = 'data/SpeechCommands/speech_commands_v0.02'
_mel_tf = T.MelSpectrogram(sample_rate=16000, n_fft=1024, hop_length=256, n_mels=80)


def collect(words, n_per=40):
    clips, y = [], []
    for wi, w in enumerate(words):
        for f in sorted(glob.glob(f'{SC_ROOT}/{w}/*.wav'))[:n_per]:
            wav, _ = sf.read(f, dtype='float32')
            clips.append(torch.from_numpy(wav).unsqueeze(0))
            y.append(wi)
    return clips, np.array(y)


def mel_feature(wf):
    """Log-mel, mean-pooled over time -> 80-dim (Part 2 recipe)."""
    m = torch.log(_mel_tf(wf) + 1e-9)
    return m.mean(-1).squeeze(0).numpy()


def build_wav2vec2(device='cuda'):
    from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
    ext = Wav2Vec2FeatureExtractor.from_pretrained('facebook/wav2vec2-base')
    model = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base').to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return ext, model


def w2v_feature(wf, ext, model, device='cuda'):
    with torch.no_grad():
        inp = ext(wf.squeeze(0).numpy(), sampling_rate=16000, return_tensors='pt')
        out = model(inp.input_values.to(device)).last_hidden_state   # (1,T,768)
    return out.mean(1).squeeze(0).cpu().numpy()


def linear_probe(X, y, epochs=100, device='cuda'):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    Xtr = torch.tensor(Xtr, dtype=torch.float32, device=device)
    Xte = torch.tensor(Xte, dtype=torch.float32, device=device)
    ytr = torch.tensor(ytr, device=device); yte = torch.tensor(yte, device=device)
    torch.manual_seed(0)
    clf = nn.Linear(X.shape[1], int(y.max()) + 1).to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2)
    for _ in range(epochs):
        clf.train(); opt.zero_grad(); F.cross_entropy(clf(Xtr), ytr).backward(); opt.step()
    clf.eval()
    with torch.no_grad():
        acc = (clf(Xte).argmax(1) == yte).float().mean().item()
    return acc


def run_probe(words, device='cuda'):
    """Return (mel_acc, wav2vec2_acc, wav2vec2_features, labels)."""
    clips, y = collect(words)
    Xmel = np.stack([mel_feature(w) for w in clips])
    ext, model = build_wav2vec2(device)
    Xw2v = np.stack([w2v_feature(w, ext, model, device) for w in clips])
    return linear_probe(Xmel, y, device=device), linear_probe(Xw2v, y, device=device), Xw2v, y
