#!/usr/bin/env python3
"""A6 Speech Processing — CLI runner. Runs in the `openvoice` conda env.

Exercise 2 — toy CTC:
  python run.py --model ctc --epochs 300 --train

Exercise 3 — wav2vec2 vs raw-mel linear probe (SpeechCommands):
  python run.py --model wav2vec2-probe --dataset speechcommands --classes yes,no,stop,go --train

Exercise 4 — voice cloning (needs my_voice.wav + the OpenVoice env):
  python run.py --model voice-clone --extract-se --reference my_voice.wav
  python run.py --model voice-clone --accent us  --text "I got the job!"        --generate
  python run.py --model voice-clone --accent all --text "I got the job!"        --generate
  python run.py --model voice-clone --language ES --text "Hola, como estas?"    --generate --reference my_voice.wav
"""
import argparse
import json
import os

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs('saved', exist_ok=True)


def run_ctc(args):
    from speech.ctc import train_ctc, WORDS, synthesize_frames, greedy_decode, IDX2CHAR
    import random
    model, cer, below10 = train_ctc(steps=args.epochs, device=DEVICE)
    print(f'CTC final CER={cer[-1]*100:.1f}% | CER<10% first at step {below10}')
    torch.save(model.state_dict(), 'saved/ctc.pt')
    json.dump({'cer': cer, 'below10_step': below10}, open('saved/ctc_log.json', 'w'))
    # CER curve
    plt.figure(figsize=(7, 4)); plt.plot(cer)
    plt.axhline(0.1, ls='--', c='r', label='10%')
    if below10: plt.axvline(below10, ls=':', c='g', label=f'step {below10}')
    plt.xlabel('training step'); plt.ylabel('char error rate')
    plt.title('CTC character error rate vs step'); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig('saved/ctc_cer_curve.png', dpi=120); plt.close()
    # greedy-decode grid
    random.seed(1); model.eval()
    fig, axes = plt.subplots(len(WORDS), 1, figsize=(9, 1.1 * len(WORDS)))
    for ax, w in zip(axes, WORDS):
        frames = torch.tensor(synthesize_frames(w), dtype=torch.float32, device=DEVICE).unsqueeze(0)
        with torch.no_grad(): lp = model(frames)[0]
        ids = lp.argmax(-1).tolist()
        chars = [IDX2CHAR.get(i, '_') if i != 0 else '_' for i in ids]
        dec = greedy_decode(lp)
        ax.imshow(np.array(ids)[None], aspect='auto', cmap='tab20')
        ax.set_yticks([]); ax.set_xticks([])
        ax.set_ylabel(f'{w}->{dec}', rotation=0, ha='right', va='center', fontsize=8,
                      color='green' if dec == w else 'red')
    plt.suptitle('CTC greedy decoding (per-frame argmax; label = true->decoded)')
    plt.tight_layout(); plt.savefig('saved/ctc_greedy_decode.png', dpi=120); plt.close()
    print('saved saved/ctc_cer_curve.png, saved/ctc_greedy_decode.png')


def run_probe(args):
    from speech.probe import run_probe as _rp
    from sklearn.manifold import TSNE
    words = args.classes.split(',') if args.classes else ['yes', 'no', 'stop', 'go']
    mel_acc, w2v_acc, Xw2v, y = _rp(words, device=DEVICE)
    print(f'raw mel (mean-pooled): {mel_acc*100:.1f}%')
    print(f'wav2vec2 (frozen)    : {w2v_acc*100:.1f}%   | gain +{(w2v_acc-mel_acc)*100:.1f} pts '
          f'| random {100/len(words):.1f}%')
    json.dump({'classes': words, 'mel_acc': mel_acc, 'wav2vec2_acc': w2v_acc},
              open('saved/probe_log.json', 'w'))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].bar(['raw mel', 'wav2vec2'], [mel_acc*100, w2v_acc*100], color=['#e76f51', '#2a9d8f'])
    ax[0].axhline(100/len(words), ls='--', c='gray', label='random')
    ax[0].set_ylabel('Test accuracy (%)'); ax[0].set_title(f'Linear probe ({len(words)} classes)'); ax[0].legend()
    proj = TSNE(n_components=2, perplexity=15, random_state=42, init='pca').fit_transform(Xw2v)
    for c, name in enumerate(words):
        m = y == c; ax[1].scatter(proj[m, 0], proj[m, 1], label=name, s=18, alpha=.7)
    ax[1].legend(fontsize=7); ax[1].set_title('wav2vec2 embeddings (t-SNE)'); ax[1].axis('off')
    plt.tight_layout(); plt.savefig('saved/probe_comparison.png', dpi=120); plt.close()
    print('saved saved/probe_comparison.png')


def run_voice_clone(args):
    from speech import voice_clone as vc
    converter, ckpt = vc.load_converter(DEVICE)
    ref = args.reference or 'my_voice.wav'
    if not os.path.exists(ref):
        print(f'Reference audio not found: {ref} — record ~20s and save it there.'); return

    if args.extract_se:
        se = vc.extract_reference_se(ref, converter, DEVICE)
        torch.save(se, 'saved/reference_se.pt')
        print(f'Extracted tone-color embedding {tuple(se.shape)} -> saved/reference_se.pt')
        return

    target_se = vc.extract_reference_se(ref, converter, DEVICE)
    text = args.text or 'I got the job!'
    if args.language:                                   # cross-lingual
        out = vc.clone_cross_lingual(text, args.language, target_se, converter, device=DEVICE)
        print(f'cross-lingual [{args.language}] -> {out} | {vc.audio_stats(out)}')
        return

    accents = list(vc.EN_ACCENTS) if args.accent == 'all' else [args.accent]
    tts = vc._melo('EN', DEVICE)
    results = {}
    for acc in accents:
        out, cs = vc.clone_accent(text, acc, target_se, converter, ckpt, out_dir='saved',
                                  tts=tts, device=DEVICE)
        results[acc] = {'file': out, 'cosine': round(cs, 3), **vc.audio_stats(out)}
        print(f'  {acc:5} | cosine(ref,clone)={cs:.3f} | {out}')
    json.dump(results, open('saved/voice_clone_log.json', 'w'), indent=2)
    if len(accents) > 1:                                # mel grid (Part 5.4)
        import soundfile as sf, librosa
        fig, axes = plt.subplots(1, len(accents), figsize=(3.2 * len(accents), 3))
        for ax, acc in zip(np.atleast_1d(axes), accents):
            wav, sr = sf.read(results[acc]['file'], dtype='float32')
            if wav.ndim > 1: wav = wav.mean(1)
            M = librosa.power_to_db(librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=80))
            ax.imshow(M, aspect='auto', origin='lower', cmap='magma'); ax.set_title(acc); ax.axis('off')
        plt.suptitle('Same cloned voice across accents (mel spectrogram)')
        plt.tight_layout(); plt.savefig('saved/voice_clone_mel_grid.png', dpi=120); plt.close()
        print('saved saved/voice_clone_mel_grid.png')


def main():
    p = argparse.ArgumentParser(description='A6 Speech runner',
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument('--model', choices=['ctc', 'wav2vec2-probe', 'voice-clone'])
    p.add_argument('--train', action='store_true')
    p.add_argument('--generate', action='store_true')
    p.add_argument('--epochs', type=int, default=300)
    p.add_argument('--dataset', default='speechcommands')
    p.add_argument('--classes', default=None)
    # voice-clone
    p.add_argument('--extract-se', action='store_true', dest='extract_se')
    p.add_argument('--reference', default=None)
    p.add_argument('--accent', default='all')
    p.add_argument('--text', default=None)
    p.add_argument('--language', default=None)
    args = p.parse_args()
    print(f'Device: {DEVICE}')
    if args.model == 'ctc':
        run_ctc(args)
    elif args.model == 'wav2vec2-probe':
        run_probe(args)
    elif args.model == 'voice-clone':
        run_voice_clone(args)
    else:
        p.print_help()


if __name__ == '__main__':
    main()
