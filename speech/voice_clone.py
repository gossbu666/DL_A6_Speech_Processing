"""Part 5 / Exercise 4 — voice cloning with OpenVoice V2 + MeloTTS.

Runs ONLY in the `openvoice` conda env (py3.10) with the OpenVoice repo on the path.
Pipeline: reference audio -> tone-color embedding (get_se, VAD) ; MeloTTS synthesizes a
base voice per accent/language ; ToneColorConverter transfers the reference tone color ;
cosine similarity of tone-color embeddings measures identity retention (Exercise 4b).

Env-specific fixes baked in: pre-trust silero-vad (whisper VAD), download nltk data,
and use converter.extract_se (no VAD) for short generated clips.
"""
import os
import sys
import glob

import numpy as np
import torch

# make the OpenVoice repo importable (editable install fails on the `av` build)
_REPO = os.environ.get('OPENVOICE_REPO',
                       os.path.join(os.path.dirname(__file__), '..', '_openvoice', 'OpenVoice'))
_REPO = os.path.abspath(_REPO)
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

EN_ACCENTS = {'us': 'EN-US', 'br': 'EN-BR', 'india': 'EN_INDIA', 'au': 'EN-AU'}


def _prep_env():
    import nltk
    for r in ['averaged_perceptron_tagger_eng', 'averaged_perceptron_tagger', 'cmudict', 'punkt', 'punkt_tab']:
        try: nltk.download(r, quiet=True)
        except Exception: pass
    try:  # cache + trust silero-vad so whisper's VAD doesn't hit an interactive prompt
        torch.hub.load('snakers4/silero-vad', 'silero_vad', trust_repo=True, onnx=False)
    except Exception: pass


def load_converter(device='cuda'):
    from huggingface_hub import snapshot_download
    from openvoice.api import ToneColorConverter
    ckpt = snapshot_download('myshell-ai/OpenVoiceV2')
    conv = ToneColorConverter(f'{ckpt}/converter/config.json', device=device)
    conv.load_ckpt(f'{ckpt}/converter/checkpoint.pth')
    _prep_env()
    return conv, ckpt


def extract_reference_se(reference_path, converter, device='cuda'):
    """Tone-color embedding of the reference voice (VAD-segmented)."""
    from openvoice import se_extractor
    target_se, _ = se_extractor.get_se(reference_path, converter, vad=True)
    return target_se


def cosine(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    return (torch.dot(a, b) / (a.norm() * b.norm())).item()


def _melo(language, device='cuda'):
    from melo.api import TTS
    return TTS(language=language, device=device)


def clone_accent(text, accent, reference_se, converter, ckpt, out_dir='saved',
                 tts=None, device='cuda'):
    """Synthesize `text` in an English `accent` and transfer the reference tone color."""
    os.makedirs(out_dir, exist_ok=True)
    tts = tts or _melo('EN', device)
    spk = tts.hps.data.spk2id
    src_se = torch.load(f'{ckpt}/base_speakers/ses/en-{accent}.pth').to(device)
    base, out = f'{out_dir}/base_{accent}.wav', f'{out_dir}/clone_{accent}.wav'
    tts.tts_to_file(text, spk[EN_ACCENTS[accent]], base, speed=1.0)
    converter.convert(audio_src_path=base, src_se=src_se, tgt_se=reference_se,
                      output_path=out, message='@MyShell')
    gen_se = converter.extract_se([out])          # no VAD -> robust for short clips
    return out, cosine(reference_se, gen_se)


def clone_cross_lingual(text, language, reference_se, converter, out_dir='saved', device='cuda'):
    """Cross-lingual clone: synthesize in another language, keep the reference tone color.

    language: MeloTTS code, e.g. 'ES','FR','ZH','JP','KR'. Source SE is extracted from
    the base synthesis (works even when OpenVoiceV2 ships no per-language SE file).
    """
    os.makedirs(out_dir, exist_ok=True)
    tts = _melo(language, device)
    spk = tts.hps.data.spk2id
    spk_id = list(spk.values())[0]
    base = f'{out_dir}/base_{language.lower()}.wav'
    out = f'{out_dir}/clone_{language.lower()}.wav'
    tts.tts_to_file(text, spk_id, base, speed=1.0)
    src_se = converter.extract_se([base]).to(device)
    converter.convert(audio_src_path=base, src_se=src_se, tgt_se=reference_se,
                      output_path=out, message='@MyShell')
    return out


def audio_stats(path):
    """Duration, RMS energy, mel spectral centroid (Exercise 4a table)."""
    import soundfile as sf
    import librosa
    wav, sr = sf.read(path, dtype='float32')
    if wav.ndim > 1:
        wav = wav.mean(1)
    dur = len(wav) / sr
    rms = float(np.sqrt(np.mean(wav ** 2)))
    cent = float(librosa.feature.spectral_centroid(y=wav, sr=sr).mean())
    return {'duration_s': round(dur, 2), 'rms': round(rms, 4), 'centroid_hz': round(cent, 1)}
