# A6: Speech Processing

**Student:** Supanut Kompayak | **ID:** st126055

Speech tokenization, mel spectrograms, CTC alignment, a wav2vec 2.0 probe, and voice cloning
(OpenVoice V2) — completing the [`A6-Speech-Processing.ipynb`](A6-Speech-Processing.ipynb) notebook
plus a `run.py`.

## Environment

Parts 1–4 run in a py3.12 venv (cu128 torch/torchaudio/torchcodec). Part 5 (voice cloning) needs a
separate **py3.10** env because OpenVoice/MeloTTS pin old deps — but it runs on the GPU (cu130
supports the RTX 5070). Both are documented in [requirements.txt](requirements.txt). The whole
assignment can also run in the single `openvoice` env (it has the superset of packages).

```bash
# Ex2 — toy CTC
python run.py --model ctc --epochs 300 --train
# Ex3 — wav2vec2 vs raw-mel probe
python run.py --model wav2vec2-probe --dataset speechcommands --classes yes,no,stop,go --train
# Ex4 — voice cloning (needs my_voice.wav)
python run.py --model voice-clone --extract-se --reference my_voice.wav
python run.py --model voice-clone --accent all --text "I got the job!" --generate
python run.py --model voice-clone --language ES --text "Hola, como estas?" --generate --reference my_voice.wav
```

---

## Results

| Task | Method | Result |
|---|---|---|
| Ex1 Tokenization | SpeechTokenizer | char vs token counts (table below) |
| Ex2 CTC | Toy BiLSTM + CTC | **CER → 0%**, below 10% at **step 68** |
| Ex3 wav2vec2 vs mel | Linear probe | **83.3% vs 58.3%** (+25 pts, 4-class) |
| Ex4 Voice cloning | OpenVoice V2 | cosine **0.90–0.93** across 4 accents (own voice) + Spanish cross-lingual |

### Exercise 1 — Speech vs NLP Tokenization

| Sentence | # Char tokens | # Tokens (+BOS/EOS) | Accent tag ID |
|---|---|---|---|
| Hello, how are you? | 19 | 21 | — |
| Dr. Smith prescribed 10 tablets. | 36 | 38 | — |
| [EN-US] I got the job! | 14 | 17 | 36 |
| [EN-BR] I lost my wallet. | 17 | 20 | 37 |
| [EN-INDIA] This is completely unacceptable! | 32 | 35 | 38 |

**(b)** `normalize()` turns `"Dr. Smith"` → `"doctor smith"` and `"10"` → `"ten"`. This is critical
because a TTS model works at the character/phoneme level — it has never seen `"Dr."` as a spoken
form and would try to pronounce "d-r-dot", producing garbage. Normalization maps written text to
its spoken form so the acoustic model only ever sees pronounceable characters.

**(c)** The accent tag `[EN-US]` is one token at the start of the sequence — architecturally
identical to `[CLS]` in BERT. Because every downstream layer attends over the whole sequence, a
single special token at position 0 conditions the entire output: BERT's `[CLS]` aggregates the
sentence, and `[EN-US]` biases every synthesized frame toward that accent. One discrete symbol
steers the global behavior of the model.

### Exercise 2 — CTC

![CTC CER curve](saved/ctc_cer_curve.png)
![CTC greedy decode](saved/ctc_greedy_decode.png)

**(a/b)** Multiple frame alignments collapse to the same word (`h_e_l_l_o`, `hel_l_o` → `hello`);
`ctc_forward_log_prob` gives different probabilities for `HEL` vs `LEH` on the same frames because
CTC sums only over alignments that emit the target *in order* — the per-frame emission
probabilities favor whichever label sequence matches the frames' argmax path.

**(c)** Character Error Rate falls below 10% at **step 68** and reaches 0% (curve above).

**(d)** With `frames_per_char=(1,2)` the model actually converged *faster* (CER<10% by step ~7) on
this clean synthetic task: shorter sequences mean fewer frames per decision and less chance of a
mis-collapse, and the signature peaks are unambiguous. On noisier/real audio the opposite is
usually true — too few frames per character give the network too little evidence to "agree" on a
label before the blank collapses it.

### Exercise 3 — wav2vec 2.0

![wav2vec2 probe + t-SNE](saved/probe_comparison.png)

| Feature | 4-class Acc | 6-class Acc |
|---|---|---|
| Raw mel-spectrogram (mean-pooled) | 58.3% | 45.8% |
| wav2vec2 (frozen, mean-pooled) | **83.3%** | **72.2%** |

**(b)** wav2vec2 beats the raw-mel baseline by **+25 points** — a large gap, comparable in spirit to
the raw-pixels-vs-SSL gap in the A3 lab, showing self-supervised pretraining learns representations
that transfer to a downstream task with only a linear head. **(c)** Adding classes (4→6) drops
accuracy but wav2vec2 stays far above the 16.7% random baseline. **(d)** wav2vec2's contrastive
objective (predict quantized targets) transfers strongly here; whether it beats MAE-style
reconstruction is hard to compare fairly across the very different modalities (audio frames vs image
patches).

### Exercise 4 — Voice Cloning (OpenVoice V2)

Cloned my own 33s reference recording (`my_voice.wav`) into four English accents + Spanish
cross-lingual. Tone-color cosine similarity is between the reference embedding and one re-extracted
from each generated clip.

| Accent | Duration (s) | RMS | Mel centroid (Hz) | cosine(ref, clone) |
|---|---|---|---|---|
| us | 5.35 | 0.065 | 1408 | **0.914** |
| br | 4.54 | 0.091 | 1595 | 0.906 |
| india | 5.18 | 0.051 | 1512 | **0.926** |
| au | 5.11 | 0.102 | 1598 | 0.902 |

Cross-lingual: `saved/clone_es.wav` — Spanish sentence in my voice (5.2s). Audio clips:
`saved/clone_{us,br,india,au,es}.wav`.

![cloned voice across accents](saved/voice_clone_mel_grid.png)

**(b)** The cosine similarities are **high (0.90–0.93) and roughly equal across all four accents** —
exactly the signature of good disentanglement: OpenVoice's tone-color embedding captures speaker
*identity* separately from *accent* and *content*, so the clone keeps sounding like me whether the
base voice is US, British, Indian, or Australian (and even in Spanish). The mel centroids differ per
accent (different spectral shaping) while identity stays constant — identity and style are on
different axes.

---

## Discussion

Understanding speech tokenization and CTC alignment reframes ASR/TTS as fundamentally an
**alignment** problem, not just a mapping one: because audio is continuous and variable-length,
you must decide *where* tokens live (tokenization) and *which frames* correspond to *which symbols*
(CTC's sum over alignments, or an attention model's learned monotonic path). A **tone-color
embedding** is a different kind of object than a text token or a CTC blank: the token and the blank
are *discrete symbols* from a fixed vocabulary that select entries of an embedding table, whereas
the tone-color embedding is a *continuous vector* in a learned speaker space that conditions the
converter's generation — it shapes *how* the voice sounds rather than *what* is said. All three
"condition" the model, but one indexes a table, one marks the absence of emission, and one is a
point in a continuous identity manifold.
