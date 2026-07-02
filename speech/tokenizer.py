"""Part 1 / Exercise 1 — character-level SpeechTokenizer for TTS.

Handles text normalization, special tokens (PAD/BOS/EOS), and accent tags
([EN-US] etc.) which are treated as single tokens (like [CLS] in NLP).
Lifted from the A6 notebook Part 1.
"""
import re


class SpeechTokenizer:
    ACCENTS = ['[EN-US]', '[EN-BR]', '[EN-INDIA]', '[EN-AU]', '[EN-DEFAULT]']

    def __init__(self):
        chars = " !',-.?abcdefghijklmnopqrstuvwxyz"
        self.vocab = {c: i + 3 for i, c in enumerate(chars)}
        self.vocab['<PAD>'] = 0
        self.vocab['<BOS>'] = 1
        self.vocab['<EOS>'] = 2
        for a in self.ACCENTS:
            self.vocab[a] = len(self.vocab)
        self.inv_vocab = {v: k for k, v in self.vocab.items()}

    def normalize(self, text):
        """Lowercase + expand abbreviations/numbers so TTS gets pronounceable text."""
        text = text.lower()
        text = re.sub(r'dr\.', 'doctor', text)
        text = re.sub(r'mr\.', 'mister', text)
        text = re.sub(r'(\d+)', lambda m: self._num_to_words(int(m.group())), text)
        text = re.sub(r"[^a-z !',\-.?\[\]]", '', text)
        return text.strip()

    def _num_to_words(self, n):
        words = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
                 6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten'}
        return words.get(n, str(n))

    def encode(self, text, add_special=True):
        """Tokenize text; accent tags stay single tokens (not split char-by-char)."""
        tag_pattern = '|'.join(re.escape(a) for a in self.ACCENTS)
        parts = re.split(f'({tag_pattern})', text)
        tokens = [self.vocab['<BOS>']] if add_special else []
        for part in parts:
            if part in self.ACCENTS:
                tokens.append(self.vocab[part])
            else:
                for ch in self.normalize(part):
                    if ch in self.vocab:
                        tokens.append(self.vocab[ch])
        if add_special:
            tokens.append(self.vocab['<EOS>'])
        return tokens

    def decode(self, ids):
        skip = (self.vocab['<PAD>'], self.vocab['<BOS>'], self.vocab['<EOS>'])
        return ''.join(self.inv_vocab.get(i, '?') for i in ids if i not in skip)

    def __len__(self):
        return len(self.vocab)


def tokenization_table(sentences):
    """Exercise 1a: return per-sentence (char tokens, tokens+BOS/EOS, accent id)."""
    tok = SpeechTokenizer()
    rows = []
    for s in sentences:
        full = tok.encode(s, add_special=True)
        no_special = tok.encode(s, add_special=False)
        accent = next((a for a in tok.ACCENTS if a in s), None)
        n_accent = 1 if accent else 0
        rows.append({
            'sentence': s,
            'char_tokens': len(no_special) - n_accent,
            'tokens_with_special': len(full),
            'accent_token_id': tok.vocab[accent] if accent else None,
        })
    return tok, rows
