"""A deliberately boring character-level tokenizer.

Real LLMs use BPE tokenizers with ~100k-200k tokens. Here every printable ASCII
character (plus newline) is one token, so the vocabulary has 96 entries. That
keeps the focus on *serving* the model, not on tokenization.
"""

VOCAB: list[str] = ["\n"] + [chr(i) for i in range(32, 127)]
VOCAB_SIZE = len(VOCAB)  # 96
STOI = {ch: i for i, ch in enumerate(VOCAB)}
UNK_ID = STOI["?"]
NEWLINE_ID = STOI["\n"]


def encode(text: str) -> list[int]:
    """Text -> token ids. Unknown characters become '?'."""
    return [STOI.get(ch, UNK_ID) for ch in text]


def decode(ids: list[int]) -> str:
    """Token ids -> text."""
    return "".join(VOCAB[i] for i in ids)
