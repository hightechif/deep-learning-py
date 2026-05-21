class CharTokenizer:
    def __init__(self, text: str) -> None:
        self.vocab = sorted(list(set(text)))
        self.vocab_size = len(self.vocab)
        self.char_to_idx = {char: idx for idx, char in enumerate(self.vocab)}
        self.idx_to_char = {idx: char for idx, char in enumerate(self.vocab)}
        
    def encode(self, text: str) -> list[int]:
        # Handle unknown characters by mapping them to 0 or ignoring,
        # but for simplicity we assume characters are in vocabulary
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]
        
    def decode(self, ids: list[int]) -> str:
        return "".join([self.idx_to_char[i] for i in ids if i in self.idx_to_char])
