from pathlib import Path
from tokenizers import Tokenizer as BackingTokenizer

DEFAULT_TOKENIZER_PATH = Path(__file__).parent /"assets" /"tokenizer.json"

class Tokenizer:
    PAD = 0
    UNK = 1
    BOS = 2
    EOS = 3
    SEP = 4
    AR = 5
    EN = 6
    SYS = 7
    USER = 8
    ASST = 9
    
    _SPECIAL_TOKENS = {  # noqa: RUF012
        "[PAD]": PAD, "[UNK]": UNK, "[BOS]": BOS, "[EOS]": EOS, "[SEP]": SEP,
        "[AR]": AR, "[EN]": EN, "[SYS]": SYS, "[USER]": USER, "[ASST]": ASST,
    }
    
    def __init__(self, backing_tokenizer : BackingTokenizer):
        self._tokenizer = backing_tokenizer
    
    
    @classmethod
    def from_file(cls, path : Path = DEFAULT_TOKENIZER_PATH):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Tokenizer file not found at {path}")
        return cls(BackingTokenizer.from_file(str(path)))
    
    def normalize(self, text : str) -> str:
        return self._tokenizer.normalizer.normalize_str(text)
    
    def encode(self, text : str , add_special_tokens : bool = False) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids
    
    def encode_batch(self, texts : list[str], add_special_tokens : bool = False) -> list[list[int]]:
        encodings = self._tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)
        return [encoding.ids for encoding in encodings]
    
    def tokenize(self, text : str , add_special_tokens : bool = False) -> list[str]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).tokens
    
    def decode(self, token_ids : list[int]) -> str:
        return self._tokenizer.decode(token_ids)
    
    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()