from dataclasses import dataclass

@dataclass
class GPT2Config:
    block_size: int = 1024
    vocab_size: int = 50257 # number of tokens: 50000 BPE merges + 256 bytes tokens + 1 <|endoftext|>token
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768