import torch.nn as nn
import torch
import math
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        # Key, Query, Value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)

        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)

        # Regularization
        self.n_embd = config.n_embd
        self.n_head = config.n_head

        # Not really a bias, more of a mask, but following the OpenAI naming
        self.register_buffer("bias", torch.tril(
            torch.ones(config.block_size, config.block_size))
            .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x):
        # Batch size, sequence length and embedding dimensionality(n_embd)
        # Batch size is the number of inputs we feed to the network at once
        # For example, the input text is: "I am John, and", the sequence length is 5 
        B, T, C = x.size()

        qkv = self.c_attn(x)
        k, q, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Attention(Materializes the large (T, T) matrix for all the queries and keys)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        att = F.softmax(att, dim=-1)

        # (B, nh, T, T) X (B, nh, T, hs) --> (B, nh, T, hs)
        y = att @ v

        # Reassemble all the head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        y = self.c_proj(y)

        return y
