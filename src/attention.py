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
        # Batch size, sequence length, and embedding dimensionality(n_embd)
        # Batch size is the number of inputs we feed to the network at once
        # For example, the input text is: "I am John, and", the sequence length is 5 
        B, T, C = x.size()

        # x * W
        # x: B X T X C
        # W: C X (3*C)
        # qkv: B X T X (3*C)
        qkv = self.c_attn(x)
        # Split the third dimension of qkv to three parts, each has n_emb
        # q, k, v: B X T X C
        k, q, v = qkv.split(self.n_embd, dim=2)

        # Split each of k, q, v to n_head and then transpose the second and third dimension
        # k, q, v: B X nh X T X (C/nh)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Attention map(Materializes the large (T, T) matrix for all the queries and keys)
        # q: B X nh X T X (C/nh)
        # k.transpose(-2, -1): B X nh X (C/nh) X T
        # att: B X nh X T X T
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        
        # “Same mask for every batch, every head.”
        # Broadcasting of torch, each head of each batch has the same bias for masking
        # Mask the upper triangle of the matrix to -inf
        att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
        
        att = F.softmax(att, dim=-1)

        # (B, nh, T, T) X (B, nh, T, (C/nh)) --> (B, nh, T, (C/nh))
        y = att @ v

        # Reassemble all the head outputs side by side
        # y.transpose(1, 2) -> B X T X nh X (C/nh)
        # contiguous to actually copy it in the memory
        # view(B, T, C) concatinate the last two dimensions, means combining all the heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)


        # y * W
        # y: B X T X C
        # W: C X C
        # y: B X T X C
        # 1. Mix information across heads
        # 2. Restore representational flexibility
        # 3. Increase expressiveness
        y = self.c_proj(y)

        return y
