import torch
from GPT2 import GPT2
from config import GPT2Config
device = 'cpu'

if torch.mps.is_available():
    device = 'mps'
if torch.cuda.is_available():
    device = 'cuda'

import tiktoken
enc = tiktoken.get_encoding('gpt2')

with open('../data/input.txt', 'r') as f:
    text = f.read()
text = text[:1000]
tokens = enc.encode(text)

B, T = 4, 32

buf = torch.tensor(tokens[:B * T + 1])
x = buf[:-1].view(B, T).to(device)
y = buf[1:].view(B, T).to(device)


model = GPT2(GPT2Config)

model.to(device)

logits, loss = model(x, y)

print(loss)

import sys; sys.exit(0)