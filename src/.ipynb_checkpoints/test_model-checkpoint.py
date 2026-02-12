from GPT2 import GPT2
from config import GPT2Config
import torch.nn.functional as F
import torch
import time
num_retuen_sequence = 5
max_length = 30

# model = GPT2.from_pretrained('gpt2-medium')
model = GPT2(GPT2Config)
device = 'mps'

model.eval()
model.to(device)

start = time.perf_counter()


import tiktoken
enc = tiktoken.get_encoding('gpt2')
tokens = enc.encode("Hello, I'm not a language model,")
tokens = torch.tensor(tokens, dtype=torch.long)
tokens = tokens.unsqueeze(0).repeat(num_retuen_sequence, 1)
x = tokens.to(device)


torch.manual_seed(42)
while x.size(1) < max_length:
    with torch.no_grad():
        logits = model(x)
        logits = logits[:, -1, :]
        probs = F.softmax(logits, dim=-1)
        topk_probs, topk_indices = torch.topk(probs, 50, dim=-1)
        ix = torch.multinomial(topk_probs, 1)
        xcol = torch.gather(topk_indices, -1, ix)
        x = torch.cat((x, xcol), dim=-1)


for i in range(num_retuen_sequence):
    tokens = x[i, :max_length].tolist()
    decoded = enc.decode(tokens)
    print(">", decoded)

end = time.perf_counter()
print(f"Elapsed time: {end - start:.6f} seconds")