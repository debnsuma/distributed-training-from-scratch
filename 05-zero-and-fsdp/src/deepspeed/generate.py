"""Continue a counting sequence, before training and after. usage: generate.py trained"""
import sys

import pandas as pd
import torch
from gpt import GPT, VOCAB

GIVEN, WANTED = 8, 12                           # tokens in the prompt, tokens to generate
STARTS = (100, 4000, VOCAB - 14)                # the last one has to wrap around to 0


@torch.no_grad()
def continue_from(model, start):
    tokens = ((start + torch.arange(GIVEN)) % VOCAB).cuda()[None]
    for _ in range(WANTED):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            nxt = model.logits(tokens)[0, -1].argmax()
        tokens = torch.cat([tokens, nxt.view(1, 1)], dim=1)
    return tokens[0, GIVEN:].tolist()


torch.manual_seed(0)
model = GPT().cuda().eval()                     # the same random weights training started from
before = [continue_from(model, s) for s in STARTS]

model.load_state_dict(torch.load(f"{sys.argv[1]}/model.pt", map_location="cuda"))
after = [continue_from(model, s) for s in STARTS]

rows = []
for start, b, a in zip(STARTS, before, after):
    truth = [(start + GIVEN + i) % VOCAB for i in range(WANTED)]
    right = lambda guess: f"{sum(g == t for g, t in zip(guess, truth))} of {WANTED}"
    rows.append({"prompt": f"{start} ... {(start + GIVEN - 1) % VOCAB}",
                 "correct continuation": " ".join(map(str, truth[:5])) + " ...",
                 "before training": " ".join(map(str, b[:5])) + " ...", "right before": right(b),
                 "after training": " ".join(map(str, a[:5])) + " ...", "right after": right(a)})

pd.set_option("display.width", 200)
print(pd.DataFrame(rows).set_index("prompt").T.to_string())
