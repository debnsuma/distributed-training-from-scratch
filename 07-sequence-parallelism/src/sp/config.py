"""The model and the benchmark, in one place. Every script here imports from this file."""

# The model: a GPT with about 120 million parameters.
VOCAB = 8192
DIM, HEADS, FFN, LAYERS = 1024, 16, 4096, 8
DROPOUT = 0.1

# The benchmark: how much text goes through the model in one step.
BATCH, TOKENS, MAX_TOKENS = 8, 512, 2048
STEPS, WARMUP = 20, 5
