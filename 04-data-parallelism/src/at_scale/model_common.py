"""
Shared model definition and dataset - used by all training scripts.

Model sizes are designed to stress H100/A100 GPUs:
  - base:   ~64M params  - minimum viable for multi-GPU benefit
  - large:  ~250M params - clear scaling benefits
  - xlarge: ~730M params - approaches billion-scale, strong scaling

Deeper + wider = more compute per step = more room for parallelism to help.
"""
import torch
import torch.nn as nn

def build_model(size='large'):
    configs = {
        'base':   [784, 4096, 4096, 4096, 4096, 2048, 1024, 10],              # ~64M params
        'large':  [784, 8192, 8192, 8192, 8192, 4096, 2048, 10],              # ~250M params
        'xlarge': [784, 16384, 16384, 16384, 8192, 4096, 2048, 10],           # ~730M params
    }
    sizes = configs[size]
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
    model = nn.Sequential(*layers)
    n_params = sum(p.numel() for p in model.parameters())
    return model, n_params

def make_dataset(n_samples=65536, n_features=784, n_classes=10):
    """Larger dataset to increase compute per epoch."""
    torch.manual_seed(42)
    X = torch.randn(n_samples, n_features)
    y = torch.randint(0, n_classes, (n_samples,))
    return X, y

print("model_common.py loaded OK")
for sz in ['base', 'large', 'xlarge']:
    _, n = build_model(sz)
    print(f"  {sz:8s}: {n:>12,} params")
