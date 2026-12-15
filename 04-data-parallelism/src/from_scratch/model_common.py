"""
Shared model definition and dataset - used by all training scripts.

A deep MLP, sized for GPUs.
The model is deliberately deep (many layers) so that interleaved
AllReduce has many opportunities to overlap with backward computation.
"""
import torch
import torch.nn as nn

def build_model(size='medium'):
    """
    Build a deep MLP.
    Deeper models benefit more from interleaved AllReduce because there are
    more layers whose gradient computation can overlap with communication.
    """
    configs = {
        'small': [784, 1024, 512, 256, 10],                              # ~1.2M params
        'medium': [784, 2048, 2048, 1024, 512, 10],                      # ~7.2M params
        'large': [784, 4096, 4096, 2048, 2048, 1024, 512, 10],           # ~35M params
        'xlarge': [784, 4096, 4096, 4096, 2048, 2048, 1024, 512, 10],    # ~52M params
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

def make_dataset(n_samples=32768, n_features=784, n_classes=10):
    """
    Synthetic MNIST-shaped dataset. Large enough to saturate GPU.
    All ranks generate the same data (same seed) then each takes its shard.
    """
    torch.manual_seed(42)
    X = torch.randn(n_samples, n_features)
    y = torch.randint(0, n_classes, (n_samples,))
    return X, y

def count_params(model):
    return sum(p.numel() for p in model.parameters())

print("model_common.py loaded OK")
for sz in ['small', 'medium', 'large', 'xlarge']:
    _, n = build_model(sz)
    print(f"  {sz:8s}: {n:>12,} params")
