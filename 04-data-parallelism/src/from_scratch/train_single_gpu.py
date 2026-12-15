"""
SINGLE GPU BASELINE
====================
Standard training loop on 1 GPU. No communication.
This is the baseline that all parallel methods are compared against.
"""
import torch, torch.nn as nn, time, json, sys, os
from model_common import build_model, make_dataset

def main():
    config = json.loads(sys.argv[1])
    device = torch.device('cuda:0')

    model, n_params = build_model(config['model_size'])
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    loss_fn = nn.CrossEntropyLoss()

    X, y = make_dataset(config['n_samples'])
    X, y = X.to(device), y.to(device)
    bs = config['batch_size']

    # Warmup
    for _ in range(3):
        idx = torch.randint(0, len(X), (bs,))
        out = model(X[idx])
        loss_fn(out, y[idx]).backward()
        optimizer.zero_grad()
    torch.cuda.synchronize()

    epoch_times, losses = [], []
    for epoch in range(config['n_epochs']):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        epoch_loss, nb = 0.0, 0

        for start in range(0, len(X), bs):
            xb = X[start:start+bs]
            yb = y[start:start+bs]
            optimizer.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item(); nb += 1

        torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - t0)
        losses.append(epoch_loss / nb)

    # Accuracy
    model.eval()
    with torch.no_grad():
        correct = 0
        for start in range(0, len(X), bs):
            out = model(X[start:start+bs])
            correct += (out.argmax(1) == y[start:start+bs]).sum().item()
    acc = correct / len(X)

    print('RESULTS_JSON:' + json.dumps({
        'mode': 'single_gpu', 'n_gpus': 1, 'n_params': n_params,
        'model_size': config['model_size'],
        'epoch_times': epoch_times, 'losses': losses,
        'final_accuracy': acc,
        'avg_epoch_time': sum(epoch_times) / len(epoch_times),
        'total_time': sum(epoch_times),
        'comm_time': 0.0,
    }))

if __name__ == '__main__':
    main()
