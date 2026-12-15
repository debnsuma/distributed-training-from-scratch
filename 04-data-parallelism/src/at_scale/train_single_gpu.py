"""
SINGLE GPU BASELINE - with AMP + gradient accumulation support.
"""
import torch, torch.nn as nn, time, json, sys, os
from model_common import build_model, make_dataset

def main():
    config = json.loads(sys.argv[1])
    device = torch.device('cuda:0')
    use_amp = config.get('use_amp', False)
    grad_accum_steps = config.get('grad_accum_steps', 1)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model, n_params = build_model(config['model_size'])
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))

    X, y = make_dataset(config['n_samples'])
    X, y = X.to(device), y.to(device)
    bs = config['batch_size']

    # Warmup
    for _ in range(3):
        idx = torch.randint(0, len(X), (bs,))
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            out = model(X[idx])
            loss_fn(out, y[idx]).backward()
        optimizer.zero_grad()
    torch.cuda.synchronize()

    epoch_times, losses = [], []
    for epoch in range(config['n_epochs']):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        epoch_loss, nb = 0.0, 0
        optimizer.zero_grad()

        # Build list of batches
        batch_starts = list(range(0, len(X), bs))

        for step_idx, start in enumerate(batch_starts):
            xb = X[start:start+bs]
            yb = y[start:start+bs]

            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                out = model(xb)
                loss = loss_fn(out, yb) / grad_accum_steps

            scaler.scale(loss).backward()
            epoch_loss += loss.item() * grad_accum_steps
            nb += 1

            # Step every grad_accum_steps or at end of epoch
            if (step_idx + 1) % grad_accum_steps == 0 or (step_idx + 1) == len(batch_starts):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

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
        'use_amp': use_amp, 'grad_accum_steps': grad_accum_steps,
        'epoch_times': epoch_times, 'losses': losses,
        'final_accuracy': acc,
        'avg_epoch_time': sum(epoch_times) / len(epoch_times),
        'total_time': sum(epoch_times),
        'comm_time': 0.0,
    }))

if __name__ == '__main__':
    main()
