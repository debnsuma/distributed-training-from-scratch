"""
PyTorch DDP - with AMP + gradient accumulation + fixed loss.
Uses no_sync() context manager to skip AllReduce during accumulation steps.
"""
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from contextlib import nullcontext
import time, json, sys, os
from model_common import build_model, make_dataset

def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)

    config = json.loads(sys.argv[1])
    use_amp = config.get('use_amp', False)
    grad_accum_steps = config.get('grad_accum_steps', 1)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    torch.manual_seed(42)
    model, n_params = build_model(config['model_size'])
    model = model.to(device)
    model = DDP(model, device_ids=[rank])
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    loss_fn = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda', enabled=(use_amp and amp_dtype == torch.float16))

    X_all, y_all = make_dataset(config['n_samples'])
    X_all, y_all = X_all.to(device), y_all.to(device)
    bs = config['batch_size']

    # Warmup
    for _ in range(3):
        idx = torch.randint(0, len(X_all), (bs // world_size,))
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            out = model(X_all[idx])
            loss_fn(out, y_all[idx]).backward()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    dist.barrier()

    epoch_times, losses = [], []
    for epoch in range(config['n_epochs']):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        epoch_loss, nb = 0.0, 0
        optimizer.zero_grad()

        batch_starts = list(range(0, len(X_all), bs))

        for step_idx, start in enumerate(batch_starts):
            xb = X_all[start:start+bs]
            yb = y_all[start:start+bs]

            chunk = len(xb) // world_size
            s = rank * chunk
            e = s + chunk if rank < world_size - 1 else len(xb)
            x_local, y_local = xb[s:e], yb[s:e]

            is_sync_step = ((step_idx + 1) % grad_accum_steps == 0) or ((step_idx + 1) == len(batch_starts))

            # DDP's no_sync() skips AllReduce during accumulation steps
            sync_context = nullcontext() if is_sync_step else model.no_sync()

            with sync_context:
                with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                    out = model(x_local)
                    loss = loss_fn(out, y_local) / grad_accum_steps
                scaler.scale(loss).backward()

            # ============================================================
            # Fixed global loss logging
            # ============================================================
            loss_val = loss.detach() * grad_accum_steps
            dist.all_reduce(loss_val, op=dist.ReduceOp.SUM)
            epoch_loss += (loss_val.item() / world_size)
            nb += 1

            if is_sync_step:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

        torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - t0)
        losses.append(epoch_loss / max(nb, 1))

    # Accuracy
    model.eval()
    with torch.no_grad():
        correct = 0
        for start in range(0, len(X_all), bs):
            out = model(X_all[start:start+bs])
            correct += (out.argmax(1) == y_all[start:start+bs]).sum().item()
    acc = correct / len(X_all)

    if rank == 0:
        print('RESULTS_JSON:' + json.dumps({
            'mode': 'ddp_builtin', 'n_gpus': world_size, 'n_params': n_params,
            'model_size': config['model_size'],
            'use_amp': use_amp, 'grad_accum_steps': grad_accum_steps,
            'epoch_times': epoch_times, 'losses': losses,
            'final_accuracy': acc,
            'avg_epoch_time': sum(epoch_times) / len(epoch_times),
            'total_time': sum(epoch_times),
        }))

    dist.destroy_process_group()

if __name__ == '__main__':
    main()
