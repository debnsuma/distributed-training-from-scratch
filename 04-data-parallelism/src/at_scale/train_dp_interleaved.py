"""
DATA-PARALLEL: INTERLEAVED (Non-blocking AllReduce during backward)
With AMP + gradient accumulation + fixed global loss averaging.

Gradient hooks fire async AllReduce per-layer ONLY on the accumulation
step (when we actually need to sync). During accumulation micro-steps,
hooks are disabled so gradients accumulate locally.
"""
import torch, torch.nn as nn, torch.distributed as dist
import time, json, sys, os
from model_common import build_model, make_dataset

class InterleavedDP:
    def __init__(self, model, world_size):
        self.model = model
        self.world_size = world_size
        self._handles = []
        self._sync_enabled = True  # Toggle for grad accumulation

        for param in self.model.parameters():
            param.register_post_accumulate_grad_hook(self._make_hook(param))

    def _make_hook(self, param):
        def hook(p):
            if self._sync_enabled:
                handle = dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True)
                self._handles.append((handle, p))
        return hook

    def finish_allreduce(self):
        for handle, param in self._handles:
            handle.wait()
            param.grad /= self.world_size
        self._handles.clear()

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
    dp = InterleavedDP(model, world_size)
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
        dp.finish_allreduce()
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

            # Only fire AllReduce hooks on the sync step
            dp._sync_enabled = is_sync_step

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
                scaler.unscale_(optimizer)
                dp.finish_allreduce()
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
            'mode': 'dp_interleaved', 'n_gpus': world_size, 'n_params': n_params,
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
