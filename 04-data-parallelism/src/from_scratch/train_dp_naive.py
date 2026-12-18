"""
DATA-PARALLEL: NAIVE (NON-INTERLEAVED)
=======================================
Each GPU gets a shard of the batch.
Full forward pass → Full backward pass → THEN AllReduce ALL gradients.

Communication and computation are COMPLETELY SEPARATE PHASES:
  [=== FWD ===][=== BWD ===][=== AllReduce ALL grads (GPU idle) ===][Update]

The straightforward approach:
  'This is suboptimal since it divides our training into two stages.
   During the first stage (forward & backward pass) we're waiting for the
   processors to finish computing, while our network is doing nothing.
   During the second stage (AllReduce) our network is communicating as
   fast as possible, while the processors are twiddling their fans.'
"""
import torch, torch.nn as nn, torch.distributed as dist
import time, json, sys, os
from model_common import build_model, make_dataset

def main():
    # ============================================================
    # Setup distributed
    # ============================================================
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)

    config = json.loads(sys.argv[1])

    # All ranks build SAME model (same seed), then put on their own GPU
    torch.manual_seed(42)
    model, n_params = build_model(config['model_size'])
    model = model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    loss_fn = nn.CrossEntropyLoss()

    # Each rank loads full dataset, then takes its shard per batch
    X_all, y_all = make_dataset(config['n_samples'])
    X_all, y_all = X_all.to(device), y_all.to(device)
    bs = config['batch_size']

    # Warmup
    for _ in range(3):
        idx = torch.randint(0, len(X_all), (bs // world_size,))
        out = model(X_all[idx])
        loss_fn(out, y_all[idx]).backward()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    dist.barrier()

    epoch_times, losses, comm_times = [], [], []
    for epoch in range(config['n_epochs']):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        epoch_loss, nb, epoch_comm = 0.0, 0, 0.0

        for start in range(0, len(X_all), bs):
            xb = X_all[start:start+bs]
            yb = y_all[start:start+bs]

            # Shard the batch across GPUs
            chunk = len(xb) // world_size
            s = rank * chunk
            e = s + chunk if rank < world_size - 1 else len(xb)
            x_local, y_local = xb[s:e], yb[s:e]

            # ============================================================
            # COMPUTATION PHASE: full forward + backward
            # ============================================================
            optimizer.zero_grad()
            out = model(x_local)
            loss = loss_fn(out, y_local)
            loss.backward()   # ALL gradients computed

            # ============================================================
            # COMMUNICATION PHASE: AllReduce ALL gradients (BLOCKING)
            # ============================================================
            torch.cuda.synchronize()
            tc0 = time.perf_counter()

            for param in model.parameters():
                if param.grad is not None:
                    dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                    param.grad /= world_size

            torch.cuda.synchronize()
            epoch_comm += time.perf_counter() - tc0

            # ============================================================
            # WEIGHT UPDATE
            # ============================================================
            optimizer.step()
            epoch_loss += loss.item(); nb += 1

        torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - t0)
        losses.append(epoch_loss / max(nb, 1))
        comm_times.append(epoch_comm)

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
            'mode': 'dp_naive', 'n_gpus': world_size, 'n_params': n_params,
            'model_size': config['model_size'],
            'epoch_times': epoch_times, 'losses': losses,
            'comm_times': comm_times,
            'final_accuracy': acc,
            'avg_epoch_time': sum(epoch_times) / len(epoch_times),
            'avg_comm_time': sum(comm_times) / len(comm_times),
            'total_time': sum(epoch_times),
            'comm_time': sum(comm_times),
        }))

    dist.destroy_process_group()

if __name__ == '__main__':
    main()
