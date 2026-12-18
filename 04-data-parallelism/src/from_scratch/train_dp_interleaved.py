"""
DATA-PARALLEL: INTERLEAVED (Non-blocking AllReduce during backward)
====================================================================
The interleaved approach:
  - Register a gradient hook on each parameter.
  - When a param's gradient is ready, immediately fire async AllReduce.
  - While NCCL transfers that layer's gradients, the GPU is computing
    gradients for the previous layer.
  - Before optimizer.step(), wait for all AllReduces to finish.

Timeline:
  [FWD][BWD_L6 + AllReduce(L6)][BWD_L5 + AllReduce(L5)][...][Wait][Update]
         ^^^^^^ computation + communication overlap ^^^^^^^^^
"""
import torch, torch.nn as nn, torch.distributed as dist
import time, json, sys, os
from model_common import build_model, make_dataset

class InterleavedDP:
    """
    Wraps a model to perform interleaved AllReduce during backward.
    """
    def __init__(self, model, world_size):
        self.model = model
        self.world_size = world_size
        self._handles = []  # async AllReduce handles

        # Register a hook on every parameter:
        for param in self.model.parameters():
            param.register_post_accumulate_grad_hook(self._make_hook(param))

    def _make_hook(self, param):
        def hook(p):
            # Fire non-blocking AllReduce as soon as this gradient is ready
            handle = dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, async_op=True)
            self._handles.append((handle, p))
        return hook

    def finish_allreduce(self):
        """
        Wait for all async AllReduces:
          MPI.Request.Waitall(requests)
        """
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

    torch.manual_seed(42)
    model, n_params = build_model(config['model_size'])
    model = model.to(device)
    dp = InterleavedDP(model, world_size)
    optimizer = torch.optim.SGD(model.parameters(), lr=config['lr'])
    loss_fn = nn.CrossEntropyLoss()

    X_all, y_all = make_dataset(config['n_samples'])
    X_all, y_all = X_all.to(device), y_all.to(device)
    bs = config['batch_size']

    # Warmup
    for _ in range(3):
        idx = torch.randint(0, len(X_all), (bs // world_size,))
        out = model(X_all[idx])
        loss_fn(out, y_all[idx]).backward()
        dp.finish_allreduce()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    dist.barrier()

    epoch_times, losses, comm_times = [], [], []
    for epoch in range(config['n_epochs']):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        epoch_loss, nb = 0.0, 0

        for start in range(0, len(X_all), bs):
            xb = X_all[start:start+bs]
            yb = y_all[start:start+bs]

            chunk = len(xb) // world_size
            s = rank * chunk
            e = s + chunk if rank < world_size - 1 else len(xb)
            x_local, y_local = xb[s:e], yb[s:e]

            optimizer.zero_grad()
            out = model(x_local)
            loss = loss_fn(out, y_local)

            # ============================================================
            # INTERLEAVED: backward fires async AllReduce per layer via hooks
            # ============================================================
            loss.backward()

            # Wait for all async AllReduces to complete
            dp.finish_allreduce()

            optimizer.step()
            epoch_loss += loss.item(); nb += 1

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
            'epoch_times': epoch_times, 'losses': losses,
            'final_accuracy': acc,
            'avg_epoch_time': sum(epoch_times) / len(epoch_times),
            'total_time': sum(epoch_times),
        }))

    dist.destroy_process_group()

if __name__ == '__main__':
    main()
