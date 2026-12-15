"""
Profile one training step for each DP mode.
Exports Chrome traces to ./profiles/
"""
import torch, torch.nn as nn, torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile, ProfilerActivity, schedule, tensorboard_trace_handler
import json, sys, os
from model_common import build_model, make_dataset

def main():
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f'cuda:{rank}')
    torch.cuda.set_device(device)

    config = json.loads(sys.argv[1])
    mode = config['mode']
    use_amp = config.get('use_amp', False)
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    os.makedirs('profiles', exist_ok=True)

    torch.manual_seed(42)
    model, _ = build_model(config.get('model_size', 'large'))
    model = model.to(device)

    # Setup based on mode
    handles_list = []
    if mode == 'ddp_builtin':
        model = DDP(model, device_ids=[rank])
    elif mode == 'dp_interleaved':
        # Register interleaved hooks
        for param in model.parameters():
            def make_hook(p):
                def hook(p_inner):
                    h = dist.all_reduce(p_inner.grad, op=dist.ReduceOp.SUM, async_op=True)
                    handles_list.append((h, p_inner))
                return hook
            param.register_post_accumulate_grad_hook(make_hook(param))

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    X_all, y_all = make_dataset(8192)
    X_all, y_all = X_all.to(device), y_all.to(device)
    bs = 1024

    # Warmup
    for _ in range(5):
        chunk = bs // world_size
        idx = torch.randint(0, len(X_all), (chunk,))
        with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
            out = model(X_all[idx])
            loss_fn(out, y_all[idx]).backward()
        if mode == 'dp_interleaved':
            for h, p in handles_list:
                h.wait()
                p.grad /= world_size
            handles_list.clear()
        optimizer.zero_grad()
    torch.cuda.synchronize()
    dist.barrier()

    amp_tag = 'amp' if use_amp else 'fp32'
    trace_name = f'profiles/trace_{mode}_{world_size}gpu_{amp_tag}'

    # Profile: 2 warmup steps, 3 active steps
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=0, warmup=2, active=3, repeat=1),
        on_trace_ready=lambda p: p.export_chrome_trace(f'{trace_name}_rank{rank}.json'),
        record_shapes=True,
        with_stack=True,
    ) as prof:
        for step in range(5):
            xb = X_all[:bs]
            yb = y_all[:bs]
            chunk = len(xb) // world_size
            x_local = xb[rank*chunk:(rank+1)*chunk]
            y_local = yb[rank*chunk:(rank+1)*chunk]

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp, dtype=amp_dtype):
                out = model(x_local)
                loss = loss_fn(out, y_local)

            loss.backward()

            if mode == 'dp_naive':
                for param in (model.module.parameters() if hasattr(model, 'module') else model.parameters()):
                    if param.grad is not None:
                        dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
                        param.grad /= world_size
            elif mode == 'dp_interleaved':
                for h, p in handles_list:
                    h.wait()
                    p.grad /= world_size
                handles_list.clear()
            # DDP handles AllReduce automatically

            optimizer.step()
            torch.cuda.synchronize()
            prof.step()

    if rank == 0:
        print(f'TRACE_SAVED:{trace_name}_rank0.json')

    dist.destroy_process_group()

if __name__ == '__main__':
    main()
