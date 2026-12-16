"""Can the computation on one block hide the time it takes to pass the next block along?

For several block sizes, time three things on every rank at once: computing on
a block, exchanging a block with the neighbours, and doing both together.
"""
import cp
import torch
import torch.distributed as dist

BLOCKS = (256, 512, 1024, 2048, 4096, 8192, 16384)
REPEATS = 7

rank, world = cp.join()
left, right = (rank - 1) % world, (rank + 1) % world
cp.shake_hands(left, right)


def median(run):
    run()
    seconds = []
    for _ in range(REPEATS):
        dist.barrier()
        begin = cp.now()
        run()
        seconds.append(cp.now() - begin)
    return 1000 * sorted(seconds)[REPEATS // 2]


rows = []
for block in BLOCKS:
    if not cp.everyone_fits(block, block):
        break
    q, k, v = torch.randn(3, cp.BATCH, cp.HEADS, block, cp.HEAD_DIM, device="cuda")
    holding, arriving = torch.stack([k, v]), torch.empty(2, *k.shape, device="cuda")
    q_pos = torch.arange(block, 2 * block, device="cuda")      # queries after every key: nothing is masked
    k_pos = torch.arange(block, device="cuda")

    def compute():
        cp.absorb(cp.start(q), q, *holding, q_pos, k_pos)

    def exchange():
        sending, receiving = cp.exchange(holding, arriving, left, right)
        sending.wait()
        receiving.wait()

    def together():
        sending, receiving = cp.exchange(holding, arriving, left, right)
        compute()
        sending.wait()
        receiving.wait()

    times = [cp.across_ranks(median(run)) for run in (compute, exchange, together)]
    rows.append({"block": block, "sent_mb": holding.numel() * cp.FLOAT_BYTES / 2**20,
                 "compute_ms": times[0], "exchange_ms": times[1], "together_ms": times[2]})
    if rank == 0:
        print(f"block of {block:>6} tokens: compute {times[0]:8.3f} ms, exchange {times[1]:6.3f} ms, "
              f"both at once {times[2]:8.3f} ms")
    torch.cuda.empty_cache()

cp.report(f"overlap-{world}", {"gpus": world, "rows": rows},
          f"measured {len(rows)} block sizes on {world} GPUs")
