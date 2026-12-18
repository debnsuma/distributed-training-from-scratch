import subprocess, json, sys, os, torch

NUM_GPUS = torch.cuda.device_count()
print(f"Detected {NUM_GPUS} GPUs")

def run(cmd):
    print(f"  CMD: {' '.join(cmd[:6])}...")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print(f"  ERROR (rc={r.returncode}): {r.stderr[:300]}")
        return None
    for line in r.stdout.split('\n'):
        if line.startswith('RESULTS_JSON:'):
            return json.loads(line[len('RESULTS_JSON:'):])
    print(f"  No RESULTS_JSON. stdout: {r.stdout[:200]}")
    return None

base = {
    'n_samples': 32768,
    'batch_size': 1024,
    'lr': 0.01,
    'n_epochs': 5,
}

model_sizes = ['small', 'medium', 'large']
if NUM_GPUS >= 4:
    model_sizes.append('xlarge')   # only run XL if we have 4 GPUs

gpu_counts = [g for g in [2, 4] if g <= NUM_GPUS]
all_results = []

for msz in model_sizes:
    cfg = {**base, 'model_size': msz}
    cfg_str = json.dumps(cfg)
    print(f"\n{'='*60}")
    print(f"Model: {msz}")
    print(f"{'='*60}")

    # ============================================================
    # Single GPU baseline
    # ============================================================
    print(f"\n  [1] Single GPU baseline...")
    r = run([sys.executable, 'train_single_gpu.py', cfg_str])
    if r: all_results.append(r); print(f"    avg_epoch={r['avg_epoch_time']:.4f}s")

    for ng in gpu_counts:
        tr = [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', str(ng), '--master_port',
              str(29500 + len(all_results))]

        # ============================================================
        # Naive DP
        # ============================================================
        print(f"\n  [2] DP Naive, {ng} GPUs...")
        r = run(tr + ['train_dp_naive.py', cfg_str])
        if r: all_results.append(r); print(f"    avg_epoch={r['avg_epoch_time']:.4f}s, comm={r.get('avg_comm_time',0):.4f}s")

        # ============================================================
        # Interleaved DP
        # ============================================================
        print(f"\n  [3] DP Interleaved, {ng} GPUs...")
        r = run(tr + ['train_dp_interleaved.py', cfg_str])
        if r: all_results.append(r); print(f"    avg_epoch={r['avg_epoch_time']:.4f}s")

        # ============================================================
        # PyTorch DDP
        # ============================================================
        print(f"\n  [4] PyTorch DDP, {ng} GPUs...")
        r = run(tr + ['train_ddp_builtin.py', cfg_str])
        if r: all_results.append(r); print(f"    avg_epoch={r['avg_epoch_time']:.4f}s")

with open('benchmark_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"\n\nDone! {len(all_results)} results saved.")
