import subprocess, json, sys, os, torch

NUM_GPUS = torch.cuda.device_count()
GPU_NAME = torch.cuda.get_device_properties(0).name if torch.cuda.is_available() else 'unknown'
print(f"Detected {NUM_GPUS} GPUs ({GPU_NAME})")

def run(cmd):
    print(f"  CMD: {' '.join(cmd[:6])}...")
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        print(f"  ERROR (rc={r.returncode}): {r.stderr[:400]}")
        return None
    for line in r.stdout.split('\n'):
        if line.startswith('RESULTS_JSON:'):
            result = json.loads(line[len('RESULTS_JSON:'):])
            result['gpu_name'] = GPU_NAME
            return result
    print(f"  No RESULTS_JSON. stdout: {r.stdout[:200]}")
    return None

base = {
    'n_samples': 65536,     # 2x larger dataset
    'batch_size': 4096,     # bigger batches to saturate H100 compute
    'lr': 0.01,
    'n_epochs': 5,
}

# ============================================================
# What to benchmark
# ============================================================
# Models sized for H100: base (64M), large (250M), xlarge (730M)
model_sizes = ['base', 'large', 'xlarge']
gpu_counts = [g for g in [2, 4, 8] if g <= NUM_GPUS]
amp_modes = [False, True]

# Build the test matrix: ~50 runs
# All models: FP32 + AMP, GA=1
# Large model only: also GA=4 (to show gradient accumulation effect)
test_configs = []
for msz in model_sizes:
    for use_amp in amp_modes:
        test_configs.append((msz, use_amp, 1))
        # Add GA=4 only for 'large' model
        if msz == 'large':
            test_configs.append((msz, use_amp, 4))

all_results = []
port_counter = 29500
total_runs = len(test_configs) * (1 + len(gpu_counts) * 3)
run_num = 0

print(f"\nBenchmark plan: {len(test_configs)} configs × (1 single + {len(gpu_counts)} gpu_counts × 3 modes)")
print(f"Total estimated runs: ~{total_runs}\n")

for msz, use_amp, ga in test_configs:
    cfg = {**base, 'model_size': msz, 'use_amp': use_amp, 'grad_accum_steps': ga}
    cfg_str = json.dumps(cfg)
    amp_tag = 'AMP' if use_amp else 'FP32'
    ga_tag = f'GA={ga}'

    print(f"\n{'='*60}")
    print(f"Model: {msz} | {amp_tag} | {ga_tag}")
    print(f"{'='*60}")

    # ============================================================
    # Single GPU baseline
    # ============================================================
    run_num += 1
    print(f"\n  [{run_num}/{total_runs}] Single GPU baseline...")
    r = run([sys.executable, 'train_single_gpu.py', cfg_str])
    if r:
        all_results.append(r)
        print(f"    avg_epoch={r['avg_epoch_time']:.4f}s")

    for ng in gpu_counts:
        for mode_idx, (script, mode_name) in enumerate([
            ('train_dp_naive.py', 'DP Naive'),
            ('train_dp_interleaved.py', 'DP Interleaved'),
            ('train_ddp_builtin.py', 'PyTorch DDP'),
        ]):
            port_counter += 1
            run_num += 1
            tr = [sys.executable, '-m', 'torch.distributed.run', '--nproc_per_node', str(ng),
                  '--master_port', str(port_counter)]

            print(f"\n  [{run_num}/{total_runs}] {mode_name}, {ng} GPUs...")
            r = run(tr + [script, cfg_str])
            if r:
                all_results.append(r)
                comm_str = f", comm={r.get('avg_comm_time',0):.4f}s" if 'avg_comm_time' in r else ""
                print(f"    avg_epoch={r['avg_epoch_time']:.4f}s{comm_str}")

# Save with GPU tag in filename
gpu_tag = GPU_NAME.replace(' ', '_').replace('/', '_')
filename = f'benchmark_results_{gpu_tag}.json'
with open(filename, 'w') as f:
    json.dump(all_results, f, indent=2)
with open('benchmark_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n\nDone! {len(all_results)} results saved to {filename}")
