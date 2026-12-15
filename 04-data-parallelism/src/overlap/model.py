"""Shared by naive.py, hooks.py and ddp.py: the model, the data, and the trace exporter."""
import json
import os
import sys
import time

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile, record_function

DEPTH, WIDTH, BATCH = 40, 4096, 64
WARMUP, TIMED = 3, 10
PHASES = ("forward", "backward", "sync", "optimizer")


def setup():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    torch.manual_seed(0)

    layers = []
    for _ in range(DEPTH):
        layers += [nn.Linear(WIDTH, WIDTH, bias=False), nn.ReLU()]

    x = torch.randn(BATCH, WIDTH, device="cuda")
    y = torch.randn(BATCH, WIDTH, device="cuda")
    return nn.Sequential(*layers).cuda(), x, y


def timeline(prof):
    """Phases as the CPU saw them, kernels as the GPU ran them, in milliseconds."""
    rows = []
    for event in prof.events():
        on_gpu = event.device_type == DeviceType.CUDA
        if event.name in PHASES and not on_gpu:
            kind = event.name
        elif not on_gpu or event.is_user_annotation:
            continue
        elif "nccl" in event.name.lower():
            kind = "network"
        else:
            kind = "compute"
        rows.append({"kind": kind, "start": event.time_range.start / 1000,
                     "end": event.time_range.end / 1000})
    return rows


def measure(step, name):
    for _ in range(WARMUP):
        step()

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(TIMED):
        step()
    torch.cuda.synchronize()
    step_ms = 1000 * (time.perf_counter() - start) / TIMED

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        step()

    if dist.get_rank() == 0:
        events = timeline(prof)
        sends = sum(e["kind"] == "network" for e in events)
        with open(f"{name}.json", "w") as f:
            json.dump({"name": name, "step_ms": step_ms, "sends": sends, "events": events}, f)
        print(f"{name}: {step_ms:.1f} ms per step, {sends} all-reduce calls")
    dist.destroy_process_group()
