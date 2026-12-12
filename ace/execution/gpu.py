"""Resource limits for the GPU used by this run."""

import json
import os
from pathlib import Path
import subprocess
import sys


def host_limits():
    import psutil

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    memory = psutil.virtual_memory()
    limits = [memory.total]
    for name in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(name).read_text().strip()
            if value.isdigit() and int(value) > 0:
                limits.append(int(value))
        except OSError:
            pass
    return dict(cpu_count=cpus, ram_bytes=min(limits), available_ram_bytes=memory.available)


def probe():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA device visible")
    with torch.cuda.device(0):
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info(0)
        device = dict(
            name=props.name,
            total_memory_bytes=int(total),
            free_memory_bytes=int(free),
            bf16_supported=bool(torch.cuda.is_bf16_supported()),
        )
    return dict(selected_device=device, execution_device="cuda:0", **host_limits())


def detect_hardware(timeout=120):
    result = subprocess.run(
        [sys.executable, "-m", "ace.execution.gpu", "--probe"],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    )
    return json.loads(result.stdout)


if __name__ == "__main__":
    print(json.dumps(probe()))
