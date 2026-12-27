"""Host NVML sees PIDs outside the sandbox. Never manage unrelated processes."""

from pathlib import Path
import psutil, time, json, sys
import pynvml as nv

nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(0)
start = time.monotonic()
stats = {}
while time.monotonic() - start < 1800:
    active = set()
    for proc in nv.nvmlDeviceGetComputeRunningProcesses(handle):
        try:
            child = psutil.Process(proc.pid)
            args = child.cmdline()
            if 'studio.texture_infer' not in args or not child.cwd().startswith(str(Path.cwd())):
                continue
            key = str(proc.pid)
            active.add(key)
            m = stats.setdefault(
                key,
                dict(
                    nvmlMiB=0,
                    rssMiB=0,
                    systemAvailableMiB=2**20,
                    serverMiB=0,
                    tid=Path(args[-3]).name,
                    start=child.create_time(),
                ),
            )
            m['nvmlMiB'] = max(m['nvmlMiB'], proc.usedGpuMemory / 2**20)
            m['rssMiB'] = max(m['rssMiB'], child.memory_info().rss / 2**20)
            m['serverMiB'] = max(m['serverMiB'], child.parent().memory_info().rss / 2**20)
            m['systemAvailableMiB'] = min(
                m['systemAvailableMiB'], psutil.virtual_memory().available / 2**20
            )
            m['seconds'] = round(time.time() - m['start'], 2)
        except psutil.Error:
            pass
    if stats:
        Path(sys.argv[1]).write_text(json.dumps(stats, indent=2))
        if not active and not any(psutil.pid_exists(int(pid)) for pid in stats):
            break
    time.sleep(0.08)
print(stats)
