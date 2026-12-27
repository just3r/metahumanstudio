"""Sample only the test process tree. Start before launching workers."""

import json
import sys
import time
from pathlib import Path
import psutil
import pynvml as nv

nv.nvmlInit()
gpu = nv.nvmlDeviceGetHandleByIndex(0)
while not Path('monitor.stop').exists():
    start = time.time()
    counters = dict(x.split() for x in Path('/proc/vmstat').read_text().splitlines())
    ram = psutil.virtual_memory()
    sample = dict(
        t=start,
        available=ram.available,
        swap_free=psutil.swap_memory().free,
        pressure=Path('/proc/pressure/memory').read_text().splitlines(),
        vram=nv.nvmlDeviceGetMemoryInfo(gpu).used,
        util=nv.nvmlDeviceGetUtilizationRates(gpu).gpu,
        vm={k: int(counters[k]) for k in ['pswpin', 'pswpout', 'oom_kill', 'pgmajfault']},
        processes=[],
    )
    used = {p.pid: p.usedGpuMemory for p in nv.nvmlDeviceGetComputeRunningProcesses(gpu)}
    for pidfile in sys.argv[1:]:
        try:
            root = psutil.Process(int(Path(pidfile).read_text()))
            children = root.children(recursive=True)
        except (ValueError, OSError, psutil.Error):
            continue
        for p in children:
            try:
                cmd = p.cmdline()
                if not cmd or 'bwrap' in cmd[0]:
                    continue
                name = cmd[cmd.index('-m') + 1] if '-m' in cmd else Path(cmd[0]).name
                mem = p.memory_full_info()
                sample['processes'].append((p.pid, name, mem.rss, mem.pss, used.get(p.pid, 0)))
            except (psutil.Error, IndexError):
                continue
    print(json.dumps(sample), flush=True)
    time.sleep(max(0.1, 1 + start - time.time()))
