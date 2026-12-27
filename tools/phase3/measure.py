"""RSS and VRAM of this process tree only, including Blender and inference children."""

import sys, time, subprocess, psutil, json, pynvml as nv
from pathlib import Path

out = Path('reports/phase3')
nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(0)
t = time.monotonic()
with (out / (sys.argv[1] + '.log')).open('wb') as log:
    p = subprocess.Popen(sys.argv[2:], stdout=log, stderr=subprocess.STDOUT)
    proc = psutil.Process(p.pid)
    rss = gpu = 0
    while p.poll() is None:
        try:
            allprocs = [proc] + proc.children(recursive=True)
            rss = max(rss, sum(x.memory_info().rss for x in allprocs))
            gpu = max(
                gpu,
                sum(
                    x.usedGpuMemory
                    for x in nv.nvmlDeviceGetComputeRunningProcesses(handle)
                    if x.pid in [s.pid for s in allprocs]
                ),
            )
        except psutil.Error:
            pass
        time.sleep(0.08)
    m = dict(
        seconds=time.monotonic() - t, rssMiB=rss / 2**20, vramMiB=gpu / 2**20, exit=p.returncode
    )
    print(sys.argv[1], m, flush=True)
    (out / (sys.argv[1] + '.metrics.json')).write_text(json.dumps(m))
    sys.exit(p.returncode)
