from pathlib import Path
import pynvml as nv, psutil, time, json, subprocess, sys

nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(0)
start = time.monotonic()
ram = peak = 0
first = last = None
p = subprocess.Popen(['node', 'tests/generate.mjs', *sys.argv[1:]])
while p.poll() is None:
    for proc in nv.nvmlDeviceGetComputeRunningProcesses(handle):
        try:
            child = psutil.Process(proc.pid)
            if 'studio.infer' not in child.cmdline() or not child.cwd().startswith(
                str(Path.cwd() / 'state/jobs')
            ):
                continue
            peak = max(peak, proc.usedGpuMemory / 2**20)
            ram = max(ram, (child.memory_info().rss + child.parent().memory_info().rss) / 2**20)
            last = time.monotonic() - start
            if not first:
                first = last
        except psutil.Error:
            pass
    time.sleep(0.05)
result = dict(nvmlMiB=peak, server_worker_rssMiB=ram, first=first, last=last, result=p.returncode)
print(result)
Path('reports/gpu.json').write_text(json.dumps(result, indent=2))
sys.exit(p.returncode)
