import time, subprocess, psutil, json, pynvml as nv

nv.nvmlInit()
handle = nv.nvmlDeviceGetHandleByIndex(0)
t = time.monotonic()
p = subprocess.Popen(
    ['bash', 'tools/first.sh'], stdout=open('reports/first.log', 'w'), stderr=subprocess.STDOUT
)
proc = psutil.Process(p.pid)
rss = gpu = 0
while p.poll() is None:
    try:
        rss = max(rss, proc.memory_info().rss)
        gpu = max(
            gpu,
            sum(
                x.usedGpuMemory
                for x in nv.nvmlDeviceGetComputeRunningProcesses(handle)
                if x.pid == p.pid
            ),
        )
    except psutil.Error:
        pass
    time.sleep(0.04)
m = dict(seconds=time.monotonic() - t, rssMiB=rss / 2**20, vramMiB=gpu / 2**20, exit=p.returncode)
print(m)
json.dump(m, open('reports/first.json', 'w'))
