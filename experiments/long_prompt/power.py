"""Power samplers that turn a running device into a cumulative-energy time series.

Every sampler exposes the same interface:
    s.start(); ...; s.stop()
    s.energy(t0, t1) -> {component: joules}   # wall-clock times from time.time()
    s.components     -> list of component names

Backends
- nvml:  NVIDIA GPUs. Polls nvmlDeviceGetTotalEnergyConsumption (mJ since driver
         load), the same counter Zeus / ML.ENERGY use on Volta and newer.
- mac:   Apple Silicon. Streams `sudo powermetrics` (CPU, GPU, ANE power) and
         integrates power x sample interval. Needs a cached sudo ticket
         (run `sudo -v` in the same terminal first).
- none:  No energy, timing only. For testing the harness.
"""
import bisect
import os
import re
import subprocess
import threading
import time


class _Series:
    """Cumulative energy per component at sample timestamps, with interpolation."""

    def __init__(self, components):
        self.components = list(components)
        self.t = []
        self.cum = {c: [] for c in self.components}
        self.lock = threading.Lock()

    def add(self, t, cum_by_comp):
        with self.lock:
            self.t.append(t)
            for c in self.components:
                self.cum[c].append(cum_by_comp[c])

    def at(self, c, t):
        ts, ys = self.t, self.cum[c]
        if not ts:
            return 0.0
        if t <= ts[0]:
            return ys[0]
        if t >= ts[-1]:
            return ys[-1]
        i = bisect.bisect_right(ts, t)
        t0, t1, y0, y1 = ts[i - 1], ts[i], ys[i - 1], ys[i]
        return y0 + (y1 - y0) * (t - t0) / (t1 - t0)

    def energy(self, t0, t1):
        with self.lock:
            return {c: self.at(c, t1) - self.at(c, t0) for c in self.components}


class NullSampler:
    components = []

    def start(self):
        pass

    def stop(self):
        pass

    def energy(self, t0, t1):
        return {}


class NvmlSampler:
    def __init__(self, gpu_indices=None, interval=0.01):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        n = pynvml.nvmlDeviceGetCount()
        self.indices = list(range(n)) if gpu_indices is None else list(gpu_indices)
        self.handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in self.indices]
        self.components = [f"gpu{i}" for i in self.indices]
        self.interval = interval
        self.series = _Series(self.components)
        self._stop = threading.Event()
        self._base = None

    def _read(self):
        return {
            c: self.nvml.nvmlDeviceGetTotalEnergyConsumption(h) / 1000.0
            for c, h in zip(self.components, self.handles)
        }

    def _loop(self):
        while not self._stop.is_set():
            vals = self._read()
            self.series.add(time.time(), {c: vals[c] - self._base[c] for c in self.components})
            time.sleep(self.interval)

    def start(self):
        self._base = self._read()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        time.sleep(0.2)

    def stop(self):
        self._stop.set()
        self._thread.join()

    def energy(self, t0, t1):
        return self.series.energy(t0, t1)

    def snapshot(self):
        """Temperature, SM clock and throttle-reason bits of each GPU, to tell throttling apart."""
        n, out = self.nvml, {}
        for c, h in zip(self.components, self.handles):
            try:
                out[c] = {"temp_C": n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU),
                          "sm_MHz": n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM),
                          "throttle_bits": n.nvmlDeviceGetCurrentClocksThrottleReasons(h)}
            except n.NVMLError as e:
                out[c] = {"error": str(e)}
        return out

    def update_interval(self, t0, t1):
        """Median seconds between changes of the energy counter in [t0, t1]."""
        s = self.series
        with s.lock:
            pts = [(t, y) for t, y in zip(s.t, s.cum[self.components[0]]) if t0 <= t <= t1]
        changes = [t for (t, y), (_, y0) in zip(pts[1:], pts) if y != y0]
        gaps = [b - a for a, b in zip(changes, changes[1:])]
        return sorted(gaps)[len(gaps) // 2] if gaps else None

    def info(self):
        h = self.handles[0]
        return {
            "gpu_name": self.nvml.nvmlDeviceGetName(h),
            "power_limit_W": self.nvml.nvmlDeviceGetPowerManagementLimit(h) / 1000.0,
            "n_gpus_measured": len(self.handles),
        }


class MacSampler:
    """Parses `powermetrics` text output. Each sample reports average power over
    its elapsed interval; we credit that energy to the interval ending at arrival."""

    components = ["cpu", "gpu", "ane"]
    _hdr = re.compile(r"\*\*\* Sampled system activity .*\(([\d.]+)ms elapsed\)")
    _pw = re.compile(r"^(CPU|GPU|ANE) Power:\s*([\d.]+)\s*mW")

    def __init__(self, interval_ms=100):
        self.interval_ms = interval_ms
        self.series = _Series(self.components)
        self.proc = None

    def _loop(self):
        cum = {c: 0.0 for c in self.components}
        elapsed, cur = None, {}
        for line in self.proc.stdout:
            m = self._hdr.search(line)
            if m:
                elapsed, cur = float(m.group(1)) / 1000.0, {}
                continue
            m = self._pw.match(line.strip())
            if m and elapsed is not None:
                cur[m.group(1).lower()] = float(m.group(2)) / 1000.0
                if len(cur) == 3:
                    for c in self.components:
                        cum[c] += cur[c] * elapsed
                    self.series.add(time.time(), dict(cum))
                    elapsed = None

    def start(self):
        cmd = ["sudo", "-n", "powermetrics", "--samplers", "cpu_power,gpu_power",
               "-i", str(self.interval_ms), "-b", "1"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, bufsize=1)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        deadline = time.time() + 5
        while not self.series.t:
            if self.proc.poll() is not None:
                raise RuntimeError("powermetrics exited: " + self.proc.stderr.read().strip()
                                   + "\nRun `sudo -v` in this terminal first.")
            if time.time() > deadline:
                raise RuntimeError("no powermetrics samples after 5 s")
            time.sleep(0.05)

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def energy(self, t0, t1):
        return self.series.energy(t0, t1)


def make_sampler(kind):
    if kind == "nvml":
        # NVML ignores CUDA_VISIBLE_DEVICES, so honour it here: measure only the GPUs in use
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        ids = [int(x) for x in vis.split(",") if x.strip().isdigit()]
        return NvmlSampler(ids or None)
    if kind == "mac":
        return MacSampler()
    return NullSampler()
