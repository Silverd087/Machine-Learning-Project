"""E5, efficiency: inference latency per window, throughput and peak memory of trained checkpoints.

Batches are collated before timing, so the numbers measure the model, not disk reads. Latency is per *scored*
window (evaluation chunks also carry context windows, whose cost is included). Peak memory is the CUDA
allocator peak on GPU, or the peak resident set size of the process on CPU (sampled every 5 ms).

Usage:
    python src/benchmark.py data/graphs/cicids2018 runs/tgt/best.pt runs/cvae/best.pt runs/bilstm/best.pt \
        --n 50 --out runs/e5_efficiency.json
"""
import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

import predict
from graphs import GraphStore
from sequences import WindowSequenceDataset, collate, to_device
from train_cvae import inputs


class PeakRSS:
    def __init__(self, every=0.005):
        self.every, self.peak, self._run = every, 0, False
        self.proc = psutil.Process()

    def _loop(self):
        while self._run:
            self.peak = max(self.peak, self.proc.memory_info().rss)
            time.sleep(self.every)

    def __enter__(self):
        self.peak = self.proc.memory_info().rss
        self._run = True
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *exc):
        self._run = False
        self.t.join()


@torch.no_grad()
def bench(ckpt, store, split, n, device, warmup=3):
    kind, model, a, meta = predict.load_checkpoint(ckpt, device)
    predict.check_inputs(meta, store)
    if kind == "cvae":
        ds = WindowSequenceDataset(store, split, length=1)
        per = a.windows_per_batch
        batches = [collate([ds[i] for i in range(j, min(j + per, len(ds)))])
                   for j in range(0, min(len(ds), n * per), per)]
        run = lambda b: model.score(*inputs(b))  # noqa: E731
    else:
        ds = WindowSequenceDataset(store, split, a.length, stride=a.eval_stride or max(1, a.length // 2))
        batches = [collate([ds[i]]) for i in range(min(len(ds), n))]
        run = lambda b: model(b)  # noqa: E731
    batches = [to_device(b, device) for b in batches]
    for b in batches[:warmup]:
        run(b)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    times = []
    with PeakRSS() as mem:
        for b in batches:
            t0 = time.perf_counter()
            run(b)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    scored_w = sum(int(b["win_scored"].sum()) for b in batches)
    scored_f = sum(int(b["scored"].sum()) for b in batches)
    total = float(np.sum(times))
    return {"checkpoint": str(ckpt), "kind": kind, "device": str(device),
            "parameters": sum(p.numel() for p in model.parameters()),
            "batches": len(batches), "scored_windows": scored_w, "scored_flows": scored_f,
            "ms_per_window": 1000 * total / max(scored_w, 1), "flows_per_second": scored_f / max(total, 1e-9),
            "ms_per_batch_p50": 1000 * float(np.median(times)),
            "ms_per_batch_p95": 1000 * float(np.quantile(times, 0.95)),
            "peak_memory_mb": (torch.cuda.max_memory_allocated() if device.type == "cuda" else mem.peak) / 2**20}


def main():
    ap = argparse.ArgumentParser(description="E5: inference latency and memory")
    ap.add_argument("store")
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=50, help="batches to time per checkpoint")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    store = GraphStore(a.store)
    res = []
    for ck in a.checkpoints:
        r = bench(ck, store, a.split, a.n, device)
        res.append(r)
        print(f"{r['kind']:>16}  {r['ms_per_window']:8.2f} ms/window  {r['flows_per_second']:10.0f} flows/s  "
              f"peak {r['peak_memory_mb']:8.1f} MB  ({ck})", flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
