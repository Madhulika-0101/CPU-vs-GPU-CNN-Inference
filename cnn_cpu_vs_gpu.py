#!/usr/bin/env python3
"""
CPU vs GPU CNN Inference Benchmark  (v2, MNIST, PyTorch)

Improvements over v1
--------------------
1. Per-batch-size warm-up (incl. the final partial batch) before every timed run,
   plus a short GPU "burn-in" so clocks are ramped up before measuring.
2. Larger batch sizes by default (1 ... 1024) to find where GPU throughput saturates.
3. "Data resident on GPU" run (CUDA events, no per-batch transfers) to separate
   pure compute from transfer overhead.
4. TF32 on/off comparison (speed + max logit difference vs CPU).
5. CPU thread info is printed, stored in the CSV, shown in the plot, and
   controllable with --threads.
Extras: GPU cold-start is now measured BEFORE any other CUDA use (v1 could be
distorted if training had already created the CUDA context); the test set is
shuffled once with a fixed seed so accuracy is comparable across image counts;
p50/p95 batch latency; "other" time (D2H copy + loop overhead) is reported.

Usage
-----
pip install torch torchvision matplotlib
python cnn_cpu_vs_gpu_v2.py
python cnn_cpu_vs_gpu_v2.py --threads 4 --batch-sizes 1 16 64 128 256 512 1024
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms

CPU = torch.device("cpu")


# --------------------------------------------------------------------------
# 1. Model (small CNN)
# --------------------------------------------------------------------------
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # -> 32x14x14
        x = self.pool(F.relu(self.conv2(x)))   # -> 64x7x7
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


# --------------------------------------------------------------------------
# 2. CPU: dataset loading + preprocessing
# --------------------------------------------------------------------------
def load_mnist(root="./data"):
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    t0 = time.perf_counter()
    train = datasets.MNIST(root, train=True, download=True, transform=tfm)
    test = datasets.MNIST(root, train=False, download=True, transform=tfm)

    def to_tensors(ds):
        xs = torch.stack([ds[i][0] for i in range(len(ds))])
        ys = torch.tensor([ds[i][1] for i in range(len(ds))])
        return xs, ys

    xtr, ytr = to_tensors(train)
    xte, yte = to_tensors(test)

    # Shuffle test set once (fixed seed) so subsets of N images are representative
    perm = torch.randperm(xte.shape[0], generator=torch.Generator().manual_seed(0))
    xte, yte = xte[perm], yte[perm]

    print(f"[CPU] Loaded + preprocessed MNIST in {time.perf_counter() - t0:.2f}s "
          f"(train {tuple(xtr.shape)}, test {tuple(xte.shape)})")
    return xtr, ytr, xte, yte


# --------------------------------------------------------------------------
# 3. Short training (only so accuracy is meaningful; focus is inference)
# --------------------------------------------------------------------------
def get_trained_model(xtr, ytr, weights_path, epochs, device):
    model = SmallCNN()
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        print(f"[CPU] Loaded cached weights from {weights_path}")
        return model.eval()

    print(f"[Train] Training {epochs} epoch(s) on {device} (one-time, cached afterwards)")
    model.to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    n, bs = xtr.shape[0], 128
    for ep in range(epochs):
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            x, y = xtr[idx].to(device), ytr[idx].to(device)
            opt.zero_grad()
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        print(f"  epoch {ep + 1}/{epochs}  loss={total / n:.4f}")
    model = model.cpu().eval()
    torch.save(model.state_dict(), weights_path)
    return model


# --------------------------------------------------------------------------
# 4. Inference primitives
# --------------------------------------------------------------------------
@torch.inference_mode()
def run_inference(model, X, batch_size, device):
    """End-to-end: CPU slices batches, H2D copy, forward on device, D2H copy."""
    is_cuda = device.type == "cuda"
    sync = torch.cuda.synchronize if is_cuda else (lambda: None)
    n = X.shape[0]
    out, batch_lat = [], []
    t_transfer = t_compute = 0.0

    sync()
    t_start = time.perf_counter()
    for i in range(0, n, batch_size):
        xb = X[i:i + batch_size]

        tb0 = time.perf_counter()
        xb = xb.to(device, non_blocking=True)      # H2D (no-op on CPU)
        sync()
        tb1 = time.perf_counter()
        logits = model(xb)                         # conv/relu/pool/fc on device
        sync()
        tb2 = time.perf_counter()

        out.append(logits.cpu())                   # D2H
        t_transfer += tb1 - tb0
        t_compute += tb2 - tb1
        batch_lat.append((time.perf_counter() - tb0) * 1000)
    total = time.perf_counter() - t_start

    return torch.cat(out), {
        "total_s": total,
        "transfer_s": t_transfer,
        "compute_s": t_compute,
        "other_s": total - t_transfer - t_compute,   # D2H copy + loop overhead
        "batch_lat_ms": float(np.mean(batch_lat)),
        "p50_ms": float(np.percentile(batch_lat, 50)),
        "p95_ms": float(np.percentile(batch_lat, 95)),
        "img_lat_ms": total / n * 1000,
        "throughput": n / total,
    }


@torch.inference_mode()
def run_resident(model, Xg, batch_size):
    """Pure GPU compute: data already on GPU, timed with CUDA events."""
    n = Xg.shape[0]
    out = torch.empty(n, 10, device=Xg.device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for i in range(0, n, batch_size):
        out[i:i + batch_size] = model(Xg[i:i + batch_size])
    end.record()
    torch.cuda.synchronize()
    return out.cpu(), start.elapsed_time(end) / 1000.0


def warmup(model, X, bs, device, Xg=None, passes=2):
    """Warm up the exact shapes used in the timed run (full batches AND the
    final partial batch), so cuDNN/kernel setup is not billed to the benchmark."""
    n = X.shape[0]
    m = min(n, 3 * bs + n % bs)
    for _ in range(passes):
        run_inference(model, X[:m], bs, device)
        if Xg is not None:
            run_resident(model, Xg[:m], bs)


def best_of(fn, repeats):
    """Run fn() `repeats` times; keep the fastest result (reduces noise)."""
    best = None
    for _ in range(repeats):
        res = fn()
        key = res[1]["total_s"] if isinstance(res[1], dict) else res[1]
        if best is None or key < best[0]:
            best = (key, res)
    return best[1]


def gpu_burn_in(model, X, seconds=1.0):
    """Keep the GPU busy briefly so clocks/power state are ramped up."""
    xb = X[:256].to("cuda")
    t0 = time.perf_counter()
    with torch.inference_mode():
        while time.perf_counter() - t0 < seconds:
            model(xb)
    torch.cuda.synchronize()


def measure_gpu_cold_start(sample):
    """Time CUDA init + model upload + first forward vs. steady state.
    Uses a random-weight model and MUST run before any other CUDA call."""
    t0 = time.perf_counter()
    torch.zeros(1, device="cuda")
    torch.cuda.synchronize()
    t_ctx = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    m = SmallCNN().to("cuda").eval()
    torch.cuda.synchronize()
    t_upload = (time.perf_counter() - t0) * 1000

    x = sample[:64].to("cuda")
    with torch.inference_mode():
        t0 = time.perf_counter()
        m(x)
        torch.cuda.synchronize()
        t_first = (time.perf_counter() - t0) * 1000
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            m(x)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)
    t_warm = float(np.mean(times))
    print(f"[GPU] CUDA context init : {t_ctx:8.1f} ms")
    print(f"[GPU] Model upload      : {t_upload:8.1f} ms")
    print(f"[GPU] First forward     : {t_first:8.2f} ms  (cuDNN / kernel loading)")
    print(f"[GPU] Warm forward (avg): {t_warm:8.2f} ms  (batch=64)")
    print(f"[GPU] Warm-up penalty   : {t_first / t_warm:8.1f}x")
    return dict(cuda_init_ms=t_ctx, upload_ms=t_upload, first_ms=t_first, warm_ms=t_warm)


def make_inputs(xte, yte, n_img, pin):
    reps = -(-n_img // xte.shape[0])
    X = xte.repeat(reps, 1, 1, 1)[:n_img].contiguous()
    Y = yte.repeat(reps)[:n_img]
    return (X.pin_memory() if pin else X), Y


# --------------------------------------------------------------------------
# 5. TF32 comparison
# --------------------------------------------------------------------------
def tf32_comparison(cpu_model, gpu_model, X, bs, repeats, csv_path):
    print("\n" + "=" * 70)
    print(f"TF32 comparison (N={X.shape[0]}, batch={bs}, data resident on GPU)")
    print("=" * 70)
    ref, _ = run_inference(cpu_model, X, bs, CPU)
    Xg = X.to("cuda")
    prev = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    rows = []
    for flag in (True, False):
        torch.backends.cudnn.allow_tf32 = flag          # convolutions (cuDNN)
        torch.backends.cuda.matmul.allow_tf32 = flag    # linear layers (cuBLAS)
        warmup(gpu_model, X, bs, torch.device("cuda"), Xg)
        lg, secs = best_of(lambda: run_resident(gpu_model, Xg, bs), repeats)
        diff = (ref - lg).abs().max().item()
        agree = (ref.argmax(1) == lg.argmax(1)).float().mean().item() * 100
        rows.append(dict(tf32=flag, ips=X.shape[0] / secs, max_logit_diff=diff,
                         agreement_pct=agree))
        print(f"  TF32 {'ON ' if flag else 'OFF'} | {X.shape[0] / secs:>10.0f} img/s | "
              f"max|logit diff| {diff:.2e} | agreement {agree:.2f}%")
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = prev
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  (default PyTorch: cudnn TF32 ON, matmul TF32 OFF) -> saved {csv_path}")


# --------------------------------------------------------------------------
# 6. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-sizes", type=int, nargs="+",
                    default=[1, 16, 64, 128, 256, 512, 1024])
    ap.add_argument("--image-counts", type=int, nargs="+", default=[1000, 5000, 10000])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads for PyTorch")
    ap.add_argument("--weights", default="mnist_cnn.pt")
    ap.add_argument("--csv", default="results_v2.csv")
    ap.add_argument("--tf32-csv", default="tf32_check.csv")
    ap.add_argument("--plot", default="results_v2.png")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    has_cuda = torch.cuda.is_available()
    n_threads = torch.get_num_threads()

    print("=" * 70)
    print(f"PyTorch {torch.__version__}")
    print(f"CPU: logical cores={os.cpu_count()} | intra-op threads={n_threads} | "
          f"inter-op threads={torch.get_num_interop_threads()}")
    if has_cuda:
        print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA {torch.version.cuda} | "
              f"cuDNN {torch.backends.cudnn.version()}")
        print(f"TF32 defaults: cudnn={torch.backends.cudnn.allow_tf32}, "
              f"matmul={torch.backends.cuda.matmul.allow_tf32}")
    else:
        print("WARNING: CUDA not available -> only CPU results will be produced.")
    print("=" * 70)

    # --- CPU: data ---
    xtr, ytr, xte, yte = load_mnist()

    # --- GPU cold start (must happen before ANY other CUDA call) ---
    if has_cuda:
        measure_gpu_cold_start(xte)

    # --- CPU: model ---
    cpu_model = get_trained_model(xtr, ytr, args.weights, args.epochs,
                                  torch.device("cuda" if has_cuda else "cpu"))
    cpu_model = cpu_model.to(CPU).eval()
    print(f"[CPU] Model parameters: {sum(p.numel() for p in cpu_model.parameters()):,}")

    gpu_model, dev = None, torch.device("cuda")
    if has_cuda:
        gpu_model = SmallCNN().to(dev).eval()
        gpu_model.load_state_dict(cpu_model.state_dict())
        xte = xte.pin_memory()
        gpu_burn_in(gpu_model, xte, seconds=1.0)

    # --- Benchmark grid ---
    rows = []
    hdr = (f"{'N':>6} {'BS':>5} | {'dev':>8} {'total(s)':>9} {'batch(ms)':>10} "
           f"{'p95(ms)':>9} {'img/s':>10} {'xfer(s)':>8} {'comp(s)':>8} {'acc%':>7}")
    print("\n" + hdr + "\n" + "-" * len(hdr))

    for n_img in args.image_counts:
        X, Y = make_inputs(xte, yte, n_img, pin=has_cuda)
        Xg = X.to(dev) if has_cuda else None

        for bs in args.batch_sizes:
            if bs > n_img:
                continue                                  # batch larger than dataset

            # ---- CPU ----
            warmup(cpu_model, X, bs, CPU)
            lg_cpu, t_cpu = best_of(lambda: run_inference(cpu_model, X, bs, CPU),
                                    args.repeats)
            acc_cpu = (lg_cpu.argmax(1) == Y).float().mean().item() * 100
            row = dict(images=n_img, batch=bs, cpu_threads=n_threads,
                       cpu_total_s=t_cpu["total_s"], cpu_batch_ms=t_cpu["batch_lat_ms"],
                       cpu_p95_ms=t_cpu["p95_ms"], cpu_img_ms=t_cpu["img_lat_ms"],
                       cpu_ips=t_cpu["throughput"], cpu_acc=acc_cpu)
            print(f"{n_img:>6} {bs:>5} | {'CPU':>8} {t_cpu['total_s']:>9.3f} "
                  f"{t_cpu['batch_lat_ms']:>10.3f} {t_cpu['p95_ms']:>9.3f} "
                  f"{t_cpu['throughput']:>10.0f} {'-':>8} {t_cpu['compute_s']:>8.3f} "
                  f"{acc_cpu:>7.2f}")

            # ---- GPU ----
            if has_cuda:
                warmup(gpu_model, X, bs, dev, Xg)
                lg_gpu, t_gpu = best_of(lambda: run_inference(gpu_model, X, bs, dev),
                                        args.repeats)
                _, res_s = best_of(lambda: run_resident(gpu_model, Xg, bs), args.repeats)
                res_ips = n_img / res_s

                acc_gpu = (lg_gpu.argmax(1) == Y).float().mean().item() * 100
                agree = (lg_cpu.argmax(1) == lg_gpu.argmax(1)).float().mean().item() * 100
                max_diff = (lg_cpu - lg_gpu).abs().max().item()
                row.update(
                    gpu_total_s=t_gpu["total_s"], gpu_batch_ms=t_gpu["batch_lat_ms"],
                    gpu_p95_ms=t_gpu["p95_ms"], gpu_img_ms=t_gpu["img_lat_ms"],
                    gpu_ips=t_gpu["throughput"], gpu_transfer_s=t_gpu["transfer_s"],
                    gpu_compute_s=t_gpu["compute_s"], gpu_other_s=t_gpu["other_s"],
                    gpu_transfer_pct=100 * t_gpu["transfer_s"] / t_gpu["total_s"],
                    gpu_compute_pct=100 * t_gpu["compute_s"] / t_gpu["total_s"],
                    gpu_other_pct=100 * t_gpu["other_s"] / t_gpu["total_s"],
                    gpu_resident_ips=res_ips, gpu_acc=acc_gpu,
                    agreement_pct=agree, max_logit_diff=max_diff,
                    speedup=t_cpu["total_s"] / t_gpu["total_s"],
                    speedup_resident=res_ips / t_cpu["throughput"])
                print(f"{'':>6} {'':>5} | {'GPU e2e':>8} {t_gpu['total_s']:>9.3f} "
                      f"{t_gpu['batch_lat_ms']:>10.3f} {t_gpu['p95_ms']:>9.3f} "
                      f"{t_gpu['throughput']:>10.0f} {t_gpu['transfer_s']:>8.3f} "
                      f"{t_gpu['compute_s']:>8.3f} {acc_gpu:>7.2f}")
                print(f"{'':>6} {'':>5} | {'GPU resd':>8} {res_s:>9.3f} {'':>10} {'':>9} "
                      f"{res_ips:>10.0f}   (data already on GPU, pure compute)")
                print(f"{'':>6} {'':>5} | speedup e2e {row['speedup']:.2f}x | "
                      f"resident {row['speedup_resident']:.2f}x | "
                      f"xfer {row['gpu_transfer_pct']:.0f}% comp {row['gpu_compute_pct']:.0f}% "
                      f"other {row['gpu_other_pct']:.0f}% | agree {agree:.2f}% | "
                      f"max|dlogit| {max_diff:.1e}")
            rows.append(row)
        print("-" * len(hdr))

    # --- CSV ---
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"[CPU] Results saved to {args.csv}")

    # --- TF32 comparison ---
    if has_cuda:
        n_tf = max(args.image_counts)
        Xtf, _ = make_inputs(xte, yte, n_tf, pin=True)
        tf32_comparison(cpu_model, gpu_model, Xtf, min(128, n_tf), args.repeats, args.tf32_csv)

    # --- Plot ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n_big = max(args.image_counts)
        big = [r for r in rows if r["images"] == n_big]
        fig, ax = plt.subplots(1, 3 if has_cuda else 1, figsize=(17 if has_cuda else 6, 4.8))
        ax = np.atleast_1d(ax)

        bss = [r["batch"] for r in big]
        ax[0].plot(bss, [r["cpu_ips"] for r in big], "o--", label="CPU")
        if has_cuda:
            ax[0].plot(bss, [r["gpu_ips"] for r in big], "s-", label="GPU end-to-end")
            ax[0].plot(bss, [r["gpu_resident_ips"] for r in big], "^:",
                       label="GPU data-resident (pure compute)")
        ax[0].set(xscale="log", yscale="log", xlabel="Batch size", ylabel="Images / second",
                  title=f"Throughput (N={n_big})")
        ax[0].legend(fontsize=8)
        ax[0].grid(True, which="both", alpha=0.3)

        if has_cuda:
            for n_img in args.image_counts:
                sub = [r for r in rows if r["images"] == n_img]
                ax[1].plot([r["batch"] for r in sub], [r["speedup"] for r in sub],
                           "o-", label=f"N={n_img}")
            ax[1].axhline(1, color="gray", ls=":")
            ax[1].set(xscale="log", xlabel="Batch size", ylabel="GPU speedup (x)",
                      title="End-to-end GPU speedup over CPU")
            ax[1].legend(fontsize=8)
            ax[1].grid(True, which="both", alpha=0.3)

            x = np.arange(len(big))
            xf = np.array([r["gpu_transfer_pct"] for r in big])
            cp = np.array([r["gpu_compute_pct"] for r in big])
            ot = np.array([r["gpu_other_pct"] for r in big])
            ax[2].bar(x, cp, label="compute (+sync)")
            ax[2].bar(x, xf, bottom=cp, label="H2D transfer")
            ax[2].bar(x, ot, bottom=cp + xf, label="D2H + overhead")
            ax[2].set_xticks(x)
            ax[2].set_xticklabels(bss)
            ax[2].set(xlabel="Batch size", ylabel="% of GPU end-to-end time",
                      title=f"GPU time breakdown (N={n_big})")
            ax[2].legend(fontsize=8)

        fig.suptitle(f"CPU threads: {n_threads}"
                     + (f" | GPU: {torch.cuda.get_device_name(0)}" if has_cuda else ""),
                     fontsize=10)
        plt.tight_layout()
        plt.savefig(args.plot, dpi=130)
        print(f"[CPU] Plot saved to {args.plot}")
    except ImportError:
        print("matplotlib not installed; skipping plot.")


if __name__ == "__main__":
    main()
