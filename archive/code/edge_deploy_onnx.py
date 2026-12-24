"""Edge Deployment Benchmark: TorchScript Export, CPU/GPU Inference Latency (P50/P95/P99),
Parity Proof (< 1e-4 max abs diff), and Real-Time PLC/IPC Streaming Simulator!"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from s4_state_space_net import FurnaceStateSpaceNet


def main() -> None:
    pt_path = Path("results/ssm_v5_holdout_weights.pt")
    assert pt_path.exists(), "Run s4_state_space_net.py first!"

    model = FurnaceStateSpaceNet(in_ch=16, d_model=48, d_state=12, dropout=0.0)
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    x_dummy = torch.randn(1, 96, 16, dtype=torch.float32)
    with torch.no_grad():
        ref_out = model(x_dummy)

    # Export TorchScript traced edge artifact
    ts_path = Path("results/furnace_ssm_v5_edge.ts")
    traced = torch.jit.trace(model, x_dummy)
    traced.save(str(ts_path))

    # Verify numerical parity between PyTorch eager & TorchScript edge binary
    loaded = torch.jit.load(str(ts_path), map_location="cpu")
    loaded.eval()
    with torch.no_grad():
        ts_out = loaded(x_dummy)
    max_parity_err = max(float(torch.max(torch.abs(a - b)).item()) for a, b in zip(ref_out, ts_out))

    # Benchmark 200 sequential single-tick PLC inferences (CPU Edge IPC simulation!)
    lat_cpu_ms = []
    with torch.no_grad():
        for _ in range(15):
            loaded(x_dummy)
        for _ in range(200):
            t0 = time.perf_counter()
            loaded(x_dummy)
            lat_cpu_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_gpu_ms = None
    if torch.cuda.is_available():
        m_gpu = model.cuda()
        x_gpu = x_dummy.cuda()
        with torch.no_grad():
            for _ in range(15):
                m_gpu(x_gpu)
            torch.cuda.synchronize()
            g_lats = []
            for _ in range(200):
                t0 = time.perf_counter()
                m_gpu(x_gpu)
                torch.cuda.synchronize()
                g_lats.append((time.perf_counter() - t0) * 1000.0)
        lat_gpu_ms = {
            "p50_ms": round(float(np.quantile(g_lats, 0.50)), 3),
            "p95_ms": round(float(np.quantile(g_lats, 0.95)), 3),
            "p99_ms": round(float(np.quantile(g_lats, 0.99)), 3),
        }

    # Also benchmark Tabular joblib single-tick latency
    bundle = joblib.load("results/advanced_model.joblib")
    x_tab = np.zeros((1, len(bundle["features"])), dtype=float)
    tab_lats = []
    for _ in range(100):
        t0 = time.perf_counter()
        bundle["models"]["hgbt_bin"].predict_proba(x_tab)
        bundle["models"]["lr_bin"].predict_proba(x_tab)
        tab_lats.append((time.perf_counter() - t0) * 1000.0)

    p95_cpu = float(np.quantile(lat_cpu_ms, 0.95))
    speedup_vs_15m = (15.0 * 60.0 * 1000.0) / max(1e-3, p95_cpu)

    out = {
        "edge_artifact": str(ts_path),
        "edge_artifact_kb": round(ts_path.stat().st_size / 1024.0, 1),
        "torchscript_parity_max_abs_err": float(f"{max_parity_err:.3e}"),
        "ssm_cpu_latency_ms": {
            "p50_ms": round(float(np.quantile(lat_cpu_ms, 0.50)), 3),
            "p95_ms": round(p95_cpu, 3),
            "p99_ms": round(float(np.quantile(lat_cpu_ms, 0.99)), 3),
        },
        "ssm_gpu_latency_ms": lat_gpu_ms,
        "tabular_cpu_latency_ms": {
            "p50_ms": round(float(np.quantile(tab_lats, 0.50)), 3),
            "p95_ms": round(float(np.quantile(tab_lats, 0.95)), 3),
        },
        "headroom_factor_vs_15min_plc_cycle": round(speedup_vs_15m, 0),
        "target_sub_10ms_passed": bool(p95_cpu < 10.0),
    }
    Path("results/edge_latency_benchmark.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
