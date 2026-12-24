"""Real-Time Streaming Telemetry Simulator (`live_edge_stream.py`):
Simulates live quarter-hour OPC-UA / MQTT steel-plant meter frames streaming into the
341 KB TorchScript `furnace_ssm_v5_edge.ts` edge binary + 72-feature causal engine.

Usage:
    python live_edge_stream.py --ticks 20 --start 2018-11-17T07:30:00
"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from temporal_tcn import SEQ_LEN, load_channels


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate real-time PLC/OPC-UA frames into CHRONOS-STEEL v5 edge model.")
    parser.add_argument("--ticks", type=int, default=12, help="Number of 15-min frames to stream.")
    parser.add_argument("--start", default="2018-11-17 07:30:00", help="Start timestamp in dataset.")
    args = parser.parse_args()

    times, usage, _, channels = load_channels()
    t_to_i = {t: i for i, t in enumerate(times)}
    start_dt = datetime.fromisoformat(args.start)
    start_idx = t_to_i.get(start_dt, 30000)

    # Strictly causal normalization fit on Jan-Aug training
    tr_end = t_to_i[datetime(2018, 9, 1)]
    mu = channels[:tr_end].mean(axis=0, keepdims=True)
    sd = np.maximum(1e-4, channels[:tr_end].std(axis=0, keepdims=True))
    norm_ch = np.clip((channels - mu) / sd, -8.0, 8.0)

    edge_model = torch.jit.load("results/furnace_ssm_v5_edge.ts", map_location="cpu")
    edge_model.eval()

    stream_log = []
    with torch.no_grad():
        for k in range(args.ticks):
            idx = start_idx + k
            win = torch.from_numpy(norm_ch[idx - SEQ_LEN + 1:idx + 1][None].astype(np.float32))
            t0 = time.perf_counter()
            qf, _, svl, sul, e3l = edge_model(win)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            p_sv = float(1.0 - np.prod(1.0 - np.clip(torch.sigmoid(svl).numpy(), 0.0, 0.99)))
            p_e30 = float(torch.sigmoid(e3l).item())
            row = {
                "tick": k + 1,
                "timestamp": times[idx].isoformat(sep=" "),
                "observed_kwh": round(float(usage[idx]), 2),
                "ssm_survival_risk": round(p_sv, 4),
                "early30_prob": round(p_e30, 4),
                "edge_latency_ms": round(lat_ms, 2),
            }
            stream_log.append(row)
            print(json.dumps(row))

    Path("results/live_edge_stream_sample.json").write_text(json.dumps(stream_log, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
