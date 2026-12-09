"""Train policies and benchmark all methods against an HTTP gateway."""
import argparse
import base64
from bisect import bisect_right
import csv
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen
from uuid import uuid4

import numpy as np
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from scheduling import AGENTS, BASELINES, DEADLINE, PROFILES, arrivals, flush_time, observation

SETS = {
    "smoke": (256, (11,), 1, 2),
    "pilot": (2_048, (11,), 1, 10),
    "full": (30_000, (11, 25, 125), 3, 60),
}
ROOT = Path(os.getenv("OUTPUT_ROOT", "results"))
KEY_ROOT = Path(os.getenv("KEY_ROOT", "keys"))
GATEWAY = os.getenv("GATEWAY_URL", "http://localhost:8080")


def pause(until):
    delay = until - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def trial(method, model, times):
    key = Ed25519PrivateKey.generate()
    name = uuid4().hex
    KEY_ROOT.mkdir(parents=True, exist_ok=True)
    (KEY_ROOT / f"{name}.pub").write_bytes(key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ))
    start = time.monotonic()
    latencies = []
    sign_ns = verify_ns = policy_ns = signatures = 0
    index = 0
    while index < len(times):
        pause(start + times[index])
        now = time.monotonic() - start
        if model is None:
            flush, cap = flush_time(times, index, now, baseline=method)
        else:
            obs = observation(times, index, now)
            begin = time.thread_time_ns()
            action, _ = model.predict(obs, deterministic=True)
            policy_ns += time.thread_time_ns() - begin
            flush, cap = flush_time(times, index, now, action)
        pause(start + flush)
        # Batch membership follows the scheduled cutoff, including a late CPU wakeup.
        end = min(index + cap, bisect_right(times, flush, lo=index))
        if end <= index:
            raise RuntimeError("No arrivals in scheduled batch")
        messages = [{"seq": i, "sample": i % 1024} for i in range(index, end)]
        body = json.dumps({"trial": name, "messages": messages},
                          separators=(",", ":")).encode()
        begin = time.thread_time_ns()
        signature = key.sign(body)
        sign_ns += time.thread_time_ns() - begin
        packet = json.dumps({
            "body": base64.b64encode(body).decode(),
            "sig": base64.b64encode(signature).decode(),
        }).encode()
        request = Request(GATEWAY + "/verify", data=packet,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as response:
            result = json.load(response)
        received = time.monotonic() - start
        if result["verified"] != end - index:
            raise RuntimeError("Gateway acknowledged the wrong message count")
        verify_ns += result["verify_ns"]
        signatures += 1
        latencies.extend(received - times[i] for i in range(index, end))
        index = end
    count = len(latencies)
    pause(start + times[-1])
    return {
        "verified": count,
        "batches": signatures,
        "signatures_per_1000": signatures * 1000 / count,
        "crypto_cpu_ms_per_1000": (sign_ns + verify_ns) / (1000 * count),
        "sign_cpu_ms_per_1000": sign_ns / (1000 * count),
        "verify_cpu_ms_per_1000": verify_ns / (1000 * count),
        "policy_cpu_ms_per_1000": policy_ns / (1000 * count),
        "measured_cpu_ms_per_1000": (sign_ns + verify_ns + policy_ns) / (1000 * count),
        "deadline_miss_pct": 100 * sum(t > DEADLINE for t in latencies) / count,
        "p95_ack_ms": float(np.percentile(latencies, 95) * 1000),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=SETS, default="smoke")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--reuse-models", action="store_true")
    args = parser.parse_args()
    steps, seeds, repeats, seconds = SETS[args.mode]
    if not args.baseline_only:
        from train import ALGORITHMS, train
        import torch

        torch.set_num_threads(1)
        models = ROOT / args.mode / "models"
        if not args.reuse_models:
            train(models, steps, seeds)
        policies = [
            (name, seed, ALGORITHMS[name].load(models / f"{name}_{seed}", device="cpu"))
            for name in AGENTS for seed in seeds
        ]
    else:
        policies = []
    destination = ROOT / args.mode / ("baselines" if args.baseline_only else "comparison")
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / f"{uuid4().hex[:12]}.csv"
    with urlopen(GATEWAY + "/health", timeout=5):
        pass
    methods = [(name, "", None) for name in BASELINES] + policies
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = None
        for profile in PROFILES:
            for repeat in range(repeats):
                trace_seed = 100_000 + repeat
                times = arrivals(profile, trace_seed, seconds)
                # Rotate execution order across repetitions to reduce order effects.
                offset = (PROFILES.index(profile) + repeat) % len(methods)
                for name, seed, model in methods[offset:] + methods[:offset]:
                    row = {"method": name, "seed": seed, "profile": profile,
                           "trace_seed": trace_seed, "offered_seconds": seconds,
                           **trial(name, model, times)}
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    print(f"{profile:7} {name:15} seed={seed!s:3} "
                          f"verified={row['verified']:5} misses={row['deadline_miss_pct']:.2f}%",
                          flush=True)
    print(f"Results written to {output}", flush=True)


if __name__ == "__main__":
    main()
