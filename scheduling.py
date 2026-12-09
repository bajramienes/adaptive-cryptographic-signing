"""Shared batching model for simulator training and Docker replay."""
import math
import random

import numpy as np

DEADLINE = 0.050
MAX_WAIT = 0.040
FIXED_WAIT = 0.018
CAP = 32
FIXED_SIZE = 8
SERVICE_ESTIMATE = 0.003
PROFILES = ("steady", "bursty", "mixed")
BASELINES = ("per_message", "fixed", "deadline_aware")
AGENTS = ("ppo", "sac", "td3")


def arrivals(profile, seed, seconds):
    """Generate a reproducible piecewise Poisson workload."""
    rng = random.Random(seed)
    time = 0.0
    events = []
    rates = {"steady": (120,), "bursty": (35, 440), "mixed": (55, 150, 360)}
    while time < seconds:
        end = min(time + 1, seconds)
        rate = rates[profile][int(time) % len(rates[profile])]
        event = time + rng.expovariate(rate)
        while event < end:
            events.append(event)
            event += rng.expovariate(rate)
        time = end
    return events


def observation(times, index, now):
    # Only arrivals observable by the scheduler contribute to these features.
    from bisect import bisect_left, bisect_right

    stop = bisect_right(times, now, lo=index)
    recent = stop - bisect_left(times, now - 0.1, hi=stop)
    age = max(0.0, now - times[index])
    return np.asarray(
        [min((stop - index) / CAP, 1), min(age / MAX_WAIT, 1), min(recent / 60, 1)],
        dtype=np.float32,
    )


def flush_time(times, index, now, action=None, baseline=None):
    first = times[index]
    cap = FIXED_SIZE if baseline == "fixed" else CAP
    cap_index = index + cap - 1
    cap_time = times[cap_index] if cap_index < len(times) else math.inf
    latest = first + MAX_WAIT
    if baseline == "per_message":
        return now, 1
    if baseline == "fixed":
        target = first + FIXED_WAIT
    elif baseline == "deadline_aware":
        target = first + DEADLINE - 0.015
    else:
        fraction = min(max((float(action[0]) + 1) / 2, 0), 1)
        target = now + fraction * max(latest - now, 0)
    return max(now, min(target, cap_time, latest)), cap
