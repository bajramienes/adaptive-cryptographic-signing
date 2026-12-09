"""Train the three continuous-action policies against the queue simulator."""
from bisect import bisect_right
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO, SAC, TD3

from scheduling import (
    AGENTS, DEADLINE, PROFILES, SERVICE_ESTIMATE, arrivals, flush_time, observation,
)

ALGORITHMS = {"ppo": PPO, "sac": SAC, "td3": TD3}


class SigningEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(0, 1, shape=(3,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        profile = str(self.np_random.choice(PROFILES))
        self.times = arrivals(profile, int(self.np_random.integers(2**30)), 12)
        self.index = 0
        self.now = self.times[0]
        return observation(self.times, self.index, self.now), {}

    def step(self, action):
        flush, cap = flush_time(self.times, self.index, self.now, action)
        end = min(self.index + cap, bisect_right(self.times, flush, lo=self.index))
        completion = flush + SERVICE_ESTIMATE
        ages = [completion - t for t in self.times[self.index:end]]
        late = sum(age > DEADLINE for age in ages)
        # A fixed cost per signature plus deadline and waiting-time penalties.
        reward = (0.08 * len(ages) - 1.0 - 5.0 * late
                  - 0.06 * sum(age / DEADLINE for age in ages))
        self.index = end
        done = end == len(self.times)
        if done:
            return np.zeros(3, dtype=np.float32), reward, True, False, {}
        self.now = max(completion, self.times[end])
        return observation(self.times, end, self.now), reward, False, False, {}


def train(output, steps, seeds, algorithms=AGENTS):
    torch.set_num_threads(1)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name in algorithms:
        for seed in seeds:
            print(f"Training {name.upper()} seed {seed} for {steps} steps", flush=True)
            settings = {"policy_kwargs": {"net_arch": [32, 32]}}
            if name == "ppo":
                settings.update(n_steps=128, batch_size=64, n_epochs=4)
            else:
                settings.update(learning_starts=min(256, max(8, steps // 4)),
                                buffer_size=50_000, batch_size=64)
            model = ALGORITHMS[name](
                "MlpPolicy", SigningEnv(), seed=seed, device="cpu", **settings
            )
            model.learn(total_timesteps=steps)
            model.save(output / f"{name}_{seed}")
