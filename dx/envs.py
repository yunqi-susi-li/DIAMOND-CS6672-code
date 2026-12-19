"""In-process batch of real Atari envs with DIAMOND's exact preprocessing, exposing emulator RAM.

DIAMOND's own `make_atari_env` runs envs in subprocesses (AsyncVectorEnv), which hides the emulator.
Here each env is built with the same two lines as the official `env_fn` and stepped in-process, so the
128-byte RAM (ground truth for ball / paddles / boxers / timers) can be read after every agent step.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from . import common  # noqa: F401  (sys.path)

import ale_py  # noqa: F401,E402  (registers ALE envs)
import gymnasium  # noqa: E402
from envs.atari_preprocessing import AtariPreprocessing  # noqa: E402  (official)


def make_single(game: str, size: int = 64, max_episode_steps: Optional[int] = None):
    env = gymnasium.make(
        f"{game}NoFrameskip-v4",
        full_action_space=False,
        frameskip=1,
        render_mode="rgb_array",
        max_episode_steps=max_episode_steps,
    )
    return AtariPreprocessing(env=env, noop_max=30, frame_skip=4, screen_size=size)


class RamAtari:
    def __init__(self, game: str, num_envs: int, seed: int = 0, size: int = 64) -> None:
        self.game = game
        self.num_envs = num_envs
        self.envs = [make_single(game, size) for _ in range(num_envs)]
        self.num_actions = int(self.envs[0].action_space.n)
        self._seed = seed
        self._started = False

    def _ram(self, i: int) -> np.ndarray:
        return self.envs[i].unwrapped.ale.getRAM().copy()

    def reset(self) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        obs, ram, native = [], [], []
        for i, env in enumerate(self.envs):
            o, info = env.reset(seed=self._seed + i)
            obs.append(o)
            ram.append(self._ram(i))
            native.append(info["original_obs"].copy())
        self._started = True
        return np.stack(obs), np.stack(ram), native

    def step(self, actions: np.ndarray):
        """Returns obs, rew, end, trunc, ram, native, final (list: final (obs, native) for envs that just ended, else None).

        Like gymnasium's vector envs, an env that ends is reset immediately: `obs[i]` is then the first frame
        of the next episode and `final[i]` holds the true last frame of the finished one.
        """
        assert self._started
        obs, rew, end, trunc, ram, native, final = [], [], [], [], [], [], []
        for i, env in enumerate(self.envs):
            o, r, te, tr, info = env.step(int(actions[i]))
            nat = info["original_obs"].copy()
            if te or tr:
                final.append((o, nat))
                o, info = env.reset()
                nat = info["original_obs"].copy()
            else:
                final.append(None)
            obs.append(o)
            rew.append(r)
            end.append(te)
            trunc.append(tr)
            ram.append(self._ram(i))
            native.append(nat)
        return (
            np.stack(obs),
            np.asarray(rew, dtype=np.float32),
            np.asarray(end, dtype=np.uint8),
            np.asarray(trunc, dtype=np.uint8),
            np.stack(ram),
            native,
            final,
        )

    def close(self) -> None:
        for env in self.envs:
            env.close()
