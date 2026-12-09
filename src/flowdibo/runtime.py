"""Independent RNG streams and stage-level timing."""

from __future__ import annotations

import hashlib
import time
from collections import defaultdict
from collections.abc import Callable
from contextlib import contextmanager

import torch
from torch import nn


def derived_seed(seed: int, label: str) -> int:
    digest = hashlib.blake2b(f"{seed}:{label}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little") % 2**63


class RandomStreams:
    def __init__(self, seed: int, device: torch.device):
        self.seed = seed
        self.device = device
        self._streams: dict[tuple[str, str], torch.Generator] = {}

    def get(self, name: str, *, cpu: bool = False) -> torch.Generator:
        device = torch.device("cpu") if cpu else self.device
        key = (name, str(device))
        if key not in self._streams:
            self._streams[key] = torch.Generator(device=device).manual_seed(
                derived_seed(self.seed, name)
            )
        return self._streams[key]

    def make_model(self, name: str, factory: Callable[[], nn.Module]) -> nn.Module:
        seed = int(torch.randint(2**62, (), generator=self.get(name, cpu=True)))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = factory()
        return model.to(device=self.device)

    def state_dict(self) -> dict:
        return {key: generator.get_state() for key, generator in self._streams.items()}

    def load_state_dict(self, state: dict) -> None:
        restored = {}
        for key, value in state.items():
            generator = self._streams.get(key)
            if generator is None:
                generator = torch.Generator(device=key[1])
            restored[key] = generator.set_state(value.cpu())
        self._streams = restored


def resolve_device(request: str) -> torch.device:
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(request)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but PyTorch cannot see a CUDA GPU.")
        index = device.index if device.index is not None else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {index} is outside the visible device list.")
        device = torch.device("cuda", index)
        torch.cuda.set_device(device)
    return device


class StageTimer:
    """Synchronize at named phase boundaries. Repeated scopes accumulate."""

    def __init__(self, device: torch.device):
        self.device = device
        self.seconds: dict[str, float] = defaultdict(float)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def measure(self, name: str):
        self.sync()
        start = time.perf_counter()
        try:
            yield
        finally:
            self.sync()
            self.seconds[name] += time.perf_counter() - start
