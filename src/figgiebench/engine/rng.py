"""Seeded random-number streams.

Every stochastic element of the benchmark draws from a named stream derived from a
single game seed. Streams are independent and stable across runs and platforms, so a
seed plus a config hash fully determines a game -- including the behaviour of
stochastic baselines. No module in this package may call the global :mod:`random`
or :mod:`numpy.random` singletons.
"""

from __future__ import annotations

from zlib import crc32

import numpy as np

__all__ = ["SeedStreams", "stream_key"]


def stream_key(name: str) -> int:
    """Map a stream name to a stable, platform-independent integer.

    Python's built-in :func:`hash` is randomised per interpreter run, which would make
    seeds non-reproducible; CRC32 is stable.
    """
    return crc32(name.encode("utf-8"))


class SeedStreams:
    """A factory for independent, named :class:`numpy.random.Generator` streams.

    Example:
        >>> streams = SeedStreams(1042)
        >>> a = streams.generator("deal")
        >>> b = SeedStreams(1042).generator("deal")
        >>> bool(a.integers(0, 1_000_000) == b.integers(0, 1_000_000))
        True
    """

    __slots__ = ("_root", "_seed")

    def __init__(self, seed: int) -> None:
        self._seed = int(seed)
        self._root = np.random.SeedSequence(self._seed)

    @property
    def seed(self) -> int:
        """The root seed."""
        return self._seed

    def child_seed(self, name: str) -> int:
        """Return a deterministic 63-bit integer seed for the named stream."""
        sequence = np.random.SeedSequence(entropy=self._seed, spawn_key=(stream_key(name),))
        return int(sequence.generate_state(1, dtype=np.uint64)[0] >> 1)

    def generator(self, name: str) -> np.random.Generator:
        """Return the generator for the named stream."""
        sequence = np.random.SeedSequence(entropy=self._seed, spawn_key=(stream_key(name),))
        return np.random.default_rng(sequence)
