"""Pencarian acak factor-consistent (brief §6, metode `random`). Milik Orang 2."""

from __future__ import annotations

from cfbo.contracts import Proposal, RunState
from cfbo.optimizers.base import METHOD_IDS, iteration_rng
from cfbo.space import DesignSpace


class RandomSearch:
    """Satu kandidat acak per iterasi, tidak pernah mengulang config yang sudah dicoba.

    `DesignSpace.sample` hanya menghasilkan pasangan tile yang membagi dimensi workload
    (factor-consistent). Tiap evaluasi, valid atau tidak, memakai satu anggaran.
    """

    def __init__(
        self, space: DesignSpace, seed: int, method_idx: int = METHOD_IDS["random"]
    ) -> None:
        self._space = space
        self._seed = seed
        self._method_idx = method_idx

    def propose(self, state: RunState, it: int) -> Proposal:
        rng = iteration_rng(self._seed, self._method_idx, it)
        (cfg,) = self._space.candidates(1, rng, exclude=state.tried_hashes)
        return Proposal(cfg=cfg, stage="random", candidate_source="random")
