"""Tiga metode LLM (brief §6, M8). Milik Orang 2.

`llm_only`, `llm_bo_nofb`, dan `cf_llm_bo` adalah komposisi yang sama: `LLMProposer` untuk
`n_llm` iterasi pertama lalu `GPBOOptimizer` (constrained). Beda nofb dan cf hanya
`with_diagnosis` (dan `method_idx` untuk RNG, sesuai §6).
"""

from __future__ import annotations

from cfbo.contracts import LLMClient, Proposal, RunState
from cfbo.llm.agent import LLMProposer, LogSink
from cfbo.optimizers.base import METHOD_IDS
from cfbo.optimizers.gp_bo import GPBOOptimizer
from cfbo.space import DesignSpace

USES_DIAGNOSIS: dict[str, bool] = {"llm_only": True, "llm_bo_nofb": False, "cf_llm_bo": True}


class LLMStagedOptimizer:
    """Iterasi 1..n_llm dari LLM, sisanya dari GP-BO (`gp=None` untuk llm_only)."""

    def __init__(self, proposer: LLMProposer, gp: GPBOOptimizer | None, n_llm: int) -> None:
        self.proposer = proposer
        self.gp = gp
        self.n_llm = n_llm

    def bind_log(self, sink: LogSink) -> None:
        self.proposer.bind_log(sink)

    @property
    def convergence_warnings(self) -> int:
        return 0 if self.gp is None else self.gp.convergence_warnings

    def propose(self, state: RunState, it: int) -> Proposal:
        if it <= self.n_llm:
            return self.proposer.propose(state, it)
        if self.gp is None:
            raise RuntimeError(f"iterasi {it} > n_llm={self.n_llm} tetapi tidak ada tahap BO")
        return self.gp.propose(state, it)


def build_llm_method(
    method: str,
    space: DesignSpace,
    client: LLMClient,
    *,
    run_id: str,
    seed: int,
    temperature: float,
    n_llm: int,
    budget: int,
    gp_settings: tuple[int, float, float] | None,
) -> LLMStagedOptimizer:
    """`gp_settings` = (pool_size, ei_xi, penalty_lambda); wajib bila n_llm < budget."""
    method_idx = METHOD_IDS[method]
    proposer = LLMProposer(
        space,
        client,
        run_id=run_id,
        seed=seed,
        method_idx=method_idx,
        temperature=temperature,
        with_diagnosis=USES_DIAGNOSIS[method],
    )
    gp = None
    if method == "llm_only":
        if n_llm != budget:
            raise ValueError("llm_only memerlukan n_llm = budget")
    else:
        if gp_settings is None:
            raise ValueError(f"{method} memerlukan pengaturan gp")
        pool_size, ei_xi, penalty_lambda = gp_settings
        gp = GPBOOptimizer(
            space,
            seed,
            method_idx,
            use_feasibility=True,
            pool_size=pool_size,
            ei_xi=ei_xi,
            penalty_lambda=penalty_lambda,
        )
    return LLMStagedOptimizer(proposer, gp, n_llm)
