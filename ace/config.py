"""Release defaults, validation, and construction of the L/F task protocol."""

from ace import ROOT

import math
import importlib.metadata
from dataclasses import dataclass, asdict
from pathlib import Path

TASKS = ("usenhance", "isles22", "neurips-cellseg", "topcow-mra-cls", "dentex")
HOURS = 3
L_SHARE = 0.5
CORESET = 0.2
MIN_SECONDS = 150


def checked(hours, l_share, coreset):
    if not (math.isfinite(hours) and hours * 3600 > MIN_SECONDS):
        raise ValueError(f"--hours must give more than {MIN_SECONDS} seconds, not {hours}")
    if not 0 < l_share < 1:
        raise ValueError(f"--lf must be between 0 and 1 (F gets 1 - lf), not {l_share}")
    if not 0 < coreset < 1:
        raise ValueError(f"--coreset must be between 0 and 1, not {coreset}")
    return (hours, l_share, coreset)


def seconds(hours):
    return int(round(hours * 3600))


def percent(fraction):
    return f"{fraction * 100:g}%"


def split_text(l_share):
    return f"{l_share * 100:g}/{(1 - l_share) * 100:g}"


def environment():
    versions = {}
    for name in ["torch", "torchvision", "timm", "monai", "nnunetv2", "transformers", "nibabel"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(
        packages=versions,
        pretrained_weights="Fetch selected public checkpoints through the host asset request; pin revision/hash.",
        installation_policy="Dependencies installed by host in ace; no uncontrolled candidate-side environment mutations.",
    )


def generation_settings(enabled):
    return dict(
        enabled=enabled,
        deepseek_reasoning_effort="low",
        implementation_retry_max_tokens=32768,
        research_enabled=bool(enabled),
    )


SYSTEM_VERSION = "ace"


@dataclass(frozen=True)
class Config:
    algorithm_version: str = "ace"
    search_mode: str = "L_F"
    initial_drafts: int = 3
    max_drafts: int = 5
    global_stagnation_threshold: int = 4
    max_improve_slots: int = 3
    max_depth: int = 500
    debug_limit: int = 20
    generation_attempts: int = 2
    c_initial: float = 1.414
    c_final: float = 0.5
    search_seed: int = 2026
    total_budget_s: float = 10800
    phase_ratios: tuple = (0.5, 0.5)
    time_estimate_safety: float = 1.25
    generation_timeout_s: float | None = None
    L_timeout_s: float = 10800
    F_timeout_s: float = 10800
    output_timeout_s: float = 1800
    output_reserve_min_s: float = 180
    mcts_steps: int = 500
    mcts_max_improve_failure: int = 2
    mcts_back_debug_depth: int = 3
    mcts_num_bugs: int = 1
    mcts_metric_improvement_threshold: float = 0.0001
    search_penalty: float = 0.2
    search_beta: float = 0.3
    search_kappa: float = 1.0
    search_gamma: float = 0.6
    search_force_mid: float = 0.4
    search_force_late: float = 0.8
    search_force_probability: float = 0.5
    search_force_modulo: int = 3
    search_recent_window: int = 4
    search_draft_topk: int = 3

    @property
    def phase1(self):
        return self.phase_ratios[0] * self.total_budget_s

    def generation_budget(self, remaining):
        return (
            max(0.0, remaining)
            if self.generation_timeout_s is None
            else min(self.generation_timeout_s, max(0.0, remaining))
        )

    def validate(self):
        if self.algorithm_version != "ace" or self.search_mode != "L_F":
            raise ValueError("ACE requires single-worker L/F search")
        for key, value in asdict(self).items():
            if (
                isinstance(value, (int, float))
                and (not isinstance(value, bool))
                and (not math.isfinite(value))
            ):
                raise ValueError(f"Nonfinite configuration value: {key}")
        for key in (
            "initial_drafts",
            "max_drafts",
            "global_stagnation_threshold",
            "max_improve_slots",
            "max_depth",
            "debug_limit",
            "generation_attempts",
            "mcts_steps",
            "mcts_max_improve_failure",
            "mcts_back_debug_depth",
            "mcts_num_bugs",
            "search_force_modulo",
            "search_recent_window",
            "search_draft_topk",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"Positive integer required: {key}")
        for key in ("search_seed",):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"Nonnegative integer required: {key}")
        for key in (
            "total_budget_s",
            "L_timeout_s",
            "F_timeout_s",
            "output_timeout_s",
            "output_reserve_min_s",
            "time_estimate_safety",
        ):
            if type(getattr(self, key)) not in (int, float) or getattr(self, key) <= 0:
                raise ValueError(f"Positive duration/factor required: {key}")
        if self.generation_timeout_s is not None and (
            type(self.generation_timeout_s) not in (int, float) or self.generation_timeout_s <= 0
        ):
            raise ValueError("generation_timeout_s must be positive or None")
        if (
            len(self.phase_ratios) != 2
            or not all((0 < r < 1 for r in self.phase_ratios))
            or (not math.isclose(sum(self.phase_ratios), 1.0, rel_tol=0, abs_tol=1e-12))
        ):
            raise ValueError("L/F shares must be positive and sum to one")
        if not 0 <= self.c_final <= self.c_initial or self.initial_drafts > self.max_drafts:
            raise ValueError("Invalid exploration coefficient or draft limit")
        if not (
            0 <= self.search_penalty < 1
            and self.search_beta >= 0
            and (self.search_kappa > 0)
            and (0 < self.search_gamma <= 1)
        ):
            raise ValueError("Invalid reward parameters")
        if not (
            0 <= self.search_force_mid <= self.search_force_late <= 1
            and 0 <= self.search_force_probability <= 1
        ):
            raise ValueError("Invalid chain return thresholds")
        if self.mcts_metric_improvement_threshold < 0 or self.debug_limit < self.mcts_back_debug_depth:
            raise ValueError("Invalid improvement threshold or debug limit")
        if self.time_estimate_safety < 1:
            raise ValueError("Invalid time estimator parameters")


def configure(document, seconds, penalty=0.2, *, l_share=L_SHARE, coreset=CORESET):
    checked(seconds / 3600, l_share, coreset)
    cfg = Config(
        total_budget_s=seconds,
        L_timeout_s=seconds,
        F_timeout_s=seconds,
        phase_ratios=(l_share, 1 - l_share),
        search_penalty=penalty,
    )
    cfg.validate()
    document.update(
        system_version=SYSTEM_VERSION,
        search_mode="L_F",
    )
    generator = document["generator"]
    generator.setdefault("generation", {}).update(
        generation_settings(True),
        knowledge_navigation="online-research-cache-v1",
        data_inspection="on-demand-training-v1",
        validation_planning="cost-aware-v1",
        check_policy="candidate-once-v1",
        api_call_timeout_s=600,
        module_check_timeout_s=180,
        require_distinct_drafts=True,
        require_memory_citations=True,
        code_generation_max_tokens=32768,
        implementation_retry_max_tokens=65536,
        training_loop="agent-owned-v1",
    )
    from ace.execution.training import agent_final_schedule
    from ace.execution.runner import AGENT_CURRICULUM_CONTRACT

    document["fidelities"]["F"]["schedule"] = agent_final_schedule()
    contract = (ROOT / "prompts/agent_training_contract.txt").read_text()
    document["task"]["output_format"] = (
        contract
        + "\n"
        + AGENT_CURRICULUM_CONTRACT
        + f"\nSearch uses {split_text(l_share)} L/F wall-clock budgets and {percent(coreset)} coresets. Generation, entry checks, data preparation, training and prediction share the total deadline. Each API call is capped at 600 seconds; the fixed entry check is capped at 180 seconds. Return a complete solution.py; executable failures become failed candidates for DEBUG. F trains from fresh declared initialization using the checked training plan and restores the best validation checkpoint. Submit only valid F checkpoints. Preserve the best committed F submission across later failures and timeouts. Report NO_VALID_F if no F evaluation succeeds. After a valid F result, finish submission prediction before preparing the next candidate. Candidate generation, training and prediction run sequentially. Keep the 180-second terminal buffer. Test grading is terminal and never guides search."
    )
    return (cfg, document)
