"""Sequential L/F search, candidate evaluation, and submission lifecycle."""

from dataclasses import asdict
import copy
import difflib
import json
import math
import time
import uuid
from pathlib import Path
from ace.config import SYSTEM_VERSION
from ace.models import (
    Node,
    Evaluation,
    Snapshot,
    ProtocolError,
    canonical,
    digest,
    edge_metadata,
    atomic_json,
)
from ace.policy import SearchPolicy
from ace.generation.feedback import initial_edit, finish_feedback, budget_equivalent, binary_edit
from ace.generation.memory import record_modification, admit, select_memories


class BudgetError(RuntimeError):
    pass


TREE_EVENTS = frozenset({"RUN_START", "PHASE", "SUBMISSION_COMMITTED", "RUN_END"})


def public_observation(record):
    timing = record.report.get("timing", {})
    keys = (
        "epochs",
        "training_plan",
        "resolved_schedule",
        "best_epoch",
        "selected_epoch",
        "best_validation_score",
        "stop_reason",
        "train_seconds",
        "validation_seconds",
        "validation_total_seconds",
        "batch_size",
        "image_size",
        "seed",
        "performance",
        "peak_gpu_bytes",
    )
    return dict(
        fidelity=record.fidelity,
        status=record.status,
        score=record.raw_metric,
        seconds=record.seconds,
        profile={k: timing[k] for k in keys if k in timing},
    )


def sources(snapshot):
    return (
        "\n".join(("# FILE: " + name + "\n" + body for name, body in sorted(snapshot.files.items())))
        if snapshot
        else ""
    )


def preliminary(action, parent, child, inherited=None):
    if action in ("DRAFT", "PROMOTE") or (action == "DEBUG" and inherited):
        return initial_edit(action, inherited=inherited)
    before = parent.files if parent else {}
    after = child.files
    equivalent = before.keys() == after.keys() and all(
        (budget_equivalent(before[k], after[k]) for k in before)
    )
    return initial_edit("IMPROVE", "x=1", "x=1" if equivalent else "x=2")


def repair_evidence(record, generation_failure=None):
    evidence = None
    if record is not None and record.status == "FAILED" and (record.fidelity in ("L", "F")):
        evidence = dict(reason=record.failure_reason, observation=public_observation(record))
        traceback = record.report.get("traceback")
        if isinstance(traceback, str) and traceback:
            evidence["traceback"] = traceback[-24000:]
            evidence["traceback_truncated"] = len(traceback) > 24000
    if generation_failure:
        if evidence is None:
            evidence = copy.deepcopy(generation_failure)
        else:
            evidence["previous_generation_failure"] = copy.deepcopy(generation_failure)
    return evidence


def final_plan(node, protocol, cfg, fidelity="L"):
    if node.status(fidelity) != "VALID":
        return None
    h = node.evaluations[fidelity]
    profile = h.report.get("timing", {})
    epochs = len(profile.get("epochs", []))
    train = profile.get("train_seconds", 0.0)
    validation = profile.get("validation_seconds", 0.0)
    if epochs <= 0 or train <= 0 or validation <= 0:
        return None
    count = protocol.count
    epoch = train / epochs * count("F") / count(fidelity) + validation
    overhead = max(0.0, h.seconds - train - profile.get("validation_total_seconds", validation))
    f_wrap = cfg.time_estimate_safety * (overhead + validation)
    output_reserve = cfg.output_reserve_min_s
    minimum = (
        cfg.time_estimate_safety * epoch * protocol.document["fidelities"]["F"]["schedule"]["min_epochs"]
        + overhead
    )
    return dict(
        epoch_estimate_s=epoch,
        train_epoch_estimate_s=train / epochs * count("F") / count(fidelity),
        validation_estimate_s=validation,
        tail_seconds=f_wrap + output_reserve,
        minimum_training_seconds=minimum,
        F_wrap_seconds=f_wrap,
        output_reserve_seconds=output_reserve,
        profile_fidelity=fidelity,
        profile_node_id=node.node_id,
    )


class Agent:

    def __init__(self, cfg, protocol, generator, evaluator, output, clock=time.monotonic, started=None):
        cfg.validate()
        protocol.validate(cfg)
        self.clock = clock
        self.started = clock() if started is None else started
        self.cfg, self.protocol, self.generator, self.evaluator = (cfg, protocol, generator, evaluator)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.operation_deadline = None
        self.output_reserve = cfg.output_reserve_min_s
        self.full_plans = {}
        self.committed_submission = None
        self.submission_attempts = 0
        self.nodes = {0: Node(0, None, protocol.protocol_id)}
        self.evaluations, self.identities, self.admission_hashes = ({}, {}, {})
        self.phase = "INIT"
        self.event_id = 0
        self.draft_slots_used = self.improve_bundles = self.generation_calls = 0
        self.winner_id = self.last_result = None
        self.records, self.edits, self.proposals = ({}, {}, {})
        self.successes = []
        self.memory_run_id = uuid.uuid4().hex
        self.memory_root = self.output / "coreset"
        self.memory_root.mkdir()
        for name in ("modifications.jsonl", "memory_admissions.jsonl", "successful_changes.jsonl"):
            (self.memory_root / name).touch()
        self.config_hash = digest(asdict(cfg))
        self.policy = SearchPolicy(
            beta=cfg.search_beta,
            kappa=cfg.search_kappa,
            gamma=cfg.search_gamma,
            penalty=cfg.search_penalty,
            c_initial=cfg.c_initial,
            c_final=cfg.c_final,
            force_mid=cfg.search_force_mid,
            force_late=cfg.search_force_late,
            force_probability=cfg.search_force_probability,
            force_modulo=cfg.search_force_modulo,
            recent_window=cfg.search_recent_window,
            seed=cfg.search_seed,
            initial_drafts=cfg.initial_drafts,
            max_drafts=cfg.max_drafts,
            stagnation_threshold=cfg.global_stagnation_threshold,
        )
        for key in vars(self.policy.cfg):
            if hasattr(cfg, key):
                setattr(self.policy.cfg, key, getattr(cfg, key))
        self.policy.configure_clock(0.0, min(cfg.phase1, self.full_deadline), self.full_deadline)
        atomic_json(self.output / "config.json", asdict(cfg))
        atomic_json(self.output / "task_protocol.json", protocol.document)
        self.event("RUN_START")

    @property
    def elapsed(self):
        return self.clock() - self.started

    def event(self, operation, **fields):
        self.event_id += 1
        record = dict(
            event_id=f"{self.event_id:08d}",
            elapsed=self.elapsed,
            phase=self.phase,
            operation=operation,
            budget=self.budget(),
            **fields,
        )
        with (self.output / "events.jsonl").open("a") as f:
            f.write(canonical(record) + "\n")
        if operation in TREE_EVENTS:
            self.persist()

    def check_integrity(self):
        self.protocol.check_integrity()
        if digest(asdict(self.cfg)) != self.config_hash:
            raise ProtocolError("Config mutated")
        for node in self.nodes.values():
            if node.snapshot is None:
                continue
            if digest(node.admission) != self.admission_hashes.get(node.node_id):
                raise ProtocolError("Birth admission metadata mutated")
            if node.snapshot.identity(node.protocol_id) != node.identity:
                raise ProtocolError("Snapshot mutated")
            path = self.output / "snapshots" / str(node.node_id)
            expected = set(node.snapshot.files) | {"snapshot.json"}
            actual = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
            if actual != expected:
                raise ProtocolError("Snapshot files changed")
            for name, content in node.snapshot.files.items():
                if (path / name).is_symlink() or (path / name).read_text() != content:
                    raise ProtocolError("Snapshot file changed")
            if json.loads((path / "snapshot.json").read_text()) != asdict(node.snapshot):
                raise ProtocolError("Snapshot metadata changed")

    def evaluation_key(self, node, fidelity):
        identity = [
            node.snapshot.code_hash,
            node.snapshot.config_hash,
            node.snapshot.init_hash,
            self.protocol.evaluation_identity(fidelity),
        ]
        return digest(identity)

    @property
    def full_deadline(self):
        return self.cfg.total_budget_s - self.output_reserve

    @property
    def deadline(self):
        if self.operation_deadline is not None:
            return min(self.operation_deadline, self.full_deadline)
        if self.phase in ("INIT", "SEARCH"):
            return min(self.cfg.phase1, self.full_deadline)
        return self.cfg.total_budget_s if self.phase == "OUTPUT" else self.full_deadline

    @property
    def remaining_I(self):
        return min(self.cfg.phase1, self.full_deadline) - self.elapsed

    def ranked(self, fidelity):
        return sorted(
            (n for n in self.nodes.values() if n.status(fidelity) == "VALID"),
            key=lambda n: (-n.score(fidelity), n.node_id),
        )

    def may_be_submitted(self, record):
        if record.status == "RUNNING":
            return True
        saved = self.committed_submission
        if saved is not None and saved["evaluation_id"] == record.evaluation_id:
            return True
        if record.status != "VALID":
            return False
        if saved is None:
            return record.fidelity == "F"
        return record.fidelity == "F" and record.score > saved["validation_score"]

    def prune_evaluations(self):
        from ace.execution.runner import prune_evaluation

        best = (self.ranked("F") or self.ranked("L"))[:1]
        kept = {r.evaluation_id for n in best for r in n.evaluations.values()}
        for record in self.evaluations.values():
            if record.evaluation_id not in kept and (not self.may_be_submitted(record)):
                prune_evaluation(self.output / "evaluations" / record.evaluation_id)

    def evaluate_full(self, node, reason):
        if self.phase not in ("FULL", "FULL_SEARCH") or str(node.node_id) not in self.full_plans:
            raise ProtocolError("F requires an execution budget in the full-data stage")
        if node.status("F") != "NOT_RUN":
            raise ProtocolError("Only one F execution per candidate")
        self.check_integrity()
        key = self.evaluation_key(node, "F")
        timeout = min(self.cfg.F_timeout_s, self.deadline - self.elapsed)
        if timeout <= 0:
            raise TimeoutError("No full-data execution time remains")
        record = Evaluation(
            f"e{len(self.evaluations) + 1}", key, node.node_id, "F", reason, started_elapsed=self.elapsed
        )
        node.evaluations["F"] = record
        self.evaluations[key] = record
        folder = self.output / "evaluations" / record.evaluation_id
        folder.mkdir(parents=True)
        request = self.context(
            evaluation_id=record.evaluation_id,
            evaluation_key=key,
            fidelity="F",
            node_id=node.node_id,
            snapshot_directory=str(self.output / "snapshots" / str(node.node_id)),
        )
        request["final_plan"] = self.full_plans[str(node.node_id)]
        atomic_json(folder / "request.json", request)
        with (self.output / "evaluations.jsonl").open("a") as handle:
            handle.write(canonical(asdict(record)) + "\n")
        self.event(
            "EVALUATION_START",
            evaluation_id=record.evaluation_id,
            node_id=node.node_id,
            fidelity="F",
            reason=reason,
            hard_timeout_s=timeout,
        )
        before = self.elapsed
        try:
            report = self.evaluator.evaluate(node, "F", request, timeout, folder)
            self.check_integrity()
            failure = "timeout" if self.elapsed - before > timeout or self.elapsed > self.deadline else None
        except ProtocolError:
            raise
        except Exception as error:
            report = {}
            failure = f"{type(error).__name__}: {error}"
        return self.complete_evaluation(record, report, self.elapsed - before, failure)

    def prepare_submission(self, node, fidelity):
        incumbent = self.committed_submission
        if incumbent is not None and (
            fidelity != "F" or node.score(fidelity) <= incumbent["validation_score"]
        ):
            return False
        timeout = min(self.cfg.output_timeout_s, self.cfg.total_budget_s - self.elapsed)
        if timeout <= 0:
            return False
        record = node.evaluations[fidelity]
        self.submission_attempts += 1
        folder = self.output / f"output_{fidelity}_{node.node_id}_attempt_{self.submission_attempts}"
        folder.mkdir()
        before = self.elapsed
        try:
            self.check_integrity()
            self.protocol.validate_report(record.report, node, fidelity, record.key)
            request = self.context(fidelity=fidelity, node_id=node.node_id)
            request["absolute_monotonic_deadline"] = min(
                self.started + self.cfg.total_budget_s, self.clock() + timeout
            )
            self.event(
                "OUTPUT_START",
                node_id=node.node_id,
                fidelity=fidelity,
                timeout_s=timeout,
                purpose="baseline" if incumbent is None else "replacement",
            )
            from ace.execution.runner import produce_submission

            outcome = produce_submission(
                self.evaluator,
                self.protocol,
                node,
                record,
                request,
                timeout,
                folder,
                self.output / "committed_submission.json",
                self.clock,
                self.started,
                self.started + before,
            )
            return self.accept_submission(node.node_id, fidelity, outcome)
        except ProtocolError:
            raise
        except Exception as error:
            self.event(
                "OUTPUT_FAILED",
                node_id=node.node_id,
                fidelity=fidelity,
                error=str(error),
                retained_node_id=incumbent["node_id"] if incumbent else None,
            )
            return False

    def accept_submission(self, node_id, fidelity, outcome):
        incumbent = self.committed_submission
        if "committed" in outcome:
            self.committed_submission = outcome["committed"]
            self.event(
                "SUBMISSION_COMMITTED",
                node_id=node_id,
                fidelity=fidelity,
                previous_node_id=incumbent["node_id"] if incumbent else None,
            )
            self.prune_evaluations()
            return True
        self.event(
            "OUTPUT_FAILED",
            node_id=node_id,
            fidelity=fidelity,
            error=outcome["error"],
            retained_node_id=incumbent["node_id"] if incumbent else None,
        )
        return False

    def finish_submission(self):
        saved = self.committed_submission
        node = self.nodes[saved["node_id"]]
        fidelity = saved["fidelity"]
        self.winner_id = node.node_id
        return self.finish(
            "COMPLETED",
            search_mode="L_F",
            output_source_fidelity=fidelity,
            output=saved["output"],
            submission_checkpoint=saved["checkpoint"],
            submission_evaluation_id=saved["evaluation_id"],
            training_order=[r.node_id for r in self.evaluations.values() if r.fidelity == "F"],
        )

    def generate_unique(self, operator, parent, deadline):
        failure = None
        fidelity = self.policy.phase
        for attempt in range(self.cfg.generation_attempts):
            self.check_integrity()
            timeout = self.cfg.generation_budget(deadline - self.elapsed)
            if timeout <= 0:
                return None
            self.generation_calls += 1
            folder = self.output / "generation" / str(self.generation_calls)
            folder.mkdir(parents=True)
            previous = parent.evaluations.get(fidelity)
            request = self.context(
                operator=operator,
                parent=asdict(parent.snapshot) if parent.snapshot else None,
                failure_report=repair_evidence(previous, failure),
                attempt=attempt + 1,
                parent_id=parent.node_id,
                fidelity=fidelity,
            )
            request["absolute_monotonic_deadline"] = self.started + deadline
            atomic_json(folder / "request.json", request)
            before = self.elapsed
            self.event(
                "GENERATION_START", operator_name=operator, parent_id=parent.node_id, fidelity=fidelity
            )
            try:
                snapshot = self.generator.generate(request, timeout, folder)
                if self.elapsed > deadline or self.elapsed - before > timeout:
                    raise TimeoutError("Phase generation deadline")
                if not isinstance(snapshot, Snapshot):
                    raise ValueError("No snapshot")
                snapshot.validate()
                if snapshot.identity(self.protocol.protocol_id) in self.identities:
                    raise ValueError("Duplicate snapshot")
                atomic_json(folder / "response.json", asdict(snapshot))
                self.event("GENERATION_END", status="VALID", fidelity=fidelity)
                return snapshot
            except ProtocolError:
                raise
            except Exception as error:
                failure = dict(reason=type(error).__name__, detail=str(error))
                atomic_json(folder / "failure.json", failure)
                self.event("GENERATION_END", status="FAILED", fidelity=fidelity, failure=failure)
        return None

    def physical(self, logical):
        branch = self.policy.branches[logical]
        return self.nodes[int(branch.representative.split(":")[0])] if logical else self.nodes[0]

    def _evaluate(self, choice, node):
        fidelity = self.policy.phase
        self.register_modification(node, choice["action"], fidelity)
        self.policy.set_distance_edge(node.admission)
        if fidelity == "L":
            record = self.evaluate_once(node, "L", choice["action"])
        else:
            parent = self.nodes[node.parent_id] if choice["action"] != "PROMOTE" else None
            self.attempt_full(node, parent)
            record = node.evaluations.get("F")
        self.policy.set_time(self.elapsed)
        if record:
            result = self.policy.observed(
                str(node.node_id) + ":" + fidelity,
                record.status == "VALID",
                record.score,
                self.edits[node.node_id, fidelity],
            )
            self.event("SEARCH_OBSERVATION", observation=result)
        else:
            result = self.policy.cancel("evaluation_not_admitted")
            self.event("SEARCH_ACTION_NOT_EXECUTED", choice=choice, node_id=node.node_id)
            if result:
                self.event("SEARCH_CHAIN_RETURN", observation=result)
        return record

    def search_low(self):
        self.phase = "SEARCH"
        self.event("PHASE")
        self._pump(min(self.cfg.phase1, self.full_deadline))

    def full_search(self):
        self.phase = "FULL_SEARCH"
        self.policy.clock["F_end"] = self.full_deadline
        self.policy.set_time(self.elapsed)
        self.policy.switch()
        self.event("PHASE", search_phase="F")
        self._pump(self.full_deadline)

    def _pump(self, deadline):
        failed_generation_batches = 0
        try:
            while self.elapsed < deadline:
                if self.policy.phase == "F":
                    deadline = min(deadline, self.full_deadline)
                    if self.elapsed >= deadline:
                        break
                self.policy.set_time(self.elapsed)
                before = len(self.policy.returns[self.policy.phase])
                choice = self.policy.choose()
                if len(self.policy.returns[self.policy.phase]) > before:
                    self.event("SEARCH_CHAIN_RETURN", observation=self.policy.returns[self.policy.phase][-1])
                if choice is None:
                    break
                self.event(
                    "SEARCH_SELECTION",
                    choice=choice,
                    comparisons=self.policy.last_trace,
                    c_t=self.policy.coefficient(),
                )
                parent = self.physical(choice["node"])
                action = choice["action"]
                if action == "PROMOTE":
                    node = parent
                else:
                    snapshot = self.generate_unique(action, parent, deadline)
                    if snapshot is None:
                        self.policy.cancel("generation_failed")
                        failed_generation_batches += 1
                        self.event(
                            "SEQUENTIAL_GENERATION_BATCH_FAILED",
                            consecutive_batches=failed_generation_batches,
                            retry_limit=3,
                            remaining_seconds=max(0.0, deadline - self.elapsed),
                        )
                        if failed_generation_batches >= 3 or self.elapsed >= deadline:
                            break
                        continue
                    failed_generation_batches = 0
                    node = self.append_node(
                        snapshot,
                        parent,
                        action,
                        parent.debug_chain_index + 1 if action == "DEBUG" else 0,
                        birth_fidelity=self.policy.phase,
                    )
                    self.policy.generated()
                    if action == "DRAFT":
                        self.draft_slots_used += 1
                    elif action == "IMPROVE":
                        parent.improve_slots_used += 1
                        self.improve_bundles += 1
                    state = node.snapshot.method_config.get("generation", {})
                    self.event(
                        "PROPOSAL_REFERENCES",
                        node_id=node.node_id,
                        memory_usage=state.get("memory_usage", []),
                        draft_reference_usage=state.get("draft_reference_usage", []),
                    )
                record = self._evaluate(choice, node)
                if record is None:
                    break
        finally:
            if self.policy.reservation:
                self.policy.cancel("phase_closed")
            for result in self.policy.close_phase():
                self.event("SEARCH_CHAIN_RETURN", observation=result)

    def budget(self):
        return dict(
            elapsed=self.elapsed,
            phase1_remaining=self.remaining_I,
            phase_deadline=self.deadline,
            total_deadline=self.cfg.total_budget_s,
            total_remaining=self.cfg.total_budget_s - self.elapsed,
        )

    def persist(self):
        state = dict(
            system_version=SYSTEM_VERSION,
            phase=self.phase,
            elapsed=self.elapsed,
            config_hash=self.config_hash,
            algorithm_version=self.cfg.algorithm_version,
            protocol_id=self.protocol.protocol_id,
            event_id=self.event_id,
            nodes={str(i): asdict(v) for i, v in self.nodes.items()},
            draft_slots_used=self.draft_slots_used,
            generation_calls=self.generation_calls,
            winner_id=self.winner_id,
            improve_bundles=self.improve_bundles,
            search_mode="L_F",
            output_reserve_seconds=self.output_reserve,
            full_plans=self.full_plans,
            committed_submission=self.committed_submission,
            submission_attempts=self.submission_attempts,
            tree_search=self.policy.snapshot(),
        )
        atomic_json(self.output / "tree.json", state)

    def context(self, **extra):
        fidelity = "F" if self.phase in ("FULL", "FULL_SEARCH", "OUTPUT") else "L"
        extra.setdefault("fidelity", fidelity)
        request = dict(
            task_protocol=self.protocol.document,
            protocol_id=self.protocol.protocol_id,
            absolute_monotonic_deadline=self.started + self.deadline,
            budget_context=dict(
                **self.budget(),
                phase=self.phase,
                fidelity=fidelity,
                search_mode="L_F",
                phase_deadlines=[self.cfg.phase1, self.cfg.total_budget_s],
                fidelity_counts={f: self.protocol.count(f) for f in ("L", "F")},
                operation_limits_s={f: getattr(self.cfg, f"{f}_timeout_s") for f in ("L", "F")},
                resource_limits=self.protocol.document.get("resource", {}),
                output_reserve_seconds=self.output_reserve,
                execution_deadline=self.deadline,
                remaining_before_output=max(0.0, self.full_deadline - self.elapsed),
            ),
            search_stage="FULL_SEARCH" if self.phase in ("FULL", "FULL_SEARCH") else "LOW_SEARCH",
            **extra,
        )
        request["budget_context"]["allocation"] = "search_tree_sequential_remaining_phase"
        request["budget_context"]["phase1_remaining"] = max(0.0, self.deadline - self.elapsed)
        request["experience_run_id"] = self.memory_run_id
        request["retrieved_memory"] = []

        def observation(record):
            from ace.protocol import file_ref

            row = public_observation(record)
            row["failure_reason"] = record.failure_reason
            path = self.output / "evaluations" / record.evaluation_id / "adapter_response.json"
            if path.is_file():
                row["history_artifact"] = file_ref(path)
            return row

        request["tree_summary"] = [
            dict(
                node_id=n.node_id,
                parent_id=n.parent_id,
                operator=n.operator,
                method=(
                    n.snapshot.method_config.get("generation", {}).get("idea", {}).get("method")
                    if n.snapshot
                    else None
                ),
                observations=[observation(r) for r in n.evaluations.values() if r.fidelity in ("L", "F")],
            )
            for n in self.nodes.values()
            if n.node_id
        ]
        if extra.get("operator") in ("DRAFT", "IMPROVE", "DEBUG"):
            parent = self.nodes[extra.get("parent_id", 0)]
            request["parent_feedback"] = dict(
                candidate_id=parent.node_id,
                comparison_fidelity=fidelity,
                observations=(
                    [public_observation(parent.evaluations[fidelity])]
                    if fidelity in parent.evaluations
                    else []
                ),
                direct_children=[
                    dict(
                        node_id=i,
                        operator=self.nodes[i].operator,
                        observations=[
                            public_observation(r)
                            for r in self.nodes[i].evaluations.values()
                            if r.fidelity == fidelity
                        ],
                        failures=[
                            r.failure_reason
                            for r in self.nodes[i].evaluations.values()
                            if r.fidelity == fidelity and r.status == "FAILED"
                        ],
                    )
                    for i in parent.children
                ],
            )
            if self.protocol.document.get("generator", {}).get("experience_enabled", True):
                previous = parent.evaluations.get(fidelity)
                text = (
                    json.dumps(
                        [previous.failure_reason, previous.report.get("traceback", "")[-12000:]],
                        ensure_ascii=False,
                    )
                    if previous
                    else ""
                )
                if parent.snapshot:
                    text += " " + str(
                        parent.snapshot.method_config.get("generation", {}).get("idea", {}).get("method", "")
                    )
                rows = select_memories(self.successes, fidelity, extra["operator"], text)
                request["retrieved_memory"] = copy.deepcopy(rows)
                for row in request["retrieved_memory"]:
                    if row.get("repair"):
                        repair = row["repair"]
                        repair["failures"] = [
                            dict(
                                node_id=f["node_id"],
                                evaluation_id=f["evaluation_id"],
                                reason=str(f.get("reason") or "Unspecified execution failure")[:500],
                            )
                            for f in repair["failures"]
                        ]
        request["budget_context"]["allocation"] = "single_worker_sequential"
        if extra.get("operator") == "DRAFT":
            fidelity = request["fidelity"]
            nodes = sorted(
                (n for n in self.nodes.values() if n.node_id and n.status(fidelity) == "VALID"),
                key=lambda n: (-n.evaluations[fidelity].score, n.node_id),
            )[: self.cfg.search_draft_topk]
            references = []
            for n in nodes:
                state = n.snapshot.method_config.get("generation", {})
                source = "\n".join(
                    ("# FILE: " + name + "\n" + body for name, body in sorted(n.snapshot.files.items()))
                )
                references.append(
                    dict(
                        node_id=n.node_id,
                        fidelity=fidelity,
                        score=n.evaluations[fidelity].score,
                        idea=copy.deepcopy(state.get("idea", {})),
                        plan=copy.deepcopy(state.get("plan", {})),
                        last_change=copy.deepcopy(state.get("proposal_change", {})),
                        source_excerpt=source[:24000],
                        source_truncated=len(source) > 24000,
                        snapshot_identity=n.identity,
                    )
                )
            request["draft_reference_nodes"] = references
            request["draft_reference_policy"] = (
                "same_phase_raw_validation_topk; reference_only; root_parent; no_weight_reuse"
            )
        return request

    def append_node(self, snapshot, parent, operator, debug_index, *, birth_fidelity="L"):
        snapshot.validate()
        identity = snapshot.identity(self.protocol.protocol_id)
        if identity in self.identities:
            raise ValueError("Exact duplicate snapshot")
        node_id = len(self.nodes)
        node = Node(
            node_id,
            parent.node_id,
            self.protocol.protocol_id,
            parent.depth + 1,
            operator,
            snapshot,
            identity,
            debug_chain_index=debug_index,
            birth_fidelity=birth_fidelity,
        )
        node.admission = edge_metadata(snapshot, parent)
        self.admission_hashes[node_id] = digest(node.admission)
        path = self.output / "snapshots" / str(node_id)
        path.mkdir(parents=True)
        if "snapshot.json" in snapshot.files:
            raise ValueError("Reserved snapshot filename")
        for name, content in snapshot.files.items():
            file = path / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content)
        atomic_json(path / "snapshot.json", asdict(snapshot))
        self.nodes[node_id] = node
        parent.children.append(node_id)
        self.identities[identity] = node_id
        self.event(
            "NODE_CREATED",
            node_id=node_id,
            parent_id=parent.node_id,
            identity=identity,
            admission=node.admission,
        )
        return node

    def _record_evaluation(self, record, report, seconds, failure=None):
        if record.status in ("VALID", "FAILED"):
            return record
        if record.status != "RUNNING":
            raise ProtocolError("Invalid evaluation lifecycle")
        record.seconds = max(0.0, seconds)
        record.report = report or {}
        try:
            if failure:
                raise ValueError(failure)
            raw = self.protocol.validate_report(
                record.report, self.nodes[record.node_id], record.fidelity, record.key
            )
            record.score = self.protocol.metric.score(raw)
            record.raw_metric = raw
            record.status = "VALID"
        except (ValueError, OSError, KeyError, TypeError) as error:
            record.status = "FAILED"
            record.failure_reason = str(error)
            record.score = None
            record.raw_metric = None
        with (self.output / "evaluations.jsonl").open("a") as f:
            f.write(canonical(asdict(record)) + "\n")
        self.event(
            "EVALUATION_END",
            evaluation_id=record.evaluation_id,
            node_id=record.node_id,
            fidelity=record.fidelity,
            status=record.status,
            failure_reason=record.failure_reason,
            seconds=record.seconds,
        )
        pool = self.ranked("F") or self.ranked("L")
        if pool:
            best = pool[0]
            fidelity = "F" if best.status("F") == "VALID" else "L"
            atomic_json(
                self.output / "best_available.json",
                dict(
                    node_id=best.node_id,
                    fidelity=fidelity,
                    evaluation_id=best.evaluations[fidelity].evaluation_id,
                    validation_score=best.score(fidelity),
                    artifacts=best.evaluations[fidelity].report.get("artifacts", {}),
                ),
            )
        self.prune_evaluations()
        return record

    def _review_evaluation(self, record, report, seconds, failure=None):
        key = (record.node_id, record.fidelity)
        already = record.status in ("VALID", "FAILED")
        result = self._record_evaluation(record, report, seconds, failure)
        if already or key not in self.proposals:
            return result
        node = self.nodes[record.node_id]
        parent = self.nodes.get(node.parent_id)
        old = parent.evaluations.get(record.fidelity) if parent else None
        edit = self.edits[key]
        response = {}
        lesson = None
        before = sources(parent.snapshot) if parent and parent.snapshot else ""
        diff = "\n".join(difflib.unified_diff(before.splitlines(), sources(node.snapshot).splitlines(), n=3))
        evidence = dict(
            action=self.proposals[key]["action"],
            modification=self.proposals[key]["modification"],
            source_diff=diff[:48000],
            diff_truncated=len(diff) > 48000,
            preliminary=edit,
            result=public_observation(record),
            failure_reason=record.failure_reason,
            parent=public_observation(old) if old else None,
            validation_analysis=record.report.get("timing", {}).get("validation_analysis"),
            protocol_id=self.protocol.protocol_id,
        )
        repair = None
        if self.proposals[key]["action"] == "DEBUG" and old and (old.status == "FAILED"):
            failures = []
            ancestor = parent
            while ancestor and ancestor.node_id:
                attempt = ancestor.evaluations.get(record.fidelity)
                if not attempt or attempt.status != "FAILED":
                    break
                previous = self.nodes.get(ancestor.parent_id)
                attempted_diff = (
                    "\n".join(
                        difflib.unified_diff(
                            sources(previous.snapshot if previous else None).splitlines(),
                            sources(ancestor.snapshot).splitlines(),
                            n=2,
                        )
                    )
                    if ancestor.operator == "DEBUG"
                    else ""
                )
                failed = repair_evidence(attempt)
                failed["observation"] = {k: v for k, v in failed["observation"].items() if k != "profile"}
                if "traceback" in failed:
                    failed["traceback_truncated"] = len(failed["traceback"]) > 4000 or failed.get(
                        "traceback_truncated", False
                    )
                    failed["traceback"] = failed["traceback"][-4000:]
                failures.append(
                    dict(
                        node_id=ancestor.node_id,
                        evaluation_id=attempt.evaluation_id,
                        attempted_source_diff=attempted_diff[:3000],
                        diff_truncated=len(attempted_diff) > 3000,
                        **failed,
                    )
                )
                if ancestor.operator != "DEBUG":
                    break
                ancestor = self.nodes.get(ancestor.parent_id)
            repair = dict(
                fidelity=record.fidelity,
                failures=list(reversed(failures)),
                repaired_evaluation_id=record.evaluation_id,
                validation_completed=record.status == "VALID",
            )
            evidence["repair"] = repair
        evidence["memory_type"] = "DEBUG" if self.proposals[key]["action"] == "DEBUG" else "IMPROVE"
        timeout = min(120.0, max(0.0, self.deadline - self.elapsed))
        review_needed = (
            bool(repair) and record.status == "VALID"
            if evidence["memory_type"] == "DEBUG"
            else edit["kind"] not in ("DRAFT_EXEMPT", "PROMOTE_EXEMPT")
        )
        if review_needed and timeout > 0 and hasattr(self.generator, "review_change"):
            request = dict(
                evidence=evidence,
                task_protocol=self.protocol.document,
                model=self.protocol.document["generator"].get("model"),
                absolute_monotonic_deadline=self.clock() + timeout,
            )
            try:
                response = self.generator.review_change(
                    request, timeout, self.output / "feedback" / record.evaluation_id
                )
            except Exception as error:
                self.event("CHANGE_REVIEW_UNAVAILABLE", evaluation_id=record.evaluation_id, error=str(error))
        edit, lesson = finish_feedback(response, edit)
        self.edits[key] = edit
        binding = record.report.get("binding", {})
        prior = old.report.get("binding", {}) if old else {}
        bound = all(
            (
                binding.get(k) and binding.get(k) == prior.get(k)
                for k in ("evaluator_sha256", "validation_sha256")
            )
        )
        comparable = dict(
            comparable=bool(bound),
            host_validation_bindings_match=bool(bound),
            evidence=response.get("comparison_evidence", "No review evidence."),
        )
        comparable["repair_protocol_compatible"] = bool(
            repair
            and all(
                (
                    not prior.get(k) or binding.get(k) == prior[k]
                    for k in ("evaluator_sha256", "validation_sha256")
                )
            )
        )
        parent_record = (
            dict(valid=old.status == "VALID", phase=old.fidelity, metric=old.score, maximize=True)
            if old
            else None
        )
        proposal = self.proposals[key]
        proposal = dict(proposal, memory_id=f"M{len(self.successes) + 1:04d}")
        admitted = admit(
            self.memory_root,
            proposal,
            edit,
            record.status == "VALID",
            record.score,
            parent_record,
            comparable,
            lesson,
            repair,
        )
        if (
            review_needed
            and record.status == "VALID"
            and (admitted["status"] == "UNCONFIRMED")
            and (not lesson)
        ):
            from ace.generation.memory import append

            append(
                self.memory_root / "pending_distillation.jsonl",
                dict(
                    evaluation_id=record.evaluation_id,
                    proposal=proposal,
                    evidence=evidence,
                    edit=edit,
                    score=record.score,
                    parent_record=parent_record,
                    comparison=comparable,
                    reason="Distillation unavailable; no successful lesson exposed.",
                ),
            )
            self.event("MEMORY_DISTILL_PENDING", evaluation_id=record.evaluation_id)
        self.records[key] = admitted
        if admitted["status"] == "ADMITTED":
            row = dict(
                admitted,
                id="success_" + record.evaluation_id,
                sequence=len(self.successes) + 1,
                run_id=self.memory_run_id,
                protocol_id=self.protocol.protocol_id,
                kind="evaluation",
                candidate=dict(
                    node_id=node.node_id,
                    parent_id=node.parent_id,
                    branch_id=node.node_id,
                    method=evidence["modification"],
                ),
                facts=dict(fidelity=record.fidelity, lesson=lesson, delta=admitted["delta"]),
            )
            self.successes.append(row)
        self.event(
            "SEARCH_MEMORY",
            node_id=node.node_id,
            fidelity=record.fidelity,
            status=admitted["status"],
            type=admitted["type"],
            edit=edit,
        )
        return result

    def complete_evaluation(self, record, report, seconds, failure=None):
        before = len(self.successes)
        result = self._review_evaluation(record, report, seconds, failure)
        if len(self.successes) > before:
            row = self.successes[-1]
            row["memory_id"] = f"M{row['sequence']:04d}"
            atomic_json(
                self.memory_root / "memory_index.json",
                [
                    dict(
                        memory_id=r["memory_id"],
                        id=r["id"],
                        type=r["type"],
                        node_id=r["node_id"],
                        phase=r["phase"],
                        lesson=r["lesson"],
                    )
                    for r in self.successes
                ],
            )
        return result

    def register_modification(self, node, action, fidelity):
        parent = self.nodes.get(node.parent_id)
        inherited = self.edits.get((parent.node_id, fidelity)) if parent else None
        edit = preliminary(action, parent.snapshot if parent else None, node.snapshot, inherited)
        state = node.snapshot.method_config.get("generation", {})
        plan = (
            state.get("proposal_change", {}).get("rationale")
            or state.get("idea", {}).get("method")
            or "Concrete source diff recorded."
        )
        proposal = record_modification(
            self.memory_root,
            str(node.node_id) + ":" + fidelity,
            action,
            plan,
            sources(node.snapshot),
            str(parent.node_id) + ":" + fidelity if parent else None,
            fidelity,
        )
        self.proposals[node.node_id, fidelity] = proposal
        self.edits[node.node_id, fidelity] = edit
        if action == "IMPROVE":
            from ace.generation.feedback import binary_edit

            parent = self.nodes[node.parent_id]
            self.edits[node.node_id, fidelity] = binary_edit(parent.snapshot.files, node.snapshot.files)

    def evaluate_once(self, node, fidelity, reason):
        if fidelity == "F":
            return self.evaluate_full(node, reason)
        if fidelity != "L":
            raise ProtocolError("Only L and F evaluation are supported")
        self.check_integrity()
        key = self.evaluation_key(node, fidelity)
        if key in self.evaluations:
            existing = self.evaluations[key]
            if existing.status == "RUNNING":
                raise ProtocolError("Attempt already running; no resume")
            if existing.status == "VALID":
                self.protocol.validate_report(existing.report, node, fidelity, key)
            self.event(
                "CACHE_REUSE", node_id=node.node_id, fidelity=fidelity, evaluation_id=existing.evaluation_id
            )
            return existing
        if fidelity in node.evaluations:
            raise ProtocolError("Fidelity key changed for existing attempt")
        if fidelity == "L" and self.phase not in ("INIT", "SEARCH"):
            raise ProtocolError("L outside phase I")
        timeout = min(
            getattr(self.cfg, f"{fidelity}_timeout_s"),
            self.deadline - self.elapsed,
            self.cfg.total_budget_s - self.elapsed,
        )
        if timeout <= 0:
            raise BudgetError("Hard phase deadline reached")
        record = Evaluation(
            f"e{len(self.evaluations) + 1}", key, node.node_id, fidelity, reason, started_elapsed=self.elapsed
        )
        node.evaluations[fidelity] = record
        self.evaluations[key] = record
        folder = self.output / "evaluations" / record.evaluation_id
        folder.mkdir(parents=True)
        request = self.context(
            evaluation_id=record.evaluation_id,
            evaluation_key=key,
            fidelity=fidelity,
            snapshot_directory=str(self.output / "snapshots" / str(node.node_id)),
            node_id=node.node_id,
        )
        atomic_json(folder / "request.json", request)
        with (self.output / "evaluations.jsonl").open("a") as f:
            f.write(canonical(asdict(record)) + "\n")
        self.event(
            "EVALUATION_START",
            evaluation_id=record.evaluation_id,
            node_id=node.node_id,
            fidelity=fidelity,
            reason=reason,
            hard_timeout_s=timeout,
        )
        before = self.elapsed
        try:
            report = self.evaluator.evaluate(node, fidelity, request, timeout, folder)
            self.check_integrity()
            failure = "timeout" if self.elapsed - before > timeout or self.elapsed > self.deadline else None
        except ProtocolError:
            raise
        except TimeoutError:
            report = {}
            failure = "timeout"
        except Exception as error:
            report = {}
            failure = f"infrastructure: {type(error).__name__}: {error}"
        return self.complete_evaluation(record, report, self.elapsed - before, failure)

    def profile_plan(self, node, reference=None):
        source = node if node.status("L") == "VALID" or node.status("F") == "VALID" else reference
        while (
            source and source.node_id and (source.status("L") != "VALID") and (source.status("F") != "VALID")
        ):
            source = self.nodes.get(source.parent_id)
        if not source or not source.node_id:
            pool = self.ranked("F") or self.ranked("L")
            source = pool[0] if pool else None
        if source is None:
            pool = self.ranked("F") or self.ranked("L")
            source = pool[0] if pool else None
        plan = None
        if source is not None:
            fidelity = "F" if source.status("F") == "VALID" else "L"
            plan = final_plan(source, self.protocol, self.cfg, fidelity=fidelity)
        if plan is None:
            plan = dict(
                epoch_estimate_s=1.0,
                train_epoch_estimate_s=1.0,
                validation_estimate_s=1.0,
                minimum_training_seconds=1.0,
                F_wrap_seconds=1.0,
                output_reserve_seconds=self.output_reserve,
                basis="unprofiled bootstrap; measure the first F epoch and validation",
                profile_fidelity=None,
                profile_node_id=None,
            )
        self.output_reserve = max(self.output_reserve, plan["output_reserve_seconds"])
        plan = dict(
            plan,
            tail_seconds=plan["F_wrap_seconds"],
            global_output_reserve_seconds=self.output_reserve,
            profile_is_parent_proxy=source is not None and source.node_id != node.node_id,
        )
        return plan

    def attempt_full(self, node, reference=None):
        plan = self.profile_plan(node, reference)
        self.operation_deadline = min(self.full_deadline, self.elapsed + self.cfg.F_timeout_s)
        self.full_plans[str(node.node_id)] = plan
        self.event(
            "FULL_CANDIDATE_START",
            node_id=node.node_id,
            candidate_deadline=self.operation_deadline,
            remaining_seconds=self.operation_deadline - self.elapsed,
            allocation="sequential_ranked_no_equal_split",
        )
        try:
            if self.deadline - self.elapsed <= 0:
                self.event("FULL_NOT_ADMITTED", node_id=node.node_id, reason="full_deadline_reached")
                return
            self.evaluate_full(node, "FULL_SEARCH" if node.birth_fidelity == "F" else "PROMOTED_FROM_L")
        finally:
            self.operation_deadline = None
        if node.status("F") == "VALID":
            self.prepare_submission(node, "F")

    def submit_best(self):
        self.operation_deadline = None
        self.phase = "OUTPUT"
        self.event("PHASE")
        if self.committed_submission is not None:
            return self.finish_submission()
        choices = self.ranked("F")
        if not choices:
            return self.finish(
                "NO_VALID_F",
                search_mode="L_F",
                output_source_fidelity=None,
                error="No valid full-data checkpoint is available; L weights are not eligible for submission",
            )
        for node in choices:
            if self.prepare_submission(node, "F"):
                return self.finish_submission()
        return self.finish("FINALIZATION_FAILED", search_mode="L_F")

    def finish(self, status, **extra):
        self.phase = status
        result = dict(
            system_version=SYSTEM_VERSION,
            status=status,
            elapsed=self.elapsed,
            winner_id=self.winner_id,
            algorithm_version=self.cfg.algorithm_version,
            L_attempts=sum((n.status("L") in ("VALID", "FAILED") for n in self.nodes.values())),
            F_attempts=sum((n.status("F") != "NOT_RUN" for n in self.nodes.values())),
            draft_slots_used=self.draft_slots_used,
            improve_bundles=self.improve_bundles,
            **extra,
        )
        self.last_result = result
        self.event("RUN_END", status=status)
        atomic_json(self.output / "final_result.json", result)
        return result

    def run(self):
        try:
            self.search_low()
            self.full_search()
            return self.submit_best()
        except (KeyboardInterrupt, SystemExit):
            self.finish("INTERRUPTED", search_mode="L_F")
            raise
        except ProtocolError as error:
            return self.finish("PROTOCOL_CHANGED", error=str(error))
        except Exception as error:
            self.event("SEARCH_STOPPED", error=type(error).__name__ + ": " + str(error))
            return self.submit_best()
