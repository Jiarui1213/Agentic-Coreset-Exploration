"""Timed UCT, conditional chain returns, and full-data diversity rewards."""

import copy, math, random
from dataclasses import dataclass, field, asdict
from types import SimpleNamespace
from ace.models import distance

VERSION = "ace"


@dataclass
class State:
    node_id: int
    parent_id: int | None
    depth: int = 0
    status: str = "ROOT"
    score: float | None = None
    children: list = field(default_factory=list)
    visits: int = 0
    total_reward: float = 0.0
    terminal: bool = False
    local_best_id: int = 0
    improve_failure_depth: int = 0
    continue_improve: bool = False
    debug_success: bool = False
    debug_depth: int = 0


@dataclass
class Branch:
    id: int
    parent: int | None
    low_id: str | None = None
    low_score: float | None = None
    low_valid: bool = False
    representative: str | None = None
    prior: float = 1.0
    f_status: str = "NOT_RUN"
    f_score: float | None = None
    attempted: bool = False
    n: int = 0
    w: float = 0.0
    own_n: int = 0
    own_w: float = 0.0
    improves: int = 0
    debugs: int = 0
    depth: int = 0
    debug_depth: int = 0
    terminal: bool = False
    local_best: float | None = None
    stagnation: int = 0


class LowTree:

    def __init__(self, cfg):
        self.cfg = cfg
        self.nodes = {0: State(0, None)}
        self.cursor = 0
        self.best_score = None
        self.completed_steps = 0
        self.backpropagations = 0

    def snapshot(self):
        return dict(
            parallel_search_num=1,
            completed_steps=self.completed_steps,
            backpropagations=self.backpropagations,
            cursor=self.cursor,
            best_score=self.best_score,
            nodes={str(i): asdict(v) for i, v in self.nodes.items()},
        )


def settings():
    return SimpleNamespace(
        initial_drafts=5,
        max_improve_slots=3,
        mcts_num_bugs=1,
        mcts_steps=500,
        c_initial=1.414,
        c_final=0.5,
        max_depth=500,
        mcts_metric_improvement_threshold=0.0001,
        mcts_max_improve_failure=3,
        mcts_back_debug_depth=3,
        debug_limit=20,
    )


class SearchPolicy:
    """ACE L/F search: conditional chains, timed UCT, and genealogy diversity."""

    version = "ace"
    return_after_valid_full = True

    def __init__(
        self,
        beta=0.3,
        kappa=1.0,
        gamma=0.6,
        penalty=0.2,
        c_initial=1.414,
        c_final=0.5,
        force_mid=0.4,
        force_late=0.8,
        force_probability=0.5,
        force_modulo=3,
        recent_window=4,
        seed=42,
        initial_drafts=3,
        max_drafts=5,
        stagnation_threshold=4,
    ):
        if not math.isfinite(beta) or beta < 0 or (not math.isfinite(kappa)) or (kappa <= 0):
            raise ValueError("beta must be nonnegative; kappa must be positive")
        if not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError("gamma must be finite and in (0, 1]")
        self.beta, self.kappa, self.gamma = (beta, kappa, gamma)
        self.cfg = settings()
        self.low = LowTree(self.cfg)
        self.branches = {0: Branch(0, None)}
        self.ids = {}
        self.phase = "L"
        self.best_f = None
        self.f_steps = 0
        self.cursor = None
        self.chain_origin = None
        self.seed_done = False
        self.last_trace = []
        if not math.isfinite(penalty) or not 0 <= penalty < 1:
            raise ValueError("penalty must be in [0,1)")
        if not 0 <= c_final <= c_initial or not math.isfinite(c_initial):
            raise ValueError("require finite 0 <= c_final <= c_initial")
        self.penalty, self.c_initial, self.c_final = (penalty, c_initial, c_final)
        self.observations = {}
        self.returns = {"L": [], "F": []}
        self.clock = dict(now=0.0, L_start=0.0, L_end=1.0, F_start=1.0, F_end=2.0)
        self.pending_edit = dict(budget_only=False, kind="NEUTRAL")
        self.frozen_l_bounds = None
        self.low_own = {0: dict(n=0, w=0.0)}
        if not (0 <= force_mid <= force_late <= 1 and 0 <= force_probability <= 1):
            raise ValueError("Invalid chain time thresholds/probability")
        if any((type(v) is not int or v < 1 for v in (force_modulo, recent_window))):
            raise ValueError("Invalid chain count/window")
        self.chain_config = dict(
            force_mid=force_mid,
            force_late=force_late,
            force_probability=force_probability,
            force_modulo=force_modulo,
            recent_window=recent_window,
            seed=seed,
        )
        self.rng = random.Random(seed)
        self.chain_states = {"L": {}, "F": {}}
        self.failure_counts = {"L": {}, "F": {}}
        self.branch_counts = {"L": {}, "F": {}}
        self.recent = {"L": [], "F": []}
        self.active_origin = None
        self.pending_return = None
        self.cfg.initial_drafts = initial_drafts
        self.max_drafts = max_drafts
        self.stagnation_threshold = stagnation_threshold
        self.drafts_created = 0
        self.best_observed = {"L": None, "F": None}
        self.stale_valid = {"L": 0, "F": 0}
        self._selecting = False
        self.distance_edges = {0: dict(edge_weight=0, weighted_depth=0, reason="root")}
        self.pending_distance_edge = None
        self.f_completed = []
        self.reservation = None
        self.draft_created = False

    def children(self, i):
        return [b.id for b in self.branches.values() if b.parent == i]

    def available(self, i, memo):
        if i not in memo:
            memo[i] = bool(self.own_action(i)) or any((self.available(j, memo) for j in self.children(i)))
        return memo[i]

    def has_low(self, i, memo):
        if i not in memo:
            memo[i] = self.own_action(i) == "PROMOTE" or any(
                (self.has_low(j, memo) for j in self.children(i))
            )
        return memo[i]

    def action_kinds(self, i, memo):
        if i not in memo:
            action = self.own_action(i)
            kinds = {action} if action is not None else set()
            for j in self.children(i):
                kinds |= self.action_kinds(j, memo)
            memo[i] = kinds
        return memo[i]

    def configure_clock(self, started, l_end, f_end):
        if not started < l_end < f_end:
            raise ValueError("invalid phase clock")
        self.clock = dict(now=started, L_start=started, L_end=l_end, F_start=l_end, F_end=f_end)

    def set_time(self, now):
        if not math.isfinite(now):
            raise ValueError("nonfinite clock")
        self.clock["now"] = now

    def coefficient(self):
        c = self.clock
        start, end = (c[self.phase + "_start"], c[self.phase + "_end"])
        fraction = min(1.0, max(0.0, (c["now"] - start) / max(1e-09, end - start)))
        return self.c_final + (self.c_initial - self.c_final) * (1 - fraction**3)

    def set_edit(self, edit):
        if type(edit.get("budget_only")) is not bool:
            raise ValueError("budget_only must be a bool")
        self.pending_edit = copy.deepcopy(edit)

    def bounds(self, phase):
        values = [o["score"] for o in self.observations.values() if o["phase"] == phase and o["valid"]]
        return [min(values), max(values)] if values else None

    def reward(self, observation_id):
        o = self.observations[observation_id]
        if not o["valid"]:
            return -1.0
        bounds = self.frozen_l_bounds if o["phase"] == "L" and self.phase == "F" else self.bounds(o["phase"])
        lo, hi = bounds
        g = 0.5 if hi == lo else (o["score"] - lo) / (hi - lo)
        return g * (1 - self.penalty * int(o["edit"]["budget_only"]))

    def reweight(self, phase):
        if phase == "L":
            self.low_own = {i: dict(n=0, w=0.0) for i in self.low.nodes}
            for n in self.low.nodes.values():
                n.visits = 0
                n.total_reward = 0.0
            for event in self.returns["L"]:
                reward = self.reward(event["observation"])
                for i in event["path"]:
                    self.low.nodes[i].visits += 1
                    self.low.nodes[i].total_reward += reward
                for i in event["own_ids"]:
                    self.low_own[i]["n"] += 1
                    self.low_own[i]["w"] += reward
        else:
            for b in self.branches.values():
                b.n = 0
                b.w = 0.0
                b.own_n = 0
                b.own_w = 0.0
            for event in self.returns["F"]:
                reward = self.reward(event["observation"])
                for i in event["path"]:
                    self.branches[i].n += 1
                    self.branches[i].w += reward
                for i in event["own_ids"]:
                    self.branches[i].own_n += 1
                    self.branches[i].own_w += reward

    def add_low(self, observation_id, parent, valid, score):
        if self.phase != "L":
            raise ValueError("L observation outside L phase")
        if observation_id in self.ids:
            raise ValueError("Duplicate observation")
        p = self.low.nodes[parent]
        if self._low_action(parent) is None:
            raise ValueError("Parent expansion exhausted")
        if valid and (type(score) not in (int, float) or not math.isfinite(score)):
            raise ValueError("Invalid score")
        if not valid and score is not None:
            raise ValueError("Invalid failed score")
        action = self._low_action(parent)
        i = len(self.branches)
        node = State(
            i,
            parent,
            depth=p.depth + 1,
            status="VALID" if valid else "FAILED",
            score=score,
            debug_depth=p.debug_depth + 1 if p.status == "FAILED" else 0,
        )
        node.terminal = node.depth >= self.cfg.max_depth or (
            not valid and node.debug_depth >= self.cfg.debug_limit
        )
        self.low.nodes[i] = node
        p.children.append(i)
        self.branches[i] = Branch(
            i,
            parent,
            low_id=observation_id,
            representative=observation_id,
            low_valid=valid,
            low_score=score,
            depth=node.depth,
        )
        self.ids[observation_id] = i
        if valid:
            self.low.best_score = score if self.low.best_score is None else max(self.low.best_score, score)
        self.low.completed_steps += 1
        self.low.backpropagations += 1
        return self._record_round(observation_id, "L", valid, score, i, parent, action)

    def _low_available(self, i, memo):
        if i not in memo:
            memo[i] = bool(self._low_action(i)) or any(
                (self._low_available(j, memo) for j in self.low.nodes[i].children)
            )
        return memo[i]

    def observe_full(self, choice, observation_id, valid, score):
        if self.phase != "F":
            raise ValueError("F observation outside F phase")
        if observation_id in self.observations:
            raise ValueError("Duplicate observation")
        if valid and (type(score) not in (int, float) or not math.isfinite(score)):
            raise ValueError("Invalid score")
        if not valid and score is not None:
            raise ValueError("Invalid failed score")
        parent = choice["node"]
        action = choice["action"]
        p = self.branches[parent]
        if action == "PROMOTE":
            if not p.attempted or p.f_status != "NOT_RUN":
                raise ValueError("Invalid promotion lifecycle")
            i = parent
            b = p
        else:
            i = len(self.branches)
            b = Branch(
                i,
                parent,
                representative=observation_id,
                depth=p.depth + 1,
                debug_depth=p.debug_depth + 1 if action == "DEBUG" else 0,
            )
            self.branches[i] = b
        b.f_status = "VALID" if valid else "FAILED"
        b.f_score = score
        b.representative = observation_id
        b.terminal = b.depth >= self.cfg.max_depth or (not valid and b.debug_depth >= self.cfg.debug_limit)
        self.ids[observation_id] = i
        self.f_steps += 1
        if valid:
            self.best_f = score if self.best_f is None else max(self.best_f, score)
        return self._record_round(observation_id, "F", valid, score, i, parent, action)

    def progress(self):
        c = self.clock
        return min(
            1.0,
            max(
                0.0,
                (c["now"] - c[self.phase + "_start"])
                / max(1e-09, c[self.phase + "_end"] - c[self.phase + "_start"]),
            ),
        )

    def _return(self, identity, node, origin, reason):
        if any((e["observation"] == identity for e in self.returns[self.phase])):
            raise ValueError("Evaluation already returned")
        path = []
        i = node
        while i is not None:
            path.append(i)
            self.failure_counts[self.phase][i] = 0
            i = self.branches[i].parent
        self.returns[self.phase].append(
            dict(
                observation=identity,
                path=path,
                origin=origin,
                own_ids=[origin] if origin is not None else [],
                reason=reason,
            )
        )
        self.reweight(self.phase)
        self.low.backpropagations = len(self.returns["L"])
        self.low.cursor = 0
        self.cursor = None
        self.chain_origin = None
        self.active_origin = None
        self.pending_return = None
        return path

    def _root_uct(self):
        if self.phase == "F":
            self.cursor = None
            choice = self._choose_full()
            return choice if choice and choice["action"] != "DRAFT" else None
        available = {}

        def descend(i):
            n = self.low.nodes[i]
            action = self._low_action(i)
            rows = []
            if i and action:
                rows.append(dict(node=i, action=action, own=True, **self._low_priority(i, n.visits, True)))
            for j in n.children:
                if self._low_available(j, available):
                    rows.append(
                        dict(node=j, action="DESCEND", own=False, **self._low_priority(j, n.visits, False))
                    )
            if not rows:
                return None
            chosen = max(rows, key=lambda r: (r["priority"], -r["node"]))
            self.last_trace.append(dict(parent=i, rows=rows, chosen=chosen))
            return (
                dict(node=i, action=action, reason="L_ROOT_UCT") if chosen["own"] else descend(chosen["node"])
            )

        return descend(0)

    def choose(self):
        if self.reservation is not None:
            raise ValueError("A search action is already pending")
        self.last_trace = []
        if self.phase == "L" and self.low.completed_steps >= self.cfg.mcts_steps:
            return None
        self._selecting = True
        try:
            if self.phase == "L" and self.drafts_created < self.cfg.initial_drafts:
                choice = dict(node=0, action="DRAFT", reason="INITIAL_DRAFT_BATCH")
            elif (
                self.drafts_created < self.max_drafts
                and self.stale_valid[self.phase] >= self.stagnation_threshold
            ):
                self.finish_chain("global_stagnation_new_draft")
                choice = dict(node=0, action="DRAFT", reason="GLOBAL_VALID_STAGNATION")
            else:
                cursor = self.low.cursor if self.phase == "L" else self.cursor
                action = (
                    (self._low_action(cursor) if self.phase == "L" else self.own_action(cursor))
                    if cursor
                    else None
                )
                if action in ("IMPROVE", "DEBUG"):
                    choice = dict(node=cursor, action=action, reason=self.phase + "_LOCAL_CHAIN")
                else:
                    self.finish_chain("expansion_exhausted")
                    choice = self._root_uct()
            if choice:
                if not self.active_origin and choice["reason"] not in ("L_LOCAL_CHAIN", "F_LOCAL_CHAIN"):
                    self.active_origin = choice["node"]
                self.reservation = copy.deepcopy(choice)
                self.draft_created = False
                if choice["action"] == "DRAFT" and choice["reason"] != "INITIAL_DRAFT_BATCH":
                    self.stale_valid[self.phase] = 0
                if self.phase == "F":
                    self._reserve_full(choice)
            for step in self.last_trace:
                for row in step["rows"]:
                    if not math.isfinite(row["priority"]):
                        row.update(priority=None, exploration=None, unvisited_priority=True)
            return copy.deepcopy(choice)
        finally:
            self._selecting = False

    def generated(self):
        if self.reservation is None:
            raise ValueError("No pending candidate generation")
        if self.reservation["action"] == "DRAFT" and (not self.draft_created):
            self.drafts_created += 1
            self.draft_created = True

    def cancel(self, reason="generation_failed"):
        result = self.finish_chain(reason)
        self.reservation = None
        self.draft_created = False
        return result

    def observed(self, identity, valid, score, edit):
        choice = self.reservation
        if not choice:
            raise ValueError("Observation has no reservation")
        self.set_edit(edit)
        result = (
            self.add_low(identity, choice["node"], valid, score)
            if self.phase == "L"
            else self.observe_full(choice, identity, valid, score)
        )
        self.reservation = None
        self.draft_created = False
        if valid:
            best = self.best_observed[self.phase]
            improved = best is None or score > best
            self.stale_valid[self.phase] = 0 if improved else self.stale_valid[self.phase] + 1
            self.best_observed[self.phase] = score if improved else best
        result.update(search_version=self.version, global_stale_valid=self.stale_valid[self.phase])
        return result

    def close_phase(self):
        result = self.cancel(self.phase + "_phase_end")
        return [result] if result else []

    def set_distance_edge(self, metadata):
        self.pending_distance_edge = copy.deepcopy(metadata)

    def genealogy_distance(self, left, right):
        return distance(
            lambda i: self.branches[i].parent, lambda i: self.distance_edges[i]["weighted_depth"], left, right
        )

    def expandable(self, i):
        found = [i] if self.own_action(i) else []
        for child in self.children(i):
            found.extend(self.expandable(child))
        return found

    def finish_chain(self, reason="phase_end"):
        if self.pending_return is None:
            return None
        identity, node, origin = self.pending_return
        path = self._return(identity, node, origin, reason)
        return dict(
            observation=identity,
            node=node,
            phase=self.phase,
            reason=reason,
            reward=self.reward(identity),
            returned_to_root=True,
            backpropagated_ids=path,
            search_version=self.version,
        )

    def _record_round(self, identity, phase, valid, score, node, parent, action):
        if node not in self.distance_edges:
            edge = self.pending_distance_edge
            if not edge or edge.get("edge_weight") not in (0, 1):
                raise ValueError("Missing weighted genealogy birth evidence")
            if (
                edge.get("weighted_depth")
                != self.distance_edges[parent]["weighted_depth"] + edge["edge_weight"]
            ):
                raise ValueError("Inconsistent weighted genealogy depth")
            self.distance_edges[node] = edge
        self.pending_distance_edge = None
        best = self.chain_states[phase].get(parent, {}).get("best")
        if best is not None:
            self.failure_counts[phase].setdefault(best, 0)
        if identity in self.observations:
            raise ValueError("Duplicate evaluation identity")
        edit = copy.deepcopy(self.pending_edit)
        self.observations[identity] = dict(phase=phase, valid=valid, score=score, edit=edit)
        states = self.chain_states[phase]
        failures = self.failure_counts[phase]
        best = states.get(parent, {}).get("best") if action not in ("DRAFT", "PROMOTE") else None
        old_score = states[best]["score"] if best is not None else None
        states[node] = dict(best=best, score=score, observation=identity)
        failures.setdefault(node, 0)
        branch = node
        while self.branches[branch].parent not in (None, 0):
            branch = self.branches[branch].parent
        counts = self.branch_counts[phase]
        counts[branch] = counts.get(branch, 0) + 1
        self.recent[phase].append(identity)
        window = self.recent[phase][-self.chain_config["recent_window"] :]
        recent_scores = [self.observations[k]["score"] for k in window if self.observations[k]["valid"]]
        recent_best = valid and bool(recent_scores) and (score >= max(recent_scores))
        progress = self.progress()
        draw = None
        force = False
        if progress >= self.chain_config["force_late"]:
            draw = self.rng.random()
            force = draw < self.chain_config["force_probability"]
        elif progress >= self.chain_config["force_mid"]:
            force = counts[branch] % self.chain_config["force_modulo"] == 0
        protected = force and recent_best
        reason = "continue"
        returned = False
        terminal = False
        n = self.low.nodes[node] if phase == "L" else self.branches[node]
        if n.depth >= self.cfg.max_depth:
            returned = terminal = True
            reason = "depth_limit"
        elif not valid and n.debug_depth >= self.cfg.debug_limit:
            returned = terminal = True
            reason = "debug_limit"
        elif action == "DRAFT" and phase == "L":
            returned = True
            reason = "initial_draft_boundary"
        elif phase == "F" and valid and self.return_after_valid_full:
            returned = True
            reason = "full_evaluation_boundary"
        elif action == "PROMOTE":
            returned = valid
            reason = "promotion_boundary" if valid else "promotion_failed_debug"
        elif force and (not protected):
            returned = True
            reason = "force_late" if progress >= self.chain_config["force_late"] else "force_mid"
        elif valid:
            if old_score is not None and score - old_score < self.cfg.mcts_metric_improvement_threshold:
                failures[best] += 1
                if failures[best] >= self.cfg.mcts_max_improve_failure:
                    returned = terminal = True
                    reason = "local_plateau"
        elif n.debug_depth >= self.cfg.mcts_back_debug_depth:
            returned = True
            reason = "debug_backtrack"
        if valid and (
            old_score is None
            or score - old_score >= self.cfg.mcts_metric_improvement_threshold
            or (reason.startswith("force_") and score > old_score)
        ):
            states[node]["best"] = node
        n.terminal = terminal
        if phase == "L":
            n.continue_improve = not returned
            n.local_best_id = states[node]["best"] or 0
        origin = self.active_origin if self.active_origin is not None else parent
        self.pending_return = (identity, node, origin)
        path = self._return(identity, node, origin, reason) if returned else []
        if not returned:
            self.reweight(phase)
            self.low.backpropagations = len(self.returns["L"])
            self.active_origin = origin
            if phase == "L":
                self.low.cursor = node
            else:
                self.cursor = node
        self.pending_edit = dict(budget_only=False, kind="NEUTRAL")
        result = dict(
            node=node,
            action=action,
            status="VALID" if valid else "FAILED",
            score=score,
            reward=self.reward(identity) if returned else None,
            node_reward=self.reward(identity),
            returned_to_root=returned,
            reason=reason,
            backpropagated_ids=path,
            normalization_bounds=self.bounds(phase),
            edit=edit,
            search_version=VERSION,
            c_t=self.coefficient(),
            phase_progress=progress,
            branch=branch,
            branch_node_count=counts[branch],
            force_triggered=force,
            recent_best_protected=protected,
            late_random_draw=draw,
        )
        if phase == "F":
            self.f_completed.append(node)
        return result

    def _low_action(self, i):
        if self._selecting and i == 0:
            return None
        if i == 0:
            return "DRAFT"
        n = self.low.nodes[i]
        if n.terminal or n.depth >= self.cfg.max_depth:
            return None
        limit = self.cfg.mcts_num_bugs if n.status == "FAILED" else self.cfg.max_improve_slots
        if n.status == "FAILED" and n.debug_depth >= self.cfg.debug_limit:
            return None
        if len(n.children) >= limit:
            return None
        return "DEBUG" if n.status == "FAILED" else "IMPROVE"

    def own_action(self, i):
        b = self.branches[i]
        if i == 0 or b.terminal or b.depth >= self.cfg.max_depth:
            return None
        if b.low_valid and (not b.attempted):
            return "PROMOTE"
        if b.f_status == "VALID" and b.improves < self.cfg.max_improve_slots:
            return "IMPROVE"
        if b.f_status == "FAILED" and b.debugs < 1 and (b.debug_depth < self.cfg.debug_limit):
            return "DEBUG"
        return None

    def _low_priority(self, i, parent_n, own):
        n = self.low.nodes[i]
        count = self.low_own[i]["n"] if own else n.visits
        if count == 0:
            return dict(q=0.0, n=0, w=0.0, exploration=math.inf, priority=math.inf, base_c=self.coefficient())
        count, total = (self.low_own[i]["n"], self.low_own[i]["w"]) if own else (n.visits, n.total_reward)
        if count <= 0:
            raise ValueError("Completed L nodes require an actual observation")
        q = total / count
        c = self.coefficient()
        exploration = c * math.sqrt(math.log(max(1, parent_n)) / count)
        return dict(q=q, n=count, w=total, exploration=exploration, priority=q + exploration, base_c=c)

    def priority(self, i, parent_n, own=False, low=False, promotion_only=False):
        b = self.branches[i]
        n, w = (b.own_n, b.own_w) if own else (b.n, b.w)
        q = (self.kappa * b.prior + w) / (self.kappa + n)
        c = self.coefficient()
        multiplier = self.gamma if promotion_only else 1.0
        explore = multiplier * c * math.sqrt(math.log1p(parent_n) / (1 + n))
        bonus = self.beta * int(low) / (1 + n)
        row = dict(
            q=q,
            exploration=explore,
            l_bonus=bonus,
            priority=q + explore + bonus,
            n=n,
            w=w,
            prior=b.prior,
            has_unverified_low=low,
            promotion_only=promotion_only,
            exploration_multiplier=multiplier,
            base_c=c,
        )
        b = self.branches[i]
        if i and b.low_id is None:
            count, total = (b.own_n, b.own_w) if own else (b.n, b.w)
            row["q"] = total / count if count else self.reward(b.representative)
            row["prior"] = None
            row["priority"] = row["q"] + row["exploration"] + row["l_bonus"]
        distances = (
            {
                j: min((self.genealogy_distance(j, s) for s in self.f_completed))
                for j in ([i] if own else self.expandable(i))
            }
            if self.f_completed
            else {}
        )
        d = max(distances.values()) if distances else 1.0
        factor = (1 + d) / 2
        quality = min(row["q"], 0.0) + max(row["q"], 0.0) * factor
        row.update(
            diversity_distance=d,
            diversity_factor=factor,
            diversity_candidates=distances,
            quality_after_discount=quality,
            priority=quality + row["exploration"] + row["l_bonus"],
        )
        return row

    def _choose_full(self):
        self.last_trace = []
        if not self.seed_done:
            pool = [b for b in self.branches.values() if self.own_action(b.id) == "PROMOTE"]
            if pool:
                best = max(pool, key=lambda b: (b.low_score, -b.id))
                return dict(action="PROMOTE", node=best.id, reason="INITIAL_BEST_L_F_ANCHOR")
            self.seed_done = True
        if self.cursor is not None:
            action = self.own_action(self.cursor)
            if action in ("IMPROVE", "DEBUG"):
                return dict(action=action, node=self.cursor, reason="F_LOCAL_CHAIN")
            self.cursor = None
        available, low, kinds = ({}, {}, {})

        def descend(i):
            rows = []
            action = self.own_action(i)
            if action:
                rows.append(
                    dict(
                        node=i,
                        action=action,
                        own=True,
                        **self.priority(
                            i,
                            self.branches[i].n,
                            own=True,
                            low=action == "PROMOTE",
                            promotion_only=action == "PROMOTE",
                        ),
                    )
                )
            for j in self.children(i):
                if self.available(j, available):
                    rows.append(
                        dict(
                            node=j,
                            action="DESCEND",
                            own=False,
                            **self.priority(
                                j,
                                self.branches[i].n,
                                low=self.has_low(j, low),
                                promotion_only=self.action_kinds(j, kinds) == {"PROMOTE"},
                            ),
                        )
                    )
            if not rows:
                return None

            def key(row):
                b = self.branches[row["node"]]
                return (row["priority"], b.low_score if b.low_score is not None else -math.inf, -b.id)

            chosen = max(rows, key=key)
            self.last_trace.append(dict(parent=i, rows=rows, chosen=chosen))
            if chosen["own"]:
                return dict(action=chosen["action"], node=i, reason="F_TREE_UCT")
            return descend(chosen["node"])

        return descend(0) or dict(action="DRAFT", node=0, reason="F_TREE_EXHAUSTED")

    def _reserve_full(self, choice):
        i, action = (choice["node"], choice["action"])
        if self.phase == "L":
            return
        if choice["reason"] != "F_LOCAL_CHAIN":
            self.chain_origin = i
        b = self.branches[i]
        if action == "PROMOTE":
            if b.attempted:
                raise ValueError("Duplicate promotion")
            b.attempted = True
            self.seed_done = True
        elif action == "IMPROVE":
            b.improves += 1
        elif action == "DEBUG":
            b.debugs += 1

    def switch(self):
        if self.reservation is not None:
            raise ValueError("Cannot switch phase with pending work")
        self.close_phase()
        if self.phase == "F":
            return
        self.finish_chain("L_phase_end")
        self.reweight("L")
        self.frozen_l_bounds = self.bounds("L")
        self.phase = "F"
        self.clock["F_start"] = min(self.clock["now"], self.clock["F_end"])
        for i, b in self.branches.items():
            old = self.low.nodes[i]
            b.prior = (
                old.total_reward / old.visits
                if old.visits
                else self.reward(b.low_id) if b.low_id in self.observations else 0.5
            )
        self.low.cursor = 0
        self.cursor = self.active_origin = self.chain_origin = None
        self.failure_counts = {"L": {}, "F": {}}
        self.draft_created = False

    def snapshot(self):
        return dict(
            version=VERSION,
            phase=self.phase,
            beta=self.beta,
            kappa=self.kappa,
            gamma=self.gamma,
            best_f=self.best_f,
            f_steps=self.f_steps,
            cursor=self.cursor,
            chain_origin=self.chain_origin,
            seed_done=self.seed_done,
            ids=self.ids,
            branches={str(i): asdict(b) for i, b in self.branches.items()},
            low=self.low.snapshot(),
            tree_search=dict(
                penalty=self.penalty,
                c_initial=self.c_initial,
                c_final=self.c_final,
                clock=copy.deepcopy(self.clock),
                observations=copy.deepcopy(self.observations),
                returns=copy.deepcopy(self.returns),
                pending_edit=copy.deepcopy(self.pending_edit),
                frozen_l_bounds=self.frozen_l_bounds,
            ),
            scheduling="L_conditional_chain_F_root_uct",
            backpropagation="L_chain_boundary_F_each_valid_or_failed_debug_boundary",
            settings=vars(self.cfg).copy(),
            chain=dict(
                config=copy.deepcopy(self.chain_config),
                states=copy.deepcopy(self.chain_states),
                failures=copy.deepcopy(self.failure_counts),
                counts=copy.deepcopy(self.branch_counts),
                recent=copy.deepcopy(self.recent),
                active_origin=self.active_origin,
                pending_return=self.pending_return,
                rng_state=self.rng.getstate(),
            ),
            drafts_created=self.drafts_created,
            max_drafts=self.max_drafts,
            stagnation_threshold=self.stagnation_threshold,
            stale_valid=copy.deepcopy(self.stale_valid),
            best_observed=copy.deepcopy(self.best_observed),
            insufficient_improvement_limit=self.cfg.mcts_max_improve_failure,
            insufficient_improvement_phase="L",
            full_valid_return="always",
            draft_admission="every_dispatch",
            diversity_policy="F_positive_quality_times_half_one_plus_genealogy_distance",
            distance_edges=copy.deepcopy(self.distance_edges),
            f_completed=list(self.f_completed),
            pending_action=copy.deepcopy(self.reservation),
        )
