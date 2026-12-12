"""Immutable candidates, evaluation records, and weighted genealogy."""

from dataclasses import dataclass, field, asdict
import hashlib
import json
import math
from pathlib import PurePosixPath
from pathlib import Path
import ast
import copy


class ProtocolError(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Metric:
    direction: int = 1
    raw_bounds: tuple | None = None

    def validate(self):
        if type(self.direction) is not int or self.direction not in (-1, 1):
            raise ValueError("Invalid metric direction")
        if self.raw_bounds is not None and (
            len(self.raw_bounds) != 2
            or not all((math.isfinite(x) for x in self.raw_bounds))
            or self.raw_bounds[0] >= self.raw_bounds[1]
        ):
            raise ValueError("Invalid metric bounds")

    def score(self, raw):
        if type(raw) not in (int, float) or not math.isfinite(raw):
            raise ValueError("invalid_metric")
        if self.raw_bounds is not None and (not self.raw_bounds[0] <= raw <= self.raw_bounds[1]):
            raise ValueError("invalid_metric: outside raw bounds")
        value = self.direction * raw
        if not math.isfinite(value):
            raise ValueError("invalid_metric: nonfinite quality score")
        return value

    def clip(self, value):
        if not math.isfinite(value):
            raise ProtocolError("Nonfinite calibrated quality")
        if self.raw_bounds is None:
            return value
        lo, hi = sorted((self.score(x) for x in self.raw_bounds))
        return min(hi, max(lo, value))


@dataclass(frozen=True)
class Snapshot:
    files: dict
    method_config: dict
    initialization: dict

    def validate(self):
        if (
            not self.files
            or not isinstance(self.method_config, dict)
            or (not isinstance(self.initialization, dict))
        ):
            raise ValueError("Invalid candidate snapshot")
        for name, content in self.files.items():
            p = PurePosixPath(name)
            if p.is_absolute() or ".." in p.parts or str(p) != name or (not isinstance(content, str)):
                raise ValueError("Snapshot needs canonical relative file paths and text contents")
        canonical(asdict(self))

    @property
    def code_hash(self):
        return digest({p: hashlib.sha256(s.encode()).hexdigest() for p, s in self.files.items()})

    @property
    def config_hash(self):
        return digest(self.method_config)

    @property
    def init_hash(self):
        return digest(self.initialization)

    def identity(self, protocol_id):
        return digest([self.code_hash, self.config_hash, self.init_hash, protocol_id])


@dataclass
class Evaluation:
    evaluation_id: str
    key: str
    node_id: int
    fidelity: str
    reason: str
    status: str = "RUNNING"
    raw_metric: float | None = None
    score: float | None = None
    seconds: float = 0.0
    failure_reason: str | None = None
    report: dict = field(default_factory=dict)
    started_elapsed: float = 0.0


@dataclass
class Node:
    node_id: int
    parent_id: int | None
    protocol_id: str
    depth: int = 0
    operator: str = "ROOT"
    snapshot: Snapshot | None = None
    identity: str | None = None
    children: list = field(default_factory=list)
    admission: dict = field(default_factory=dict)
    debug_chain_index: int = 0
    evaluations: dict = field(default_factory=dict)
    improve_slots_used: int = 0
    birth_fidelity: str = "L"

    def status(self, f):
        return self.evaluations[f].status if f in self.evaluations else "NOT_RUN"

    def score(self, f):
        return self.evaluations[f].score


RESERVED = {
    "input",
    "working",
    "submission",
    "assets",
    "context.json",
    "fixed_manifest.json",
    "runfile.py",
    "ace_runtime",
    "ace",
    "search",
    "generation",
    "torch",
    "numpy",
    "pandas",
    "json",
    "sys",
    "os",
    "sitecustomize.py",
    "usercustomize.py",
}


def write_snapshot(files, workspace):
    root = Path(workspace).resolve()
    for name, text in files.items():
        path = PurePosixPath(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or str(path) != name
            or (not path.parts)
            or (path.parts[0] in RESERVED)
            or (path.stem in RESERVED)
            or (not isinstance(text, str))
        ):
            raise ValueError("Invalid/reserved candidate path: " + name)
        target = root / name
        if not target.resolve().is_relative_to(root) or target.is_symlink():
            raise ValueError("Candidate path escapes workspace")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)


def verify_snapshot(files, workspace):
    root = Path(workspace).resolve()
    for name, text in files.items():
        path = root / name
        if path.is_symlink() or not path.resolve().is_relative_to(root) or path.read_text() != text:
            raise ValueError("Candidate source changed during execution: " + name)


ADMISSION_POLICY = "weighted-genealogy-v1"
STOP_KEYS = frozenset({"max_epochs", "patience", "min_delta", "overfit_patience"})
ADVISORY = frozenset(
    {
        "idea",
        "reports",
        "knowledge_reads",
        "research",
        "experience_use",
        "proposal_change",
        "memory_reads",
        "module_examples",
        "knowledge_delivery",
        "knowledge_requests",
        "knowledge_context",
        "draft_reference_usage",
        "memory_usage",
    }
)


def _diff_signature(files):
    signatures, declarations = ({}, {})
    for name, source in sorted(files.items()):
        if not name.endswith(".py"):
            signatures[name] = source
            continue
        tree = ast.parse(source)
        parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        fields = []

        def mask(node, field, value, replace):
            try:
                literal = ast.literal_eval(value)
            except (ValueError, TypeError):
                return
            if literal is not None and type(literal) not in (int, float):
                return
            fields.append(dict(field=field, value=literal))
            replace(ast.Constant(value="__STOPPING_FIELD__"))

        for node in list(ast.walk(tree)):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body.pop(0)
            if isinstance(node, ast.Dict):
                parent = parents.get(id(node))
                direct = isinstance(parent, (ast.Assign, ast.AnnAssign)) and any(
                    (
                        isinstance(t, ast.Name) and t.id == "training_plan"
                        for t in (parent.targets if isinstance(parent, ast.Assign) else [parent.target])
                    )
                )
                nested = isinstance(parent, ast.Dict) and any(
                    (
                        isinstance(k, ast.Constant) and k.value == "training_plan" and (v is node)
                        for k, v in zip(parent.keys, parent.values)
                    )
                )
                if direct or nested:
                    for index, key in enumerate(node.keys):
                        if isinstance(key, ast.Constant) and key.value in STOP_KEYS:
                            mask(
                                node,
                                key.value,
                                node.values[index],
                                lambda value, i=index: node.values.__setitem__(i, value),
                            )
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                parent = parents.get(id(node))
                config_class = isinstance(parent, ast.ClassDef) and (
                    "config" in parent.name.lower()
                    or any(
                        (
                            isinstance(d, ast.Name)
                            and d.id == "dataclass"
                            or (
                                isinstance(d, ast.Call)
                                and isinstance(d.func, ast.Name)
                                and (d.func.id == "dataclass")
                            )
                            for d in parent.decorator_list
                        )
                    )
                )
                if (
                    config_class
                    and len(targets) == 1
                    and isinstance(targets[0], ast.Name)
                    and (targets[0].id in STOP_KEYS)
                ):
                    mask(node, targets[0].id, node.value, lambda value: setattr(node, "value", value))
        signatures[name] = ast.dump(tree, include_attributes=False)
        declarations[name] = fields
    return (signatures, declarations)


def _runtime_config(config):
    result = copy.deepcopy(config)
    if "generation" in result:
        module = result["generation"]
        for key in ADVISORY:
            module.pop(key, None)
        plan = module.get("plan", {})
        plan.pop("modules", None)
        plan.pop("idea_id", None)
        training = plan.get("execution_contract", {}).get("training_plan", {})
        for key in STOP_KEYS:
            if key in training:
                training[key] = "__STOPPING_FIELD__"
    return result


def edge_metadata(snapshot, parent):
    binding = dict(
        version=ADMISSION_POLICY,
        parent_identity=parent.identity,
        snapshot_hash=digest(
            dict(
                files=snapshot.files,
                method_config=snapshot.method_config,
                initialization=snapshot.initialization,
            )
        ),
    )
    weight, reason = (1, "method_change_or_unknown")
    evidence = dict(comparator="pairwise-ast-stopping-v2")
    if parent.node_id == 0:
        reason = "draft_root"
    else:
        previous = parent.snapshot
        try:
            a, before = _diff_signature(previous.files)
            b, after = _diff_signature(snapshot.files)
            evidence.update(
                parent_signature=digest(a),
                child_signature=digest(b),
                changed_files=sorted(
                    (
                        k
                        for k in set(previous.files) | set(snapshot.files)
                        if previous.files.get(k) != snapshot.files.get(k)
                    )
                ),
                method_changed_files=sorted((k for k in set(a) | set(b) if a.get(k) != b.get(k))),
            )
            if (
                a == b
                and previous.initialization == snapshot.initialization
                and (_runtime_config(previous.method_config) == _runtime_config(snapshot.method_config))
            ):
                weight = 0
                reason = "stopping_plan_only" if before != after else "executable_equivalent"
                evidence.update(before=before, after=after)
        except (SyntaxError, ValueError, TypeError, KeyError, AttributeError) as error:
            evidence["uncertainty"] = type(error).__name__ + ": " + str(error)
    return dict(
        **binding,
        edge_weight=weight,
        weighted_depth=(parent.admission or {}).get("weighted_depth", 0) + weight,
        reason=reason,
        evidence=evidence,
    )


def distance(parent, depth, left, right):
    r"""Normalized weighted path length through the LCA; no source parsing.

    parent(i) is None at the root; depth(i) is the weighted depth of node i.
    """
    ancestors = set()
    current = left
    while current is not None:
        if current in ancestors:
            raise ProtocolError("Cyclic candidate tree")
        ancestors.add(current)
        current = parent(current)
    current = right
    seen = set()
    while current not in ancestors:
        if current is None or current in seen:
            raise ProtocolError("Disconnected candidate tree")
        seen.add(current)
        current = parent(current)
    denominator = depth(left) + depth(right)
    return (denominator - 2 * depth(current)) / denominator if denominator else 0.0


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)
