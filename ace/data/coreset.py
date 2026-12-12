"""Frozen representative/diverse subset banks and audited training selection."""

from ace import ROOT

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import os
import shutil
import time
from contextlib import contextmanager
from dataclasses import dataclass
from ace.protocol import file_ref, verify_ref
from ace.config import CORESET, percent

CURRICULUM_VERSION = "task-curriculum-v1"


def curriculum_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def stream_seed(seed, fidelity, stage, index):
    return int(curriculum_hash([seed, fidelity, stage, index])[:16], 16)


def validate_policy(policy, arrays, expected_ids=None):
    if policy.get("version") != CURRICULUM_VERSION or policy.get("arm") != "agent_program":
        raise ValueError("Unknown curriculum version/arm")
    ids = policy["sample_ids"]
    n = len(ids)
    if n < 3 or len(set(ids)) != n or any((not isinstance(i, str) or not i for i in ids)):
        raise ValueError("Unique training sample IDs required")
    if expected_ids is not None and ids != list(expected_ids):
        raise ValueError("Curriculum training pool/order mismatch")
    counts = policy["counts"]
    if type(counts.get("L")) is not int or not 0 < counts["L"] < n:
        raise ValueError("Require integer 0 < L < N")
    if (
        policy.get("kappa") != 1 / 6
        or policy.get("refresh_interval") != 1
        or type(policy.get("seed")) is not int
    ):
        raise ValueError("Frozen curriculum constants changed")
    size = policy.get("bank_size")
    if type(size) is not int or size < 1 or policy.get("bank_cycle") is not True:
        raise ValueError("Invalid agent subset bank configuration")
    for stage in ("representative", "diversity"):
        for fidelity, count in [("L", counts["L"])]:
            bank = np.asarray(arrays.get(stage + "_" + fidelity))
            if (
                bank.shape != (size, count)
                or bank.dtype.kind not in "iu"
                or np.any(bank < 0)
                or np.any(bank >= n)
                or any((len(set(row)) != count for row in bank))
            ):
                raise ValueError("Invalid agent subset bank")
    return


class Curriculum:

    def __init__(self, policy, arrays, fidelity, epochs):
        validate_policy(policy, arrays)
        if fidelity not in ("L",) or type(epochs) is not int or epochs <= 0:
            raise ValueError("Curriculum requires L and a finite declared epoch cap")
        self.policy = policy
        self.arrays = arrays
        self.fidelity = fidelity
        self.epochs = epochs
        self.switch = max(1, math.ceil(epochs / 6))
        self.cache = {}

    def selection(self, epoch):
        if type(epoch) is not int or not 0 <= epoch < self.epochs:
            raise ValueError("Epoch outside declared plan")
        stage = "representative" if epoch < self.switch else "diversity"
        index = epoch if stage == "representative" else epoch - self.switch
        seed = stream_seed(self.policy["seed"], self.fidelity, stage, index)
        if (stage, index) not in self.cache:
            bank = self.arrays[stage + "_" + self.fidelity]
            indices = bank[index % len(bank)].tolist()
            self.cache[stage, index] = [self.policy["sample_ids"][i] for i in indices]
        return dict(
            epoch=epoch + 1,
            stage=stage,
            refresh_index=index,
            seed=seed,
            sample_ids=self.cache[stage, index],
            policy_hash=curriculum_hash(self.policy),
        )


def load_policy(policy_path):
    policy = json.loads(Path(policy_path).read_text())
    ref = policy["arrays"]
    raw = Path(ref["path"]).read_bytes()
    if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
        raise ValueError("Curriculum arrays changed")
    with np.load(ref["path"], allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    validate_policy(policy, arrays)
    return (policy, arrays)


def validate_curriculum_report(report, policy, arrays, fidelity, *, allow_resampling=False):
    if fidelity == "F":
        if report.get("curriculum") is not None:
            raise ValueError("F must not use a subset curriculum")
        if set(report["selected_ids"]) != set(policy["sample_ids"]):
            raise ValueError("F must use all training IDs")
        return
    sampler = Curriculum(policy, arrays, fidelity, report["training_plan"]["max_epochs"])
    entries = report.get("curriculum", {}).get("epochs", [])
    if len(entries) != len(report["epochs"]):
        raise ValueError("Missing per-epoch curriculum audit")
    for i, (entry, row) in enumerate(zip(entries, report["epochs"])):
        expected = sampler.selection(i)
        scheduled = (
            {k: v for k, v in entry.items() if k != "observed_sample_ids"} if allow_resampling else entry
        )
        if scheduled != expected:
            raise ValueError("Curriculum schedule provenance mismatch")
        if allow_resampling:
            from ace.execution.training import coverage

            actual = entry.get("observed_sample_ids", entry["sample_ids"])
            if row.get("coverage") != coverage(entry["sample_ids"], actual):
                raise ValueError("Curriculum recorded exposure mismatch")
        if (
            not allow_resampling
            and row["samples"] != len(entry["sample_ids"])
            or row.get("update_steps", row.get("optimizer_steps", 0)) <= 0
        ):
            raise ValueError("Curriculum sample coverage mismatch")
    used = lambda e: e.get("observed_sample_ids", e["sample_ids"]) if allow_resampling else e["sample_ids"]
    seen = sorted({s for e in entries for s in used(e)})
    if report["curriculum"].get("unique_ids") != seen or report["curriculum"].get("exposures") != sum(
        (len(used(e)) for e in entries)
    ):
        raise ValueError("Curriculum exposure audit mismatch")
    if report.get("selected_ids") != policy["sample_ids"]:
        raise ValueError("Eligible training pool changed")


ARM = "agent_program"
BANK_SIZE = 32
CORESET_PROMPT = ROOT / "prompts/data_selection.txt"
PUBLISHED_FRACTION = "at a 20% per-round sampling fraction"


def prompt_text(coreset=CORESET):
    text = CORESET_PROMPT.read_text()
    if text.count(PUBLISHED_FRACTION) != 1:
        raise ValueError("prompts/data_selection.txt must state the sampling fraction exactly once")
    return text.replace(PUBLISHED_FRACTION, f"at a {percent(coreset)} per-round sampling fraction")


CORESET_PROGRAM = r"""import copy, json, random, time
from pathlib import Path
import numpy as np, torch
import selector
ctx = json.loads(Path('context.json').read_text())
torch.set_num_threads(max(1, min(4, ctx['hardware'].get('cpu_count', 1))))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2 ** 32)
    torch.manual_seed(seed)
seed_all(ctx['seed'])
Path(ctx['work_dir']).mkdir(parents=True, exist_ok=True)
state = selector.prepare_selection(ctx)
Path('state.json').write_text(json.dumps(state, allow_nan=False))

def fingerprints():
    import hashlib
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(ctx['work_dir']).rglob('*') if p.is_file()}
before = fingerprints()
banks = {}
for key, requests in ctx['requests'].items():
    banks[key] = []
    for request in requests:
        if time.monotonic() >= ctx['deadline']:
            raise TimeoutError('Selection preparation deadline')
        arguments = {k: request[k] for k in ('stage', 'count', 'seed', 'round_index')}
        seed_all(arguments['seed'])
        first = selector.select_cases(copy.deepcopy(state), **arguments)
        seed_all(arguments['seed'])
        second = selector.select_cases(copy.deepcopy(state), **arguments)
        if first != second:
            raise ValueError('Selector is not reproducible for the supplied seed')
        if not isinstance(first, list) or len(first) != request['count'] or any((not isinstance(x, str) or x not in ctx['sample_ids'] for x in first)) or (len(set(first)) != len(first)):
            raise ValueError('Selector must return exactly count unique training IDs')
        banks[key].append(first)
if fingerprints() != before:
    raise ValueError('Selector mutated prepared cache files during selection')
Path('banks.json').write_text(json.dumps(banks))"""


def counts_for(n, coreset=CORESET):
    count = math.ceil(coreset * n)
    if not 0 < count < n:
        raise ValueError("Selection requires 0 < coreset count < training count")
    return {"L": count}


def execute_selector(
    source,
    rows,
    public,
    folder,
    assets,
    hardware,
    deadline,
    *,
    bank_size=BANK_SIZE,
    device="cuda",
    coreset=CORESET,
):
    from ace.execution.interpreter import Interpreter
    from ace.execution.interface import stage_training
    from ace.execution.interface import configure_framework_paths

    folder = Path(folder)
    work = folder / "work"
    work.mkdir(parents=True)
    stage_training(public, work, rows, deadline)
    (work / "selector.py").write_text(source)
    compile(source, "selector.py", "exec")
    staged = {}
    for name, record in assets.items():
        destination = work / "assets" / name
        destination.parent.mkdir(exist_ok=True)
        shutil.copy2(verify_ref(record), destination)
        staged[name] = str(destination.relative_to(work))
    counts = counts_for(len(rows), coreset)
    requests = {}
    for fidelity, count in [("L", counts["L"])]:
        for stage in ("representative", "diversity"):
            requests[stage + "_" + fidelity] = [
                dict(stage=stage, count=count, round_index=i, seed=stream_seed(42, fidelity, stage, i))
                for i in range(bank_size)
            ]
    context = dict(
        train_records=rows,
        sample_ids=[r["image_id"] for r in rows],
        input_dir="input",
        work_dir="working/selection",
        assets=staged,
        seed=42,
        device=device,
        hardware=hardware,
        deadline=deadline,
        requests=requests,
    )
    (work / "context.json").write_text(json.dumps(context))
    refs = [file_ref(p) for root in (work / "input", work / "assets") for p in root.rglob("*") if p.is_file()]
    refs.extend([file_ref(work / "selector.py"), file_ref(work / "context.json")])
    os.environ.pop("ACE_CORESET_POLICY", None)
    configure_framework_paths(work)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Selector staging exhausted preparation budget")
    interpreter = Interpreter(work, timeout=remaining)
    try:
        result = interpreter.run(CORESET_PROGRAM)
    finally:
        interpreter.cleanup_session()
    (folder / "console.log").write_text("".join(result.term_out))
    if result.exc_type:
        raise ValueError("".join(result.term_out)[-12000:])
    for ref in refs:
        verify_ref(ref)
    if time.monotonic() >= deadline:
        raise TimeoutError("Selector exceeded preparation budget")
    return (json.loads((work / "banks.json").read_text()), file_ref(work / "selector.py"), refs)


def freeze_banks(
    rows, banks, folder, source_ref, input_refs, decision, *, bank_size=BANK_SIZE, coreset=CORESET
):
    import numpy as np

    folder = Path(folder)
    ids = [r["image_id"] for r in rows]
    lookup = {s: i for i, s in enumerate(ids)}
    counts = counts_for(len(ids), coreset)
    arrays = {}
    coverage = {}
    for fidelity, count in [("L", counts["L"])]:
        for stage in ("representative", "diversity"):
            key = stage + "_" + fidelity
            bank = banks[key]
            if len(bank) != bank_size:
                raise ValueError("Wrong subset bank size")
            for subset in bank:
                if (
                    not isinstance(subset, list)
                    or len(subset) != count
                    or len(set(subset)) != count
                    or any((not isinstance(s, str) or s not in lookup for s in subset))
                ):
                    raise ValueError("Invalid training subset")
            arrays[key] = np.asarray([[lookup[s] for s in subset] for subset in bank], dtype=np.int64)
            union = {s for subset in bank for s in subset}
            adjacent = [len(set(a) & set(b)) / count for a, b in zip(bank, bank[1:])]
            coverage[key] = dict(
                subsets=len(bank),
                unique_subsets=len({tuple(sorted(s)) for s in bank}),
                unique_cases=len(union),
                case_fraction=len(union) / len(ids),
                mean_adjacent_overlap=sum(adjacent) / len(adjacent) if adjacent else None,
            )
    policy = dict(
        version=CURRICULUM_VERSION,
        arm=ARM,
        sample_ids=ids,
        counts=counts,
        seed=42,
        kappa=1 / 6,
        refresh_interval=1,
        bank_size=bank_size,
        bank_cycle=True,
        reference={"source": "agent-generated-selector", "source_refs": [source_ref]},
    )
    validate_policy(policy, arrays, ids)
    np.savez(folder / "policy_arrays.npz", **arrays)
    (folder / "evidence.json").write_text(
        json.dumps(
            dict(
                scope="training_only",
                input_refs=input_refs,
                coverage=coverage,
                selector=source_ref,
                quality_claim="Coverage diagnostics do not certify representation or diversity quality.",
            ),
            indent=2,
        )
    )
    (folder / "decision.json").write_text(json.dumps(decision, indent=2))
    policy.update(
        arrays=file_ref(folder / "policy_arrays.npz"),
        evidence=file_ref(folder / "evidence.json"),
        agent_decision=file_ref(folder / "decision.json"),
    )
    (folder / "selection_policy.json").write_text(json.dumps(policy, indent=2))
    return policy


def prepare_coresets(
    spec, folder, model, deadline, *, query=None, device="cuda", bank_size=BANK_SIZE, coreset=CORESET
):
    from ace.generation.generator import decode
    from ace.data.inspection import Inspector
    from ace.execution.interface import records
    from ace.generation.assets import fetch_assets
    from ace.config import environment

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    inspector = Inspector(spec, folder / "eda", deadline)
    summary = inspector.summary()
    (folder / "eda_context.json").write_text(json.dumps(summary, indent=2))
    rows = records(spec, "train")
    counts = counts_for(len(rows), coreset)
    assets = {}
    previous = None
    error = None
    asset_rounds = 0
    if query is None:
        from ace.generation.llm import load_credentials
        import ace.generation.llm as llm_api

        load_credentials()
        from ace.generation.llm import api_settings

        if not api_settings()["key"]:
            raise ValueError("Set ACE_API_KEY in .env, or ACE_ENV_FILE, before selector generation")

        def query(prompt, payload):
            text, *_ = llm_api.query(
                prompt,
                json.dumps(payload),
                model=model,
                temperature=0.5,
                max_tokens=output_cap,
                output_token_ceiling=output_cap,
                response_format={"type": "json_object"},
                request_deadline=deadline,
                timeout=min(600, deadline - time.monotonic()),
                request_attempts=1,
                transport_attempts=3,
                usage_context={"stage": "data_selection"},
            )
            return text

    base = dict(
        task=spec["task"]["description"],
        eda=summary,
        training_cases=len(rows),
        counts=counts,
        example_records=rows[:3],
        hardware=spec["resource"].get("hardware", {}),
        environment=environment(),
        subsets_per_stage=bank_size,
        selection_requests_schema={
            "type": "dict[str, list[dict]]",
            "example": {
                "representative_L": [
                    {"stage": "representative", "count": counts["L"], "seed": 42, "round_index": 0}
                ]
            },
            "iteration": "Iterate context.requests.values(), then each request in that list; do not iterate dictionary keys as request objects.",
        },
    )
    output_cap = 32768
    failures = 0
    for attempt in range(8):
        if time.monotonic() >= deadline:
            raise TimeoutError("Selection exhausted L preparation budget")
        trial = folder / f"attempt_{attempt:02d}"
        trial.mkdir()
        payload = dict(
            base, assets=assets, remaining_seconds=deadline - time.monotonic(), previous=previous, error=error
        )
        (trial / "prompt.txt").write_text(prompt_text(coreset))
        (trial / "context.json").write_text(json.dumps(payload, indent=2))
        os.environ["ACE_API_USAGE_PATH"] = str(folder / "api_usage.jsonl")
        try:
            text = query(prompt_text(coreset), payload)
            (trial / "response.txt").write_text(text)
            value = decode(text)
            if value.get("request_assets"):
                asset_rounds += 1
                if asset_rounds > 3:
                    raise ValueError("At most three asset request rounds")
                for request in value["request_assets"]:
                    name = request["name"]
                    if not name.isidentifier() or name in assets:
                        raise ValueError("Use a new asset identifier")
                    assets.update(fetch_assets([request], trial / "downloads", deadline))
                error = None
                continue
            previous = value
            if (
                set(value.get("files", {})) != {"selector.py"}
                or not isinstance(value.get("rationale"), str)
                or (not value["rationale"].strip())
            ):
                raise ValueError("Return rationale and exactly selector.py")
            banks, source_ref, refs = execute_selector(
                value["files"]["selector.py"],
                rows,
                spec["task"]["public_data_path"],
                trial,
                assets,
                spec["resource"].get("hardware", {}),
                deadline,
                bank_size=bank_size,
                device=device,
                coreset=coreset,
            )
            return freeze_banks(
                rows,
                banks,
                folder,
                source_ref,
                refs,
                dict(rationale=value["rationale"], attempt=attempt, assets=assets, eda=summary),
                bank_size=bank_size,
                coreset=coreset,
            )
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            (trial / "error.txt").write_text(error)
            from ace.generation.llm import APICreditError, APIOutputLimitError

            if isinstance(exc, APICreditError):
                raise
            if isinstance(exc, APIOutputLimitError):
                if output_cap >= 65536:
                    raise RuntimeError(
                        "Selector output still truncated at 65536 tokens; no identical-cap retry"
                    ) from exc
                output_cap = 65536
                error += " Next response may use 65536 tokens. Return a concise complete selector; omit redundant diagnostics code and prose."
            failures += 1
            if failures >= 4:
                raise RuntimeError("Data selector failed after bounded repairs: " + error) from exc
    raise RuntimeError("Data selector did not complete within its request budget")


@dataclass
class Selection:
    indices: list
    _source_ids: tuple


class TrainingSession:

    def __init__(self):
        self.policy = json.loads(os.environ["ACE_CORESET_POLICY"])
        self.path = Path(self.policy["audit_path"])
        self.events = []
        if self.path.exists():
            raise RuntimeError("Use exactly one TrainingSession per candidate; audit already exists")
        self._write()

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                dict(
                    node_id=self.policy.get("node_id"),
                    mode=self.policy["mode"],
                    phase=self.policy["phase"],
                    events=self.events,
                ),
                indent=2,
                allow_nan=False,
            )
        )
        temporary.replace(self.path)

    @contextmanager
    def training(self, name, train_ids, *, validation_ids=(), selection_description=""):
        ids, validation = ([str(i) for i in train_ids], {str(i) for i in validation_ids})
        if self.events:
            raise ValueError("A candidate trains in exactly one block")
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("train_ids must be nonempty, stable and unique")
        if set(ids) & validation:
            raise ValueError("Training and validation IDs must be disjoint")
        event = dict(
            kind="fit",
            name=name,
            phase=self.policy["phase"],
            status="selecting",
            eligible_count=len(ids),
            train_ids=ids,
            validation_ids=sorted(validation),
            selection_method=self.policy["selection_method"],
            selection_description=selection_description,
            started=time.time(),
        )
        self.events.append(event)
        self._write()
        try:
            reference = self.policy["fixed_manifest"]
            raw = Path(reference["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != reference["sha256"]:
                raise ValueError("Fixed coreset manifest hash changed")
            selected = [row["sample_id"] for row in json.loads(raw)["samples"]]
            if not selected or len(set(selected)) != len(selected) or (not set(selected) <= set(ids)):
                raise ValueError("Fixed coreset IDs must be a unique subset of train_ids")
            if self.policy["fidelity"] == "F" and set(selected) != set(ids):
                raise ValueError("F must use the entire training pool")
            positions = {sample_id: i for i, sample_id in enumerate(ids)}
            plan = Selection([positions[i] for i in selected], tuple(ids))
            event.update(
                status="training",
                manifest_sha256=reference["sha256"],
                fidelity=self.policy["fidelity"],
                protocol_id=self.policy["protocol_id"],
                indices=plan.indices,
                selected_ids=selected,
            )
            self._write()
            yield plan
            event["status"] = "complete"
        except BaseException as error:
            event.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            event["finished"] = time.time()
            self._write()


__all__ = ["TrainingSession"]
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    prepare_coresets(
        request["spec"],
        request["output"],
        request["model"],
        request["deadline"],
        coreset=request.get("coreset", CORESET),
    )
