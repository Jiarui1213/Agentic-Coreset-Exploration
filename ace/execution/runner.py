"""Bounded subprocesses, artifact storage, and atomic submission collection."""

from ace import ROOT

from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import shutil
import warnings
from ace.models import Snapshot
from ace.models import atomic_json
from ace.protocol import verify_ref


def invoke(command, request, timeout, folder, credentials=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    request_file = folder / "adapter_request.json"
    response = folder / "adapter_response.json"
    atomic_json(request_file, request)
    if response.exists():
        raise RuntimeError("Refusing stale adapter response")
    env = os.environ.copy()
    source_root = str(ROOT)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (source_root, env.get("PYTHONPATH", ""))))
    seed = request.get("expected_binding", {}).get("seed")
    if seed is None:
        seed = request.get("evaluation", {}).get("report", {}).get("binding", {}).get("seed")
    if seed is not None:
        env.update(SEED=str(seed), PYTHONHASHSEED=str(seed))
    if not credentials:
        for key in list(env):
            if any((s in key.upper() for s in ("API_KEY", "ACCESS_TOKEN", "SECRET", "PASSWORD"))):
                env.pop(key, None)
    command = list(command) + [
        "--request",
        str(request_file.resolve()),
        "--response",
        str(response.resolve()),
    ]
    atomic_json(folder / "command.json", command)
    started = time.monotonic()
    deadline = request.get("absolute_monotonic_deadline", started + timeout)
    timeout = min(timeout, deadline - started)
    if timeout <= 0:
        raise TimeoutError("Absolute phase deadline already reached")
    with (folder / "adapter.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise TimeoutError("Adapter hard deadline")
            try:
                code = process.wait(timeout=remaining)
            except subprocess.TimeoutExpired as error:
                raise TimeoutError("Adapter hard deadline") from error
            if code:
                raise RuntimeError(f"Adapter exited {code}; see {folder}/adapter.log")
            result = json.loads(response.read_text())
            if time.monotonic() - started > timeout:
                raise TimeoutError("Adapter exceeded deadline")
            return result
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


class CommandGenerator:

    def __init__(self, command):
        self.command = command

    def generate(self, request, timeout, folder):
        if request["task_protocol"]["generator"].get("generation", {}).get("enabled"):
            request = dict(
                request,
                absolute_monotonic_deadline=min(
                    request["absolute_monotonic_deadline"], time.monotonic() + timeout
                ),
            )
        try:
            return Snapshot(**invoke(self.command, request, timeout, folder, credentials=True))
        except RuntimeError as error:
            if request["task_protocol"]["generator"].get("generation", {}).get("enabled"):
                log = Path(folder) / "adapter.log"
                detail = log.read_text()[-10000:] if log.exists() else ""
                raise RuntimeError(
                    str(error)
                    + r"""
Candidate preparation failure:
"""
                    + detail
                ) from error
            raise

    def review_change(self, request, timeout, folder):
        return invoke(
            self.command, dict(request, operation="execution_review"), timeout, folder, credentials=True
        )


class CommandEvaluator:

    def __init__(self, protocol):
        self.protocol = protocol

    def evaluate(self, node, fidelity, request, timeout, folder):
        result = None
        try:
            if self.protocol.document["generator"].get("generation", {}).get("enabled"):
                from ace.generation.generator import verify_ready

                verify_ready(self.protocol.document, node.snapshot, Path(folder) / "checked_snapshot")
            request = dict(
                request,
                operation="evaluate",
                snapshot=asdict(node.snapshot),
                expected_binding=self.protocol.expected_binding(node, fidelity, request["evaluation_key"]),
                timeout_s=timeout,
            )
            result = invoke(
                self.protocol.document["fidelities"][fidelity]["runner_command"], request, timeout, folder
            )
            return result
        finally:
            cleanup_input(Path(folder) / "work", result)

    def finalize(self, node, record, request, timeout, folder):
        work = Path(record.report["work_directory"])
        result = None
        try:
            restore_training_inputs(self.protocol, record)
            request = dict(
                request,
                operation="finalize",
                snapshot=asdict(node.snapshot),
                evaluation=asdict(record),
                timeout_s=timeout,
            )
            result = invoke(
                self.protocol.document["fidelities"][record.fidelity]["runner_command"],
                request,
                timeout,
                folder,
            )
            return result
        finally:
            cleanup_input(work, result)


def _references_input(value, input_dir):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "path" and isinstance(item, str):
                try:
                    Path(item).absolute().relative_to(input_dir.absolute())
                    return True
                except ValueError:
                    pass
            if _references_input(item, input_dir):
                return True
    elif isinstance(value, (list, tuple)):
        return any((_references_input(item, input_dir) for item in value))
    return False


def cleanup_input(work, result=None):
    work = Path(work)
    folder = work / "input"
    if work.is_symlink() or not work.is_dir():
        return False
    if _references_input((result or {}).get("artifacts", {}), folder):
        return False
    if folder.is_symlink():
        folder.unlink()
        return True
    if not folder.exists():
        return False
    try:
        shutil.rmtree(folder)
    except OSError as error:
        warnings.warn("Staged input cleanup failed for %s: %s" % (folder, error))
        return False
    return True


KEEP_SUFFIXES = (".py", ".json", ".jsonl", ".log", ".txt", ".md")
DROP_FOLDERS = ("cache", "submission_attempts", "working/validation", "working/best_validation")


def prune_evaluation(folder):
    folder = Path(folder).resolve()
    work, marker = (folder / "work", folder / "pruned.json")
    if marker.exists() or work.is_symlink() or (not work.is_dir()):
        return False
    doomed, total = ([], 0)
    for root, folders, files in os.walk(work):
        inside = Path(root).relative_to(work)
        dropped = any((inside.is_relative_to(name) for name in DROP_FOLDERS))
        links = [name for name in folders if (Path(root) / name).is_symlink()]
        for name in files + links:
            path = Path(root) / name
            if dropped or path.suffix not in KEEP_SUFFIXES:
                doomed.append(path)
                total += path.lstat().st_size
    marker.write_text(json.dumps(dict(bytes=total, files=[str(p) for p in doomed]), indent=2))
    try:
        for path in doomed:
            path.unlink()
        for root, _, _ in os.walk(work, topdown=False):
            if not os.listdir(root):
                os.rmdir(root)
    except OSError as error:
        warnings.warn("Evaluation cleanup failed for %s: %s" % (folder, error))
    return True


def pruned_files(report):
    if not report.get("work_directory"):
        return frozenset()
    marker = Path(report["work_directory"]).parent / "pruned.json"
    return frozenset(json.loads(marker.read_text())["files"]) if marker.is_file() else frozenset()


def restore_training_inputs(protocol, record):
    from ace.execution.interface import stage_public

    work = Path(record.report["work_directory"])
    if work.is_symlink():
        raise ValueError("Refusing a symlink evaluation workspace")
    rows = []
    for name in ("train_records.json", "validation_records.json"):
        rows.extend(json.loads((work / name).read_text()))
    stage_public(Path(protocol.document["task"]["public_data_path"]), work, rows)
    return work


def produce_submission(
    evaluator,
    protocol,
    node,
    record,
    request,
    timeout,
    folder,
    published,
    clock,
    started,
    began,
):
    try:
        result = evaluator.finalize(node, record, request, timeout, folder)
        if clock() > request["absolute_monotonic_deadline"]:
            raise TimeoutError("Output deadline")
        protocol.validate_output(result, node, record)
        if clock() > request["absolute_monotonic_deadline"]:
            raise TimeoutError("Submission verification deadline")
        saved = dict(
            node_id=node.node_id,
            fidelity=record.fidelity,
            evaluation_id=record.evaluation_id,
            validation_score=node.score(record.fidelity),
            raw_validation_metric=record.raw_metric,
            checkpoint=record.report.get("artifacts", {}).get("checkpoint"),
            output=result,
            committed_elapsed=clock() - started,
            attempt_directory=str(folder),
        )
        atomic_json(published, saved)
        outcome = dict(committed=saved, seconds=clock() - began)
    except Exception as error:
        outcome = dict(error=f"{type(error).__name__}: {error}", seconds=clock() - began)
    atomic_json(Path(folder) / "submission_status.json", outcome)
    return outcome


def selected_submission(search_directory):
    directory = Path(search_directory)
    final = directory / "final_result.json"
    result = json.loads(final.read_text()) if final.exists() else {}
    source = "final_result"
    if not result.get("output", {}).get("artifacts", {}).get("predictions"):
        committed = directory / "committed_submission.json"
        if not committed.exists():
            return (result, None, source)
        saved = json.loads(committed.read_text())
        result = dict(
            status="SAVED_SUBMISSION",
            winner_id=saved["node_id"],
            output=saved["output"],
            submission_checkpoint=saved["checkpoint"],
            submission_evaluation_id=saved["evaluation_id"],
        )
        source = "committed_submission"
    artifacts = result["output"]["artifacts"]
    for ref in artifacts.values():
        verify_ref(ref)
    return (result, verify_ref(artifacts["predictions"]), source)


AGENT_CURRICULUM_CONTRACT = "The task-level representative/diversity curriculum is frozen before search. Do not define select_ranking or select training cases yourself. L uses a changing subset at every epoch, with the first ceil(max_epochs/6) epochs representative and the remaining epochs sampled for diversity. Use only the requested case pool in that round. Multiple crops/slices, repeated sampling and incomplete tails are allowed; record actual exposures. max_epochs is your finite declared training-plan cap; early stopping does not change the switch. All candidates share the same policy and seeded sequence prefixes. L does not use a permanent cohort. F uses all training cases and uses the checked training plan and best-validation checkpoint. Native prepare_data may prepare the full eligible training pool; The agent-owned loop calls runtime.epoch_ids(epoch) for the current pool and updates its loader or sampler accordingly. Cache deterministic preprocessing, not a permanently fixed subset. Keep RNG streams advancing across rounds; do not recreate identical patch samples by resetting to the same seed. Do not branch model construction, optimizer, loss or initialization by subset, fidelity or pool size."


def run_bounded(command, log, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Task preparation exhausted phase-I deadline")
    import os, signal

    with Path(log).open("w") as handle:
        child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = child.wait(timeout=remaining)
            if code:
                raise RuntimeError(f"Preparation exited {code}; see {log}")
        except BaseException:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            raise
