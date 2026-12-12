"""Evaluation support for ACE."""

from ace import ROOT

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from ace.execution.training import AGENT_TRAIN_CODE
from ace.execution.training import validate_report as validate_agent_owned_report
from ace.execution.interface import records, stage_public, stage_validation_tool, check_prediction_csv

PREAMBLE = r"""import json, random, time, hashlib, os
from pathlib import Path
import numpy as np, pandas as pd, torch
from ace.data.coreset import TrainingSession
import solution as candidate
import validation as validation_metric
ctx = json.loads(Path('context.json').read_text())
seed = ctx['seed']
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.set_num_threads(max(1, min(4, ctx.get('cpu_count', 4))))
device = 'cuda'
train_records = json.loads(Path('train_records.json').read_text())
val_records = json.loads(Path('validation_records.json').read_text())
train = pd.DataFrame({'image_id': [r['image_id'] for r in train_records]})
val = pd.DataFrame({'image_id': [r['image_id'] for r in val_records]})
environment = dict(seed=seed, device=device, sample_ids=ctx['selected_ids'], train_records=train_records, input_dir='input', work_dir='working/native', assets=ctx.get('assets', {}), hardware=ctx.get('hardware'), runtime_options=ctx.get('runtime_options', {}))
Path(environment['work_dir']).mkdir(parents=True, exist_ok=True)
prepared = candidate.prepare_data(environment)
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
recipe = candidate.build_pipeline(dict(environment, native_data=prepared))
recipe.update(native=True, native_data=prepared, make_train_loader=getattr(candidate, 'make_train_loader', None))
from ace.execution.interface import PipelineState
pipeline_state = PipelineState(recipe, device)
model = recipe.get('model')
optimizer = recipe.get('optimizer')
size = recipe.get('image_size', 0)
batch = recipe.get('batch_size', 1)
initial_hash = pipeline_state.initial_hash('working/initial_state.bin')

def inference_rows(rows):
    return [{k: v for k, v in r.items() if k != 'target_files'} for r in rows]

def prediction(rows, destination):
    folder = Path(destination)
    folder.mkdir(parents=True, exist_ok=True)
    pipeline_state.mode(False)
    with torch.no_grad():
        result = recipe['predict_cases'](inference_rows(rows), str(folder))
    path = Path(result)
    if path.resolve() != (folder / 'submission.csv').resolve() or not path.is_file():
        raise ValueError('predict_cases must return output_dir/submission.csv')
    from ace.execution.interface import check_prediction_csv
    check_prediction_csv(path, 'input/sample_submission.csv', [r['image_id'] for r in rows])
    return path"""
VALIDATE_CODE = r"""def validate_model():
    pred = prediction(val_records, 'working/validation')
    metric = validation_metric.score(str(pred), val_records, 'input')
    from ace.execution.interface import check_validation_result
    check_validation_result(metric, val_records)
    score = float(metric['score'])
    if not np.isfinite(score):
        raise ValueError('Nonfinite validation score')
    Path('working/validation.json').write_text(json.dumps(metric, allow_nan=False))
    return score"""
AGENT_CODE = "\n".join((PREAMBLE, VALIDATE_CODE, AGENT_TRAIN_CODE))
PREDICT_CODE = (
    PREAMBLE
    + "\n"
    + r"""
pipeline_state.load('working/checkpoint.pt')
test_records=json.loads(Path('test_records.json').read_text())
prediction(test_records,os.environ.get('ACE_SUBMISSION_DIRECTORY','submission'))
"""
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    request = json.loads(args.request.read_text())
    spec = request["task_protocol"]
    f = request["fidelity"]
    protocol = spec["fidelities"][f]
    from ace.protocol import file_ref, verify_ref
    from ace.execution.interpreter import Interpreter
    import pandas as pd

    public = Path(spec["task"]["public_data_path"])
    folder = args.response.parent
    code = request["snapshot"]["files"]["solution.py"]
    if "validation.py" in request["snapshot"]["files"]:
        raise ValueError("Reserved validation adapter filename")
    if request["operation"] == "evaluate":
        failure = request["snapshot"]["method_config"].get("generation", {}).get("preparation_failure")
        if failure:
            args.response.write_text(json.dumps(failure, indent=2) + "\n")
            return
        curriculum = spec["data"].get("selection", {}).get("mode") == "task_curriculum"
        manifest = spec["data"]["manifests"]["D" if curriculum else f]
        work = folder / "work"
        work.mkdir()
        (work / "working").mkdir()
        sample_rows = json.loads(verify_ref(manifest).read_text())["samples"]
        ids = [r["sample_id"] for r in sample_rows]
        train_records = [r for r in records(spec, "train") if r["image_id"] in ids]
        val_records = records(spec, "validation")
        stage_public(public, work, train_records + val_records)
        (work / "train_records.json").write_text(json.dumps(train_records))
        (work / "validation_records.json").write_text(json.dumps(val_records))
        shutil.copy2(verify_ref(spec["task"]["validation_ref"]), work / "validation.py")
        input_refs = [file_ref(p) for p in (work / "input").rglob("*") if p.is_file()]
        input_refs += [
            file_ref(work / p) for p in ("train_records.json", "validation_records.json", "validation.py")
        ]
        shutil.copy2(manifest["path"], work / "fixed_manifest.json")
        context = dict(
            seed=protocol["seed"],
            schedule=protocol["schedule"],
            selected_ids=ids,
            fidelity=f,
            operation_deadline=min(request["absolute_monotonic_deadline"], started + request["timeout_s"]),
            final_plan=request.get("final_plan"),
        )
        context["generation"] = spec["generator"].get("generation", {}).get("enabled", False)
        context["runtime_options"] = {}
        context["hardware"] = spec["resource"].get("hardware")
        context["cpu_count"] = spec["resource"]["cpu_count"]
        from ace.generation.assets import stage_assets

        context["execution_contract"] = (
            request["snapshot"]["method_config"]
            .get("generation", {})
            .get("plan", {})
            .get("execution_contract")
        )
        context["assets"] = stage_assets(
            request["snapshot"]["method_config"].get("generation", {}).get("assets", {}), work
        )
        if curriculum:
            from ace.data.coreset import load_policy

            selection_policy_ref = spec["data"]["selection"]["policy"]
            selection_policy, selection_arrays = load_policy(verify_ref(selection_policy_ref))
            if f != "F":
                context.update(curriculum=selection_policy, fidelity=f)
                shutil.copy2(verify_ref(selection_policy["arrays"]), work / "curriculum_arrays.npz")
        (work / "context.json").write_text(json.dumps(context))
        from ace.models import write_snapshot

        write_snapshot(request["snapshot"]["files"], work)
        if protocol["schedule"]["unit"] == "wall_clock":
            if f != "F" or protocol["checkpoint_rule"] != "best_validation":
                raise ValueError("Budgeted schedule requires F/best_validation")
        elif protocol["schedule"]["unit"] == "agent_plan":
            if f not in ("L",) or protocol["checkpoint_rule"] != "agent_declared":
                raise ValueError("Agent training plan requires L")
        else:
            raise ValueError("Expected L agent_plan or F wall_clock schedule")
        policy = dict(
            mode="coreset_only",
            phase="coreset",
            selection_method="agent_fixed",
            fidelity=f,
            fixed_manifest=file_ref(work / "fixed_manifest.json"),
            protocol_id=request["protocol_id"],
            node_id=request["node_id"],
            audit_path=str(work / "working/audit.json"),
        )
        os.environ["ACE_CORESET_POLICY"] = json.dumps(policy)
        script = AGENT_CODE
    else:
        record = request["evaluation"]
        work = Path(record["report"]["work_directory"])
        verify_ref(record["report"]["artifacts"]["checkpoint"])
        submission = work / "submission_attempts" / folder.name
        submission.mkdir(parents=True, exist_ok=False)
        os.environ["ACE_SUBMISSION_DIRECTORY"] = str(submission)
        test_records = records(spec, "test")
        stage_public(public, work, test_records, include_targets=False)
        (work / "test_records.json").write_text(json.dumps(test_records))
        os.environ.pop("ACE_CORESET_POLICY", None)
        script = PREDICT_CODE
    stage_validation_tool(work)
    os.environ.update(HF_HOME=str(work / "cache/huggingface"), TORCH_HOME=str(work / "cache/torch"))
    remaining = request["timeout_s"] - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError("Data preparation exhausted operation deadline")
    from ace.execution.interface import configure_framework_paths

    if spec["generator"].get("generation", {}).get("enabled"):
        configure_framework_paths(work)
    interpreter = Interpreter(work, timeout=remaining)
    try:
        result = interpreter.run(script)
    finally:
        interpreter.cleanup_session()
    (folder / "console.log").write_text("".join(result.term_out))
    from ace.models import verify_snapshot

    verify_snapshot(request["snapshot"]["files"], work)
    if result.exc_type:
        response = dict(
            status="FAILED",
            failure_reason="code/runtime: " + result.exc_type,
            traceback="".join(result.term_out)[-16000:],
        )
    elif request["operation"] == "evaluate":
        if (work / "solution.py").read_text() != code:
            raise ValueError("Candidate source changed during execution")
        for ref in input_refs:
            verify_ref(ref)
        report = json.loads((work / "working/training_report.json").read_text())
        previous = next((n for n in request["tree_summary"] if n["node_id"] == request["node_id"]), {})
        for old_f in ["L"]:
            old = previous.get(old_f)
            if old and old["status"] == "VALID":
                old_profile = old["report"]["timing"]
                for key in ["initial_state_sha256", "batch_size", "image_size"] + (
                    ["training_plan"] if spec["fidelities"]["L"]["schedule"]["unit"] == "agent_plan" else []
                ):
                    if report[key] != old_profile[key]:
                        raise ValueError("Fidelity changed initialization/batch/input rule: " + key)
        audit = json.loads((work / "working/audit.json").read_text())
        fits = [e for e in audit["events"] if e["kind"] == "fit"]
        if len(fits) != 1 or fits[0]["status"] != "complete" or set(fits[0]["selected_ids"]) != set(ids):
            raise ValueError("Training audit mismatch")
        validate_agent_owned_report(report, protocol["schedule"])
        if report["operation_deadline"] != context["operation_deadline"]:
            raise ValueError("Agent training deadline differs from controller")
        expected_count = spec["data"]["selection"]["counts"][f] if curriculum and f != "F" else len(ids)
        from ace.execution.training import validate_epoch_coverage

        validate_epoch_coverage(report["epochs"], expected_count)
        if curriculum:
            from ace.data.coreset import validate_curriculum_report

            validate_curriculum_report(report, selection_policy, selection_arrays, f, allow_resampling=True)
            if (
                f != "F"
                and file_ref(work / "curriculum_arrays.npz")["sha256"] != selection_policy["arrays"]["sha256"]
            ):
                raise ValueError("Curriculum arrays mutated")
        verify_ref(spec["task"]["validation_ref"])
        score_code = r"""import json, numpy as np
from pathlib import Path
import validation
r = validation.score('working/validation/submission.csv', json.loads(Path('validation_records.json').read_text()), 'input')
from ace.execution.interface import check_validation_result
check_validation_result(r, json.loads(Path('validation_records.json').read_text()))
assert np.isfinite(float(r['score']))
Path('working/independent_validation.json').write_text(json.dumps(r, allow_nan=False))"""
        remaining = request["timeout_s"] - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Independent validation deadline")
        scorer = Interpreter(work, timeout=remaining)
        try:
            scored = scorer.run(score_code)
        finally:
            scorer.cleanup_session()
        (folder / "independent_validation.log").write_text("".join(scored.term_out))
        if scored.exc_type:
            raise ValueError("Independent validation failed: " + "".join(scored.term_out)[-4000:])
        metric = json.loads((work / "working/independent_validation.json").read_text())
        measured = json.loads((work / "working/validation.json").read_text())
        if abs(float(metric["score"]) - float(measured["score"])) > 1e-06:
            raise ValueError("Independent validation metric mismatch")
        (folder / "validation.json").write_text(json.dumps(metric, indent=2))
        import resource

        peak_ram = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024
        within = (
            report["peak_gpu_bytes"] <= spec["resource"]["gpu_memory_bytes"]
            and peak_ram <= spec["resource"]["ram_bytes"]
        )
        provenance = dict(
            binding=request["expected_binding"],
            training=report,
            audit=audit,
            peak_ram_bytes=peak_ram,
            runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (folder / "provenance.json").write_text(json.dumps(provenance, indent=2))
        response = dict(
            status="VALID",
            binding=request["expected_binding"],
            raw_metric=metric["score"],
            checks=dict(
                schedule_complete=True,
                split_verified=True,
                sample_coverage=all(
                    (e.get("coverage", {}).get("complete_case_coverage", True) for e in report["epochs"])
                ),
                training_pool_verified=True,
                metric_protocol=True,
                resources_within_limits=within,
                fresh_initialization=True,
            ),
            completed_schedule=protocol["schedule"],
            artifacts=dict(
                checkpoint=file_ref(work / "working/checkpoint.pt"),
                validation_predictions=file_ref(work / "working/validation/submission.csv"),
                provenance=file_ref(folder / "provenance.json"),
            ),
            work_directory=str(work),
            validation=metric,
            timing=report,
        )
        if curriculum:
            response["artifacts"]["selection_policy"] = selection_policy_ref
        for p in sorted((work / "working/validation").rglob("*")):
            if not p.is_file():
                continue
            response["artifacts"]["prediction_" + hashlib.sha256(str(p).encode()).hexdigest()[:16]] = (
                file_ref(p)
            )
    else:
        verify_ref(record["report"]["artifacts"]["checkpoint"])
        check_prediction_csv(submission / "submission.csv", public / "sample_submission.csv")
        for name, data in [
            ("method_config", request["snapshot"]["method_config"]),
            ("environment", spec["resource"].get("environment", {})),
            (
                "provenance",
                dict(
                    source_evaluation_id=record["evaluation_id"],
                    binding=record["report"]["binding"],
                    fidelity=record["fidelity"],
                ),
            ),
        ]:
            (folder / f"{name}.json").write_text(json.dumps(data, indent=2))
        artifacts = dict(
            checkpoint=record["report"]["artifacts"]["checkpoint"],
            predictions=file_ref(submission / "submission.csv"),
            code=file_ref(work / "solution.py"),
            config=file_ref(folder / "method_config.json"),
            environment=file_ref(folder / "environment.json"),
            provenance=file_ref(folder / "provenance.json"),
        )
        response = dict(
            status="VALID",
            source_evaluation_id=record["evaluation_id"],
            predictions_valid=True,
            provenance_valid=True,
            artifacts=artifacts,
            test_score_revealed_to_search=False,
        )
        for p in sorted(submission.rglob("*")):
            if p.is_file():
                response["artifacts"]["prediction_" + hashlib.sha256(str(p).encode()).hexdigest()[:16]] = (
                    file_ref(p)
                )
    args.response.write_text(json.dumps(response, indent=2) + "\n")


if __name__ == "__main__":
    main()
