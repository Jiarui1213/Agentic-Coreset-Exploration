"""Fixed training-entry check for generated candidate programs."""

import json, os, shutil, time
from pathlib import Path
from ace.generation.assets import stage_assets
from ace.protocol import file_ref, verify_ref
from ace.models import write_snapshot, verify_snapshot
from ace.execution.interface import stage_public, records, stage_validation_tool


class ModuleCheckError(ValueError):
    pass


CODE = r"""import importlib, json, random, hashlib
from pathlib import Path
import numpy as np, torch, pandas as pd
import validation as validation_metric
torch.set_num_threads(2)
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
ctx = json.loads(Path('context.json').read_text())
candidate = importlib.import_module('solution')
assert Path(candidate.__file__).resolve().is_relative_to(Path.cwd())
for name in ('prepare_data', 'build_pipeline'):
    assert callable(getattr(candidate, name)), name
rows = json.loads(Path('train_records.json').read_text())
assert [r['image_id'] for r in rows] == ctx['ids']
environment = dict(seed=42, device='cuda', sample_ids=ctx['ids'], train_records=rows, input_dir='input', work_dir='working/native', assets=ctx.get('assets', {}), hardware=ctx.get('hardware'), runtime_options={})
Path(environment['work_dir']).mkdir(parents=True, exist_ok=True)
prepared = candidate.prepare_data(environment)
loader_fn = getattr(candidate, 'make_train_loader', None)
loader = loader_fn(prepared, ctx['ids']) if callable(loader_fn) else []
first = next(iter(loader), None)
items = [] if first is None else [first]
seen = [i for item in items for i in item['sample_ids']]
if any((i not in ctx['ids'] for i in seen)):
    raise ValueError('Loader must report real requested case IDs, not batch positions')
assert all(('batch' in item for item in items))

def observe(value, depth=0):
    if depth > 4:
        return {'type': type(value).__name__}
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        if np.issubdtype(value.dtype, np.number):
            assert np.isfinite(value).all()
        return {'shape': list(value.shape), 'dtype': str(value.dtype), 'finite': True}
    if isinstance(value, dict):
        return {str(k): observe(v, depth + 1) for k, v in list(value.items())[:20]}
    if isinstance(value, (tuple, list)):
        return [observe(v, depth + 1) for v in value[:4]]
    return value if isinstance(value, (str, int, float, bool, type(None))) else {'type': type(value).__name__}
observations = dict(scope='two training cases only; no validation/test', task=ctx['task'], sample_ids=seen, permitted_training_metadata=rows, batches=observe(items), optimizer_steps=0, checkpoint_roundtrip=False)
for row in rows:
    assert all(((Path('input') / p).is_file() for p in row['input_files'] + row['target_files']))
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)
recipe = candidate.build_pipeline(dict(environment, native_data=prepared))
if not isinstance(recipe, dict):
    raise TypeError(f"build_pipeline(context) returned {type(recipe).__name__}; expected dict. Return a dictionary with 'training_plan', 'train', 'predict_cases', and 'model' or both 'save_state' and 'load_state'. Function entries must be callable objects. Modify the return value of build_pipeline(context); a module-level variable named recipe does not satisfy this contract.")
from ace.execution.interface import PipelineState
state_io = PipelineState(recipe, 'cuda')
assert callable(recipe.get('train')), 'Expose train(runtime) for agent-owned training'
from ace.execution.training import validate_training_plan
validate_training_plan(recipe['training_plan'])
observations['training_plan'] = recipe['training_plan']
state_io.mode(True)
from ace.execution.training import TrainingHealth, training_loss
health = TrainingHealth(recipe)
result = None
try:
    smoke_attempt = -1
    attempts = 0 if callable(recipe.get('train_step')) and (not items) or not any((callable(recipe.get(k)) for k in ('train_step', 'fit_cases'))) else 8
    loss = None
    for smoke_attempt in range(attempts):
        if callable(recipe.get('train_step')):
            result = recipe['train_step'](items[0]['batch'])
        else:
            result = recipe['fit_cases'](rows)
        loss = training_loss(result)
        if not health.consecutive_bad:
            break
    observations['training_health'] = health.report()
    observations['optimizer_steps'] = health.steps
finally:
    health.close()
observations['fit_calls'] = smoke_attempt + 1
if not observations['fit_calls']:
    observations['training_step_status'] = 'deferred_agent_loop'
    observations['warning'] = 'Training is deferred to the candidate-owned loop; no optional step helper ran.'
observations['optimizer_update_check'] = 'observed prediction-model optimizer hooks and backward gradients'
observations['loss_reported'] = loss is not None
if loss is not None:
    observations['loss'] = loss
observations['deferred_checks'] = ['full_resolution_prediction', 'metric_fixture', 'checkpoint_roundtrip', 'candidate_diagnostics']
Path('working/execution_observations.json').write_text(json.dumps(observations, allow_nan=False))
print('TRUSTED_MODULE_CHECK_COMPLETED', flush=True)"""


def run_entry(spec, files, identity, folder, deadline, assets=None):
    from ace.execution.interpreter import Interpreter

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    work = folder / "work"
    work.mkdir()
    (work / "working").mkdir()
    train = records(spec, "train")[:2]
    ids = [r["image_id"] for r in train]
    if len(train) != 2:
        raise ValueError("Need two training records")
    stage_public(spec["task"]["public_data_path"], work, train)
    (work / "train_records.json").write_text(json.dumps(train))
    shutil.copy2(verify_ref(spec["task"]["validation_ref"]), work / "validation.py")
    stage_validation_tool(work)
    write_snapshot(files, work)
    if "validation.py" in files:
        raise ValueError("Candidate cannot own the frozen validation adapter")
    context = dict(
        task=spec["task"]["task_id"],
        ids=ids,
        assets=stage_assets(assets or {}, work),
        hardware=spec["resource"].get("hardware"),
    )
    (work / "context.json").write_text(json.dumps(context))
    input_refs = {str(p.relative_to(work)): file_ref(p) for p in (work / "input").rglob("*") if p.is_file()}
    input_refs["train_records.json"] = file_ref(work / "train_records.json")
    input_refs["validation.py"] = file_ref(work / "validation.py")
    os.environ.pop("ACE_CORESET_POLICY", None)
    timeout = min(
        deadline - time.monotonic(), spec["generator"]["generation"].get("module_check_timeout_s", 180)
    )
    if timeout <= 0:
        raise TimeoutError("Module check deadline")
    interpreter = Interpreter(work, timeout=timeout)
    try:
        result = interpreter.run(CODE)
    finally:
        interpreter.cleanup_session()
    log = folder / "console.log"
    log.write_text("".join(result.term_out))
    passed = (
        result.exc_type is None
        and time.monotonic() <= deadline
        and ("TRUSTED_MODULE_CHECK_COMPLETED" in log.read_text())
    )
    verify_snapshot(files, work)
    for ref in input_refs.values():
        verify_ref(ref)
    report = dict(
        identity=identity,
        kind="smoke",
        exit_code=0 if passed else 1,
        log_artifact=file_ref(log),
        checker_version="whole-training-entry-v1",
        sample_ids=ids,
        input_refs=input_refs,
        checks=dict(training_entry_smoke=dict(status="passed" if passed else "failed", evidence=str(log))),
    )
    observations = work / "working/execution_observations.json"
    if observations.exists():
        report["observations_artifact"] = file_ref(observations)
    elif passed:
        raise ModuleCheckError("Missing execution observations")
    (folder / "report.json").write_text(json.dumps(report, indent=2))
    if not passed:
        raise ModuleCheckError("Official native module check failed: " + log.read_text()[-12000:])
    return report
