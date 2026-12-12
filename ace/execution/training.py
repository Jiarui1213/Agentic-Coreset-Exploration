"""Training support for ACE."""

import math
import time


def agent_final_schedule():
    return dict(
        unit="wall_clock",
        rule="train_until_deadline_or_validation_early_stop",
        early_stopping_source="candidate_training_plan",
        min_epochs=1,
        validation_every_epochs=1,
        estimate_safety=1.25,
    )


L_STOPPING_POLICY = "three-small-best-gains-v1"


def agent_schedule(*, efficient_validation=False):
    result = dict(unit="agent_plan", rule="candidate_declares_training_duration_and_stopping")
    if efficient_validation:
        result["stopping_policy"] = L_STOPPING_POLICY
    return result


def validate_validation_cadence(value):
    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("validation_every_epochs must be a positive integer or null (terminal only)")


def validate_training_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError("build_recipe must declare training_plan")
    validate_validation_cadence(plan.get("validation_every_epochs", 1))
    if type(plan.get("max_epochs")) is not int or plan["max_epochs"] < 1:
        raise ValueError("Agent must choose positive max_epochs")
    if plan.get("checkpoint_rule") not in ("best_validation", "last_epoch"):
        raise ValueError("Agent must choose checkpoint_rule")
    for key in ["patience", "overfit_patience"]:
        if key not in plan or (plan[key] is not None and (type(plan[key]) is not int or plan[key] < 1)):
            raise ValueError("Agent must declare positive or null " + key)
    if (
        type(plan.get("min_delta")) not in (int, float)
        or not math.isfinite(plan["min_delta"])
        or plan["min_delta"] < 0
    ):
        raise ValueError("Agent must declare finite nonnegative min_delta")


def resolve_final_schedule(schedule, plan):
    validate_training_plan(plan)
    return dict(
        schedule,
        **{k: plan[k] for k in ("patience", "min_delta", "overfit_patience")},
        validation_every_epochs=plan.get(
            "validation_every_epochs", schedule.get("validation_every_epochs", 1)
        ),
    )


def validate_final_schedule(schedule):
    if (
        schedule.get("unit") != "wall_clock"
        or schedule.get("rule") != "train_until_deadline_or_validation_early_stop"
        or schedule.get("early_stopping_source") != "candidate_training_plan"
    ):
        raise ValueError("Unknown final training schedule")
    if "count" in schedule:
        raise ValueError("Budgeted F has no fixed epoch count")
    for key in ["min_epochs"]:
        if type(schedule.get(key)) is not int or schedule[key] < 1:
            raise ValueError("Invalid F " + key)
    validate_validation_cadence(schedule.get("validation_every_epochs", 1))
    if schedule.get("early_stopping_source") == "candidate_training_plan" and "patience" not in schedule:
        if (
            type(schedule.get("estimate_safety")) not in (int, float)
            or not math.isfinite(schedule["estimate_safety"])
            or schedule["estimate_safety"] < 1
        ):
            raise ValueError("Invalid F estimate_safety")
        return
    for key in ["patience", "overfit_patience"]:
        if key not in schedule or (
            schedule[key] is not None and (type(schedule[key]) is not int or schedule[key] < 1)
        ):
            raise ValueError("Invalid F " + key)
    for key in ["min_delta", "estimate_safety"]:
        if type(schedule.get(key)) not in (int, float) or not math.isfinite(schedule[key]):
            raise ValueError("Invalid F " + key)
    if schedule["min_delta"] < 0 or schedule["estimate_safety"] < 1:
        raise ValueError("Invalid F early stopping/estimate parameters")


class EarlyStop:

    def __init__(self, schedule):
        validate_final_schedule(schedule)
        self.schedule = schedule
        self.best = None
        self.best_epoch = None
        self.significant_best = None
        self.stale = 0
        self.overfit = 0
        self.previous_loss = None

    def observe(self, epoch, score, loss):
        if not math.isfinite(score) or not math.isfinite(loss):
            raise ValueError("Nonfinite F metric/loss")
        improved = self.best is None or score > self.best
        if improved:
            self.best = score
            self.best_epoch = epoch
        if self.significant_best is None or score > self.significant_best + self.schedule["min_delta"]:
            self.significant_best = score
            self.stale = 0
        else:
            self.stale += 1
        falling_loss = self.previous_loss is not None and loss < self.previous_loss
        below_best = score < self.best - self.schedule["min_delta"]
        self.overfit = self.overfit + 1 if falling_loss and below_best else 0
        self.previous_loss = loss
        reason = None
        if epoch >= self.schedule["min_epochs"]:
            if (
                self.schedule["overfit_patience"] is not None
                and self.overfit >= self.schedule["overfit_patience"]
            ):
                reason = "OVERFIT_TREND"
            elif self.schedule["patience"] is not None and self.stale >= self.schedule["patience"]:
                reason = "VALIDATION_PLATEAU"
        return (improved, reason)


class BestProgressStop:

    def __init__(self, min_delta):
        self.min_delta = min_delta
        self.best = None
        self.best_epoch = None
        self.stale = 0

    def observe(self, epoch, score):
        if not math.isfinite(score):
            raise ValueError("Nonfinite L validation metric")
        previous = self.best
        improved = previous is None or score > previous
        if improved:
            self.best = score
            self.best_epoch = epoch
        if previous is not None:
            self.stale = self.stale + 1 if self.best - previous <= self.min_delta else 0
        return (improved, "VALIDATION_PLATEAU" if self.stale >= 3 else None)


def coverage(selected_ids, observed_ids):
    allowed = set(selected_ids)
    seen = list(observed_ids)
    if not seen:
        raise ValueError("Training loader produced no samples; check batch_size and drop_last")
    outside = set(seen) - allowed
    if outside:
        raise ValueError("Native loader used unselected case IDs: " + str(sorted(outside)))
    unique = set(seen)
    return dict(
        requested_samples=len(allowed),
        unique_samples=len(unique),
        sample_exposures=len(seen),
        repeated_samples=len(seen) - len(unique),
        missing_samples=len(allowed - unique),
        complete_case_coverage=unique == allowed,
    )


def validate_epoch_coverage(epochs, expected_count):
    for row in epochs:
        c = row.get("coverage", {})
        unique = c.get("unique_samples", 0)
        if (
            row.get("samples", 0) <= 0
            or row.get("update_steps", row.get("optimizer_steps", 0)) <= 0
            or c.get("requested_samples") != expected_count
            or (not 0 < unique <= expected_count)
            or (c.get("sample_exposures") != row["samples"])
            or (row["samples"] < unique)
            or (c.get("missing_samples") != expected_count - unique)
            or (c.get("repeated_samples") != row["samples"] - unique)
            or (c.get("complete_case_coverage") != (unique == expected_count))
        ):
            raise ValueError("Inconsistent recorded training exposure")


def training_loss(result):
    if isinstance(result, dict):
        result = next((result[k] for k in ("loss", "total", "train_loss") if result.get(k) is not None), None)
    elif isinstance(result, (tuple, list)):
        result = result[0] if result else None
    if result is None:
        return None
    if hasattr(result, "detach"):
        result = result.detach().float().mean().item()
    value = float(result)
    if not math.isfinite(value):
        raise ValueError("Nonfinite training loss/diagnostic")
    return value


class TrainingHealth:

    def __init__(self, recipe, limit=8):
        import torch
        from torch.optim.optimizer import register_optimizer_step_post_hook

        self.steps = 0
        self.backward_passes = 0
        self.bad_backward_passes = 0
        self.consecutive_bad = 0
        self.limit = limit
        self._pending = False
        self._bad = False
        self._handles = []
        model = recipe.get("model")
        self.parameters = list(model.parameters()) if isinstance(model, torch.nn.Module) else []
        self.ids = {id(p) for p in self.parameters if p.requires_grad}
        self._torch = torch
        for p in self.parameters:
            if p.requires_grad:
                self._handles.append(p.register_hook(self._gradient))
        if self.ids:
            self._handles.append(register_optimizer_step_post_hook(self._step))

    def _gradient(self, gradient):
        if not self._pending:
            self._pending = True
            self._bad = False
            self._torch.autograd.Variable._execution_engine.queue_callback(self._backward_done)
        values = gradient.coalesce().values() if gradient.is_sparse else gradient
        if not bool(self._torch.isfinite(values).all()):
            self._bad = True
        return gradient

    def _backward_done(self):
        self._pending = False
        self.backward_passes += 1
        if self._bad:
            self.bad_backward_passes += 1
            self.consecutive_bad += 1
            if self.consecutive_bad >= self.limit:
                raise ValueError(
                    f"NONFINITE_TRAINING_GRADIENTS: {self.consecutive_bad} consecutive backward passes have nonfinite prediction-model gradients without a successful model optimizer step. A finite scalar loss is not evidence of training. Check AMP overflow, divisions, square roots and SSIM/FFT losses; compute sensitive losses in FP32 with autocast disabled or use stable full-precision training. Do not replace predictions with inputs or suppress this error."
                )
        else:
            self.consecutive_bad = 0

    def _step(self, optimizer, args, kwargs):
        if any((id(p) in self.ids for group in optimizer.param_groups for p in group["params"])):
            if any((not bool(self._torch.isfinite(p).all()) for p in self.parameters)):
                raise ValueError("NONFINITE_MODEL_PARAMETERS after optimizer step")
            self.steps += 1
            self.consecutive_bad = 0

    def finish(self):
        if self.ids and self.bad_backward_passes and (not self.steps):
            raise ValueError(
                "NO_SUCCESSFUL_MODEL_UPDATE: training ended after nonfinite gradients with zero observed prediction-model optimizer steps. Fix numerical stability/AMP scaling before accepting this checkpoint."
            )
        return self.report()

    def report(self):
        return dict(
            observed_model_optimizer_steps=self.steps,
            backward_passes=self.backward_passes,
            nonfinite_backward_passes=self.bad_backward_passes,
            consecutive_nonfinite_backward_passes=self.consecutive_bad,
            scope="prediction model" if self.ids else "not_applicable: no trainable torch model",
        )

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()


TRAINING_POLICY = "agent-owned-v1"


def enabled(spec):
    return spec.get("generator", {}).get("generation", {}).get("training_loop") == TRAINING_POLICY


class TrainingRuntime:

    def __init__(
        self,
        *,
        plan,
        fidelity,
        sample_ids,
        deadline,
        validate,
        save_best,
        restore_best,
        curriculum=None,
        stopping_policy=None,
        schedule=None,
        validation_estimate_s=10.0,
        wrap_seconds=5.0,
        clock=time.monotonic,
    ):
        validate_training_plan(plan)
        self.plan = dict(plan)
        self.fidelity = fidelity
        self.sample_ids = list(sample_ids)
        self.deadline = deadline
        self.curriculum = curriculum
        self._clock = clock
        self._validate = validate
        self._save_best = save_best
        self._restore_best = restore_best
        self._validation_estimate = max(0.0, validation_estimate_s)
        self._wrap = max(0.0, wrap_seconds)
        self._stopper = (
            BestProgressStop(plan["min_delta"])
            if fidelity != "F" and stopping_policy == L_STOPPING_POLICY
            else None
        )
        self._final_stopper = (
            EarlyStop(resolve_final_schedule(schedule, plan)) if fidelity == "F" and schedule else None
        )
        self.epochs = []
        self.curriculum_entries = []
        self._active = None
        self._epoch_started = None
        self._stop_reason = None
        self.best_score = None
        self.best_epoch = None
        self.train_seconds = 0.0
        self.validation_seconds = 0.0
        self.validation_total_seconds = 0.0

    @property
    def training_deadline(self):
        return self.deadline - self._wrap - 2 * self._validation_estimate

    def remaining_seconds(self):
        return max(0.0, self.deadline - self._clock())

    def should_stop(self):
        if self._stop_reason:
            return True
        if self._clock() >= self.training_deadline:
            return True
        return self.fidelity != "F" and self._active is None and (len(self.epochs) >= self.plan["max_epochs"])

    def epoch_ids(self, epoch):
        if self._active is not None or epoch != len(self.epochs) + 1:
            raise ValueError("Record the current round before requesting the next round")
        if self.fidelity != "F" and epoch > self.plan["max_epochs"]:
            raise ValueError("L round exceeds the declared curriculum cap")
        self._active = (
            self.curriculum.selection(epoch - 1)
            if self.curriculum
            else dict(epoch=epoch, sample_ids=list(self.sample_ids))
        )
        self._epoch_started = self._clock()
        return list(self._active["sample_ids"])

    def record_epoch(self, sample_ids, steps, loss=None):
        if self._active is None:
            raise ValueError("Call epoch_ids before recording a round")
        seen = list(sample_ids)
        details = coverage(self._active["sample_ids"], seen)
        if type(steps) is not int or steps <= 0:
            raise ValueError("Record a positive number of actual training steps")
        if loss is not None and (not math.isfinite(float(loss))):
            raise ValueError("Nonfinite training loss")
        seconds = max(0.0, self._clock() - self._epoch_started)
        self.train_seconds += seconds
        row = dict(
            epoch=len(self.epochs) + 1,
            samples=len(seen),
            update_steps=steps,
            optimizer_steps=steps,
            train_loss=float(loss) if loss is not None else 0.0,
            loss_reported=loss is not None,
            seconds=seconds,
            coverage=details,
        )
        self.epochs.append(row)
        if self.curriculum:
            self.curriculum_entries.append(dict(self._active, observed_sample_ids=seen))
        self._active = None
        print("EPOCH", row["epoch"], "SAMPLES", row["samples"], "STEPS", steps, flush=True)
        return dict(row)

    def validate(self):
        if not self.epochs or self._active is not None:
            raise ValueError("Record trained samples before validation")
        row = self.epochs[-1]
        if "validation_score" in row:
            return row["validation_score"]
        started = self._clock()
        score = float(self._validate())
        if not math.isfinite(score):
            raise ValueError("Nonfinite validation score")
        self.validation_seconds = max(0.0, self._clock() - started)
        self.validation_total_seconds += self.validation_seconds
        self._validation_estimate = max(self._validation_estimate, self.validation_seconds)
        row["validation_score"] = score
        row["validation_seconds"] = self.validation_seconds
        if self._stopper:
            _, self._stop_reason = self._stopper.observe(row["epoch"], score)
        elif self._final_stopper:
            _, self._stop_reason = self._final_stopper.observe(row["epoch"], score, row["train_loss"])
        if self.best_score is None or score > self.best_score:
            self._save_best()
            self.best_score, self.best_epoch = (score, row["epoch"])
        print("VALIDATION", row["epoch"], score, "BEST", self.best_score, flush=True)
        return score

    def finish(self):
        partial = self._active is not None
        if partial and self.best_score is None:
            raise ValueError("No validated checkpoint: record the partial round before returning")
        if not self.epochs:
            raise ValueError("Training returned without any recorded training")
        if not partial and "validation_score" not in self.epochs[-1]:
            if self.best_score is None or self.remaining_seconds() > self._wrap + self._validation_estimate:
                self.validate()
        if self.best_score is None:
            raise ValueError("Training produced no validation checkpoint")
        self._restore_best()
        reason = self._stop_reason
        if not reason:
            if partial or self._clock() >= self.training_deadline:
                reason = "BUDGET_EXHAUSTED"
            elif self.fidelity != "F" and len(self.epochs) >= self.plan["max_epochs"]:
                reason = "MAX_EPOCHS"
            else:
                reason = "AGENT_RETURNED"
        report = dict(
            training_execution=TRAINING_POLICY,
            epochs=self.epochs,
            training_plan=self.plan,
            best_epoch=self.best_epoch,
            best_validation_score=self.best_score,
            checkpoint_rule="best_validation",
            stop_reason=reason,
            partial_epoch_discarded=partial,
            training_deadline=self.training_deadline,
            operation_deadline=self.deadline,
            stopped_at=self._clock(),
            tail_seconds=self._wrap,
            train_seconds=self.train_seconds,
            validation_seconds=self.validation_seconds,
            validation_total_seconds=self.validation_total_seconds,
            final_validation_reused=True,
            training_coverage_policy="recorded-exposure-v1",
        )
        if self.curriculum:
            entries = self.curriculum_entries
            report["curriculum"] = dict(
                epochs=entries,
                unique_ids=sorted({i for e in entries for i in e["observed_sample_ids"]}),
                requested_unique_ids=sorted({i for e in entries for i in e["sample_ids"]}),
                exposures=sum((len(e["observed_sample_ids"]) for e in entries)),
                switch_epoch=self.curriculum.switch + 1,
            )
        return report


def validate_report(report, schedule):
    if report.get("training_execution") != TRAINING_POLICY:
        raise ValueError("Expected agent-owned training report")
    validate_training_plan(report["training_plan"])
    epochs = report["epochs"]
    if not epochs or [r["epoch"] for r in epochs] != list(range(1, len(epochs) + 1)):
        raise ValueError("Missing training history")
    if schedule["unit"] != "wall_clock" and len(epochs) > report["training_plan"]["max_epochs"]:
        raise ValueError("L exceeds its curriculum cap")
    measured = [r for r in epochs if r.get("validation_score") is not None]
    if not measured or any((not math.isfinite(r["validation_score"]) for r in measured)):
        raise ValueError("Missing finite validation measurements")
    best = max(measured, key=lambda r: r["validation_score"])
    if (
        report["best_epoch"] != best["epoch"]
        or report["best_validation_score"] != best["validation_score"]
        or report["checkpoint_rule"] != "best_validation"
    ):
        raise ValueError("Best checkpoint differs from recorded validation")
    for key in ("train_seconds", "validation_seconds", "validation_total_seconds"):
        if not math.isfinite(report[key]) or report[key] < 0:
            raise ValueError("Invalid training timing")


AGENT_TRAIN_CODE = r"""import shutil
from ace.execution.training import TrainingRuntime
from ace.data.coreset import Curriculum
from ace.execution.training import TrainingHealth
training_plan = recipe['training_plan']
if ctx.get('generation') and training_plan != ctx['execution_contract']['training_plan']:
    raise ValueError('Executable training plan changed since entry smoke')
if not callable(recipe.get('train')):
    raise ValueError('Agent-owned pipeline must expose train(runtime)')
curriculum = None
if ctx.get('curriculum'):
    with np.load('curriculum_arrays.npz', allow_pickle=False) as archive:
        curriculum = Curriculum(ctx['curriculum'], {k: archive[k] for k in archive.files}, ctx['fidelity'], training_plan['max_epochs'])

def save_best():
    pipeline_state.save('working/checkpoint.pt')
    target = Path('working/best_validation')
    if target.exists():
        shutil.rmtree(target)
    Path('working/validation').replace(target)
    shutil.copy2('working/validation.json', 'working/best_validation.json')

def restore_best():
    pipeline_state.load('working/checkpoint.pt')
    target = Path('working/validation')
    if target.exists():
        shutil.rmtree(target)
    Path('working/best_validation').replace(target)
    shutil.copy2('working/best_validation.json', 'working/validation.json')

def validate():
    score = validate_model()
    torch.cuda.synchronize()
    pipeline_state.mode(True)
    return score
final_plan = ctx.get('final_plan') or {}
runtime = TrainingRuntime(plan=training_plan, fidelity=ctx['fidelity'], sample_ids=ctx['selected_ids'], deadline=ctx['operation_deadline'], validate=validate, save_best=save_best, restore_best=restore_best, curriculum=curriculum, stopping_policy=ctx['schedule'].get('stopping_policy'), schedule=ctx['schedule'], validation_estimate_s=final_plan.get('validation_estimate_s', 10.0), wrap_seconds=final_plan.get('tail_seconds', 5.0))
health = TrainingHealth(recipe)
try:
    with TrainingSession().training('fit', train.image_id.tolist(), validation_ids=val.image_id.tolist(), selection_description='agent-owned training with frozen case curriculum') as selection:
        if set((selection._source_ids[i] for i in selection.indices)) != set(ctx['selected_ids']):
            raise ValueError('Manifest selection mismatch')
        pipeline_state.mode(True)
        recipe['train'](runtime)
        health.finish()
        details = runtime.finish()
    details.update(seed=seed, image_size=size, batch_size=batch, selected_ids=ctx['selected_ids'], peak_gpu_bytes=max(torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()), initialization='fresh_from_declared_source', initial_state_sha256=initial_hash, training_health=health.report(), validation_analysis_status='not_run_optional_diagnostic', performance={'collection': 'agent-owned loop; no loader instrumentation', 'runtime_options': ctx.get('runtime_options', {})})
finally:
    health.close()
Path('working/training_report.json').write_text(json.dumps(details, allow_nan=False))
print('Final Validation Metric:', details['best_validation_score'], flush=True)"""
