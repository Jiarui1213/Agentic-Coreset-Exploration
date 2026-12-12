"""Feedback support for ACE."""

from ace import ROOT

import ast
import copy
import re
import json
import os
import time
from pathlib import Path

BUDGET_NAME = re.compile(
    "^(?:(?:max|min|num|n|total|final|refit|train|training|holdout|warmup|planned|best)_)*(?:epochs?|steps?|iterations?|patience|time_limit|time_budget|deadline|timeout|seconds|duration)(?:_(?:train|training|holdout|refit|seconds|sec|s))?$",
    re.I,
)
BUDGET_KEYS = {
    "epochs",
    "max_epochs",
    "num_epochs",
    "max_steps",
    "total_steps",
    "patience",
    "overfit_patience",
    "timeout",
    "time_limit",
    "time_budget",
    "deadline",
    "max_seconds",
    "validation_interval",
    "val_interval",
    "validate_every",
    "eval_every",
}


def is_budget(name):
    return name in BUDGET_KEYS or bool(BUDGET_NAME.fullmatch(name)) or name.startswith("deadline_")


class BudgetShape(ast.NodeTransformer):

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and (node.value.func.id == "print")
        ):
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if all((isinstance(t, ast.Name) and is_budget(t.id) for t in node.targets)):
            node.value = ast.Constant(value="BUDGET")
        return node

    def visit_keyword(self, node):
        node = self.generic_visit(node)
        if node.arg and is_budget(node.arg):
            node.value = ast.Constant(value="BUDGET")
        return node

    def visit_arg(self, node):
        return node

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        args = node.args.args[-len(node.args.defaults) :] if node.args.defaults else []
        node.args.defaults = [
            ast.Constant(value="BUDGET") if is_budget(a.arg) else v for a, v in zip(args, node.args.defaults)
        ]
        return node

    def visit_For(self, node):
        node = self.generic_visit(node)
        if (
            isinstance(node.target, ast.Name)
            and is_budget(node.target.id)
            and isinstance(node.iter, ast.Call)
            and isinstance(node.iter.func, ast.Name)
            and (node.iter.func.id == "range")
        ):
            node.iter.args = [ast.Constant(value="BUDGET")]
        return node


def budget_equivalent(parent, child):
    try:
        return ast.dump(BudgetShape().visit(ast.parse(parent)), include_attributes=False) == ast.dump(
            BudgetShape().visit(ast.parse(child)), include_attributes=False
        )
    except SyntaxError:
        return False


def initial_edit(action, parent_code="", child_code="", inherited=None):
    if action in ("DRAFT", "PROMOTE"):
        return dict(
            kind=action + "_EXEMPT",
            budget_only=False,
            source="host",
            reason="Root design or required fidelity promotion; no edit discount.",
        )
    if action == "DEBUG" and inherited:
        return dict(
            inherited,
            source="inherited_debug",
            reason="Preserve the originating proposal label through bug fixes.",
        )
    if budget_equivalent(parent_code, child_code):
        return dict(
            kind="BUDGET_ONLY",
            budget_only=True,
            source="ast",
            reason="ASTs match after masking only budget controls, documentation and prints.",
        )
    return dict(
        kind="UNKNOWN",
        budget_only=True,
        source="pending_feedback",
        reason="Semantic code comparison required; unknown gets conservative discount.",
    )


def finish_feedback(response, edit):
    final = dict(edit)
    if final["kind"] == "UNKNOWN":
        kind = response.get("change_kind", "UNKNOWN")
        if kind not in ("BUDGET_ONLY", "METHOD", "UNKNOWN"):
            kind = "UNKNOWN"
        final.update(
            kind=kind,
            budget_only=kind != "METHOD",
            source="execution_feedback",
            reason=str(response.get("change_evidence", "No classification evidence.")),
        )
    raw = response.get("lesson")
    keys = ("change", "observation", "explanation", "evidence_level", "applicability", "avoid_repeating")
    lesson = {k: str(raw.get(k, ""))[:1600] for k in keys} if isinstance(raw, dict) else None
    if lesson and lesson["evidence_level"] not in ("observed", "hypothesis", "unknown"):
        lesson["evidence_level"] = "unknown"
    return (final, lesson)


class EpochShape(ast.NodeTransformer):

    @staticmethod
    def epoch(name):
        return bool(re.search("(^|_)(epochs?)(_|$)", name or "", re.I))

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            return None
        return self.generic_visit(node)

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if all((self.epoch(getattr(t, "id", getattr(t, "attr", ""))) for t in node.targets)):
            node.value = ast.Constant(value="EPOCH_COUNT")
        return node

    def visit_AnnAssign(self, node):
        node = self.generic_visit(node)
        if self.epoch(getattr(node.target, "id", getattr(node.target, "attr", ""))):
            node.value = ast.Constant(value="EPOCH_COUNT")
        return node

    def visit_keyword(self, node):
        node = self.generic_visit(node)
        if self.epoch(node.arg):
            node.value = ast.Constant(value="EPOCH_COUNT")
        return node

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        node.values = [
            (
                ast.Constant(value="EPOCH_COUNT")
                if isinstance(k, ast.Constant) and isinstance(k.value, str) and self.epoch(k.value)
                else v
            )
            for k, v in zip(node.keys, node.values)
        ]
        return node

    def visit_FunctionDef(self, node):
        node = self.generic_visit(node)
        args = node.args.posonlyargs + node.args.args
        args = args[-len(node.args.defaults) :] if node.args.defaults else []
        node.args.defaults = [
            ast.Constant(value="EPOCH_COUNT") if self.epoch(a.arg) else v
            for a, v in zip(args, node.args.defaults)
        ]
        node.args.kw_defaults = [
            ast.Constant(value="EPOCH_COUNT") if v is not None and self.epoch(a.arg) else v
            for a, v in zip(node.args.kwonlyargs, node.args.kw_defaults)
        ]
        return node


def binary_edit(parent_files, child_files):
    try:
        equivalent = parent_files.keys() == child_files.keys() and all(
            (
                ast.dump(EpochShape().visit(ast.parse(parent_files[k])), include_attributes=False)
                == ast.dump(EpochShape().visit(ast.parse(child_files[k])), include_attributes=False)
                for k in parent_files
            )
        )
    except SyntaxError:
        equivalent = parent_files == child_files
    return dict(
        kind="BUDGET_ONLY" if equivalent else "METHOD",
        budget_only=equivalent,
        source="host_binary_diff",
        change_bit=0 if equivalent else 1,
        reason=(
            "Only epoch-count controls or non-executable text changed."
            if equivalent
            else "Source differs beyond epoch-count controls; binary METHOD rule."
        ),
    )


SUMMARY_FIELDS = (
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
    "peak_gpu_bytes",
)


def summarize(observation):
    result = {k: copy.deepcopy(v) for k, v in observation.items() if k != "profile"}
    profile = observation.get("profile", {})
    result["profile"] = {k: copy.deepcopy(profile[k]) for k in SUMMARY_FIELDS if k in profile}
    result["profile"]["epochs_completed"] = len(profile.get("epochs", []))
    return result


def training_details(observation):
    profile = observation.get("profile", {})
    epochs = profile.get("epochs", [])
    selected = {0, len(epochs) - 1} if epochs else set()
    validations = [i for i, row in enumerate(epochs) if row.get("validation_score") is not None]
    if validations:
        selected.update((validations[0], validations[-1]))
    for i, row in enumerate(epochs):
        if row.get("epoch") in (profile.get("best_epoch"), profile.get("selected_epoch")):
            selected.add(i)
        if any((row.get(k) for k in ("error", "failure", "warning", "nonfinite", "skipped_updates"))):
            selected.add(i)
    return dict(
        fidelity=observation.get("fidelity"),
        training_plan=copy.deepcopy(profile.get("training_plan")),
        resolved_schedule=copy.deepcopy(profile.get("resolved_schedule")),
        key_epochs=[copy.deepcopy(epochs[i]) for i in sorted(selected)],
    )


def compact_context(tree, parent):
    history = []
    for node in tree:
        row = copy.deepcopy(node)
        row["observations"] = [summarize(o) for o in node.get("observations", [])]
        history.append(row)
    detail = (
        dict(
            candidate_id=parent.get("candidate_id"),
            comparison_fidelity=parent.get("comparison_fidelity"),
            training_details=[training_details(o) for o in parent.get("observations", [])],
        )
        if parent
        else {}
    )
    return (history, detail)


def repair_feedback(failure):
    if isinstance(failure, dict):
        return {k: repair_feedback(v) for k, v in failure.items() if k != "observation"}
    if isinstance(failure, list):
        return [repair_feedback(v) for v in failure]
    return failure


PROMPT = (ROOT / "prompts/execution_review.txt").read_text().rstrip()


def review(request, folder, query=None):
    import ace.generation.llm as llm_api

    prompt = (
        PROMPT
        + r"""

EVIDENCE
"""
        + json.dumps(request["evidence"], ensure_ascii=False)
    )
    (folder / "prompt.txt").write_text(prompt)
    os.environ["ACE_API_USAGE_PATH"] = str(folder / "api_usage.jsonl")
    from ace.generation.llm import APIOutputLimitError

    result = None
    for cap in (8192, 16384):
        remaining = request["absolute_monotonic_deadline"] - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Distillation deadline; evidence retained for retry")
        settings = dict(
            model=request["model"],
            temperature=0.0,
            max_tokens=cap,
            request_attempts=1,
            timeout=remaining,
            response_format={"type": "json_object"},
        )
        try:
            text, *_ = (query or llm_api.query)(prompt, None, **settings)
            (folder / "raw_completion.txt").write_text(text)
            result = json.loads(text)
            if not isinstance(result, dict):
                raise ValueError("Review must return an object")
            lesson = result.get("lesson")
            required = (
                "change",
                "observation",
                "explanation",
                "evidence_level",
                "applicability",
                "avoid_repeating",
            )
            if not isinstance(lesson, dict) or any(
                (not isinstance(lesson.get(k), str) or not lesson[k].strip() for k in required)
            ):
                raise ValueError("Distillation must contain a complete nonempty lesson")
            return result
        except (APIOutputLimitError, ValueError) as error:
            with (folder / "retry_log.jsonl").open("a") as log:
                log.write(json.dumps(dict(cap=cap, error=type(error).__name__, detail=str(error))) + "\n")
            if cap == 16384:
                raise
