"""Memory support for ACE."""

import hashlib
import json
from pathlib import Path


def append(path, record):
    with Path(path).open("a") as h:
        h.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_modification(root, node_id, action, plan, code, parent_id, phase):
    row = dict(
        node_id=node_id,
        parent_id=parent_id,
        action=action,
        phase=phase,
        modification=plan,
        code_sha256=hashlib.sha256(code.encode()).hexdigest(),
        event="MODIFICATION_BEFORE_EXECUTION",
    )
    append(Path(root) / "modifications.jsonl", row)
    return row


def admit(root, proposal, edit, valid, score, parent_record, comparison, lesson, repair=None):
    memory_type = "DEBUG" if proposal["action"] == "DEBUG" else "IMPROVE"
    delta = None
    if not valid:
        status, reason = ("REJECTED", "Invalid execution or submission.")
    elif memory_type == "DEBUG":
        if not repair or not repair.get("failures"):
            status, reason = ("UNCONFIRMED", "No failed same-phase parent execution to verify the repair.")
        elif comparison.get("repair_protocol_compatible") is not True:
            status, reason = (
                "UNCONFIRMED",
                "Repair evaluation protocol is not compatible with the failed parent.",
            )
        else:
            status, reason = (
                "ADMITTED",
                "Failed same-phase execution repaired and completed a valid evaluation; no score gain required.",
            )
    elif edit.get("kind") != "METHOD" or edit.get("budget_only") is not False:
        status, reason = (
            "REJECTED",
            "Not a confirmed method change (budget-only, unknown, Draft or promotion).",
        )
    elif not parent_record or not parent_record["valid"] or parent_record["phase"] != proposal["phase"]:
        status, reason = ("UNCONFIRMED", "No valid same-phase parent to compare.")
    elif comparison.get("comparable") is not True:
        status, reason = ("UNCONFIRMED", "Unchanged validation protocol not confirmed.")
    else:
        baseline = parent_record["metric"] * (1 if parent_record["maximize"] else -1)
        delta = score - baseline
        status = "ADMITTED" if delta > 0 else "REJECTED"
        reason = (
            "Method change improved measured same-phase parent score."
            if status == "ADMITTED"
            else "No measured improvement over the parent."
        )
    if status == "ADMITTED" and (not lesson):
        status, reason = ("UNCONFIRMED", "No distilled evidence available.")
    row = dict(
        proposal,
        event="MEMORY_ADMISSION",
        type=memory_type,
        status=status,
        reason=reason,
        score=score,
        delta=delta,
        edit=edit,
        comparison=comparison,
        lesson=lesson,
        repair=repair if memory_type == "DEBUG" else None,
        scope=(
            "Observed execution recovery only; not evidence of performance improvement or a proven root cause."
            if memory_type == "DEBUG"
            else "Observed improvement in this execution; no causal attribution or significance claim."
        ),
    )
    append(Path(root) / "memory_admissions.jsonl", row)
    if status == "ADMITTED":
        append(Path(root) / "successful_changes.jsonl", row)
    return row


def select_memories(rows, phase, action, text="", limit=6):
    import re

    preferred = "DEBUG" if action == "DEBUG" else "IMPROVE"
    tokens = set(re.findall("[a-z_][a-z_0-9]{3,}", text.lower()))

    def rank(row):
        content = json.dumps(
            [row.get("lesson"), row.get("repair"), row.get("candidate")], ensure_ascii=False
        ).lower()
        overlap = len(tokens & set(re.findall("[a-z_][a-z_0-9]{3,}", content)))
        return (row.get("type", "IMPROVE") == preferred, row["phase"] == phase, overlap, row["sequence"])

    return sorted(rows, key=rank, reverse=True)[:limit]
