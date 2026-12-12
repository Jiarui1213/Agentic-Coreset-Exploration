"""Discover cases and freeze independent training and validation splits."""

from ace import ROOT

import math
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import time
import json, os, shutil
import copy
import csv
from ace.execution.interface import (
    SETUP_ABI,
    validate_setup,
    stage_validation_tool,
    split_audit,
    validate_split_policy,
)
from ace.protocol import file_ref
from ace.execution.interface import stage_training
from ace.protocol import verify_ref

RASTER = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def collect(rows, public, deadline, *, threshold=0.999):
    import numpy as np
    from ace.data.profile import raster_array
    from scipy.ndimage import gaussian_filter
    from ace.data.profile import image_header

    public = Path(public).resolve()
    features = defaultdict(list)
    exact = defaultdict(list)
    headers = []
    errors = []
    for row in sorted(rows, key=lambda r: r["image_id"]):
        if time.monotonic() >= deadline:
            raise TimeoutError("Pre-split input audit incomplete; do not freeze an unchecked split")
        path = (public / row["feature_image"]).resolve()
        if not path.is_relative_to(public) or Path(row["feature_image"]).parts[0] == "test":
            raise ValueError("Validation profile accepts development inputs only")
        try:
            header = image_header(path)
            headers.append(dict(image_id=row["image_id"], path=row["feature_image"], header=header))
            if path.suffix.lower() in RASTER:
                original = raster_array(path)
                exact[
                    str(original.dtype), original.shape, hashlib.sha256(original.tobytes()).hexdigest()
                ].append(row["image_id"])
                a = original.astype(np.float32)
                if a.ndim == 3:
                    a = a[..., :3].mean(axis=-1)
                if a.ndim != 2 or not np.isfinite(a).all():
                    raise ValueError("Raster must be a finite 2D image")
                stride = max(1, min(a.shape) // 64)
                v = gaussian_filter(a, stride / 2)[::stride, ::stride].reshape(-1).astype(np.float64)
                v -= v.mean()
                norm = np.linalg.norm(v)
                if norm > 1e-10:
                    features[a.shape].append((row["image_id"], (v / norm).astype(np.float32)))
            else:
                h = hashlib.sha256()
                with path.open("rb") as stream:
                    for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
                        if time.monotonic() >= deadline:
                            raise TimeoutError("Development input hashing deadline")
                        h.update(chunk)
                exact["file", h.hexdigest()].append(row["image_id"])
        except TimeoutError:
            raise
        except Exception as exc:
            errors.append(dict(image_id=row["image_id"], error=str(exc)))
    edges = []
    for entries in features.values():
        ids, vectors = zip(*entries)
        matrix = np.stack(vectors)
        for start in range(0, len(ids), 128):
            if time.monotonic() >= deadline:
                raise TimeoutError("Development similarity audit deadline")
            sims = matrix[start : start + 128] @ matrix.T
            for i, j in zip(*np.where(sims >= threshold)):
                if start + i < j:
                    edges.append([ids[start + i], ids[j], float(min(1.0, sims[i, j]))])
    return dict(
        version="development-validation-profile-v1",
        scope="development_inputs_only",
        cases=len(rows),
        headers=headers,
        exact_duplicate_groups=[v for v in exact.values() if len(v) > 1],
        similar_pairs=edges,
        similarity_threshold=threshold,
        similarity_method="Same-shape raster: Gaussian sigma=stride/2, stride=max(1,min(shape)//64), centered normalized low-pass pixels; cosine/NCC.",
        similarity_cases=sum(map(len, features.values())),
        errors=errors,
        limitations=[
            "Near-identical raster structure is a source-identity proxy, not verified patient identity.",
            "No geometric registration; cross-shape, shifted, cropped or 3D near-duplicates are not ruled out.",
            "Non-raster exact checks hash file bytes; different compression can conceal equal decoded volumes.",
            "Metadata grouping and clinical strata require agent inspection of source fields.",
        ],
    )


def summary(profile):
    return dict(
        cases=profile["cases"],
        similarity_cases=profile["similarity_cases"],
        exact_duplicate_groups=profile["exact_duplicate_groups"],
        similar_pair_count=len(profile["similar_pairs"]),
        similar_pair_examples=profile["similar_pairs"][:12],
        similarity_method=profile["similarity_method"],
        similarity_threshold=profile["similarity_threshold"],
        headers=profile["headers"][:8],
        headers_note="Prompt preview only; context.profile.headers contains every audited development header at execution.",
        shapes=dict(Counter((str(h["header"].get("shape")) for h in profile["headers"] if h["header"]))),
        errors=profile["errors"],
        limitations=profile["limitations"],
        target_table_warning=profile.get("target_table_warning"),
    )


def target_tables(rows, public):
    import csv
    import math

    def canonical(value):
        value = str(value).strip()
        return str(int(value)) if value.isdigit() else value

    ids = {canonical(r["image_id"]) for r in rows}
    result = []
    for name in sorted({p for r in rows for p in r["target_files"] if p.endswith(".csv")}):
        path = Path(public) / name
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            key = next(
                (k for k in ("image_id", "case_id", "sample_id") if k in (reader.fieldnames or [])), None
            )
            if key is None:
                continue
            values = list(reader)
        matched = [r for r in values if canonical(r[key]) in ids]
        columns = {}
        for column in reader.fieldnames:
            if column == key:
                continue
            cells = [r[column] for r in matched]
            item = dict(distinct=len(set(cells)), examples=cells[:4])
            try:
                numbers = [float(x) for x in cells]
                if numbers and all((math.isfinite(x) for x in numbers)):
                    item.update(min=min(numbers), max=max(numbers))
            except ValueError:
                pass
            columns[column] = item
        result.append(
            dict(
                path=name,
                id_column=key,
                matched_cases=len({canonical(r[key]) for r in matched}),
                duplicate_canonical_ids=len(matched) - len({canonical(r[key]) for r in matched}),
                id_examples=[r[key] for r in matched[:4]],
                record_id_examples=[r["image_id"] for r in rows[:4]],
                columns=columns,
                normalization="Digit-only IDs canonicalized with str(int(id)); preserve original record spelling in output.",
            )
        )
    return result


SETUP_CHECK_CODE = r"""import runpy, json, numpy as np, shutil
from pathlib import Path
root = Path.cwd()
runpy.run_path('setup.py', run_name='__main__')
import os
os.chdir(root)
locations = [p for p in (Path('setup.json'), Path('output/setup.json')) if p.is_file()]
if not locations:
    raise ValueError('setup.py must write ./setup.json; no setup document was found')
if len(locations) > 1 and locations[0].read_bytes() != locations[1].read_bytes():
    raise ValueError('Ambiguous setup output: setup.json and output/setup.json disagree; write only ./setup.json')
source = locations[0]
if source != Path('setup.json'):
    shutil.copy2(source, 'setup.json')
Path('setup_location.json').write_text(json.dumps({'generated_path': str(source), 'canonical_path': 'setup.json'}))
from ace.execution.interface import validate_setup
document = validate_setup(json.loads(Path('setup.json').read_text()), Path('input'), require_split_policy=True)
from ace.data.setup import split_audit
Path('split_audit.json').write_text(json.dumps(split_audit(document), indent=2))
import validation
Path('fixture').mkdir(exist_ok=True)
f = validation.fixture('fixture')
assert np.isfinite(f['actual']) and np.isfinite(f['expected']) and np.isclose(f['actual'], f['expected'], atol=1e-06), f
Path('fixture_result.json').write_text(json.dumps(f))
from ace.execution.interface import check_real_validation_probe, check_metric_reference
probe = check_real_validation_probe(validation, document['validation'][:4], 'input', 'real_probe')
Path('probe_result.json').write_text(json.dumps(probe, allow_nan=False))
reference = check_metric_reference(validation, document['train'] + document['validation'], 'input', 'metric_reference')
Path('metric_reference.json').write_text(json.dumps(reference, allow_nan=False))"""


def setup_prompt(instructions, overview, remaining, previous=None, error=None):
    listing = []
    for directory, info in overview.items():
        listing.append(f"- {directory}/: {info['count']} files; examples: " + ", ".join(info["examples"]))
    parts = [
        SETUP_ABI.rstrip(),
        "# Official task and grading reference\n" + instructions,
        "# Available files\n" + ("\n".join(listing) or "(empty directory)"),
        f"# Time\n{max(0, int(remaining))} seconds remain for setup and L search.",
    ]
    if error:
        parts.append(
            r"""# Repair
Fix the reported error. Keep the chosen split and metric when fixing paths or output format.
```text
"""
            + str(error)
            + "\n```"
        )
    if isinstance(previous, dict) and isinstance(previous.get("files"), dict):
        for name in ("setup.py", "validation.py"):
            source = previous["files"].get(name)
            if isinstance(source, str):
                parts.append(f"# Previous {name}\n```python\n{source}\n```")
    return (
        r"""

""".join(
            parts
        )
        + "\n"
    )


def setup_agent(public, instructions, output, model, deadline):
    import ace.generation.llm as llm_api
    from ace.execution.interpreter import Interpreter
    from ace.generation.llm import load_credentials

    load_credentials()
    output.mkdir(parents=True, exist_ok=False)
    listing = {}
    for p in sorted(public.rglob("*")):
        if p.is_file():
            listing.setdefault(str(p.parent.relative_to(public)), []).append(p.name)
    overview = {k: {"count": len(v), "examples": v[:12]} for k, v in listing.items()}
    error = None
    previous = None
    output_cap = 16384
    for attempt in range(11):
        if time.monotonic() >= deadline:
            raise TimeoutError("Setup exhausted L phase")
        folder = output / f"attempt_{attempt:02d}"
        folder.mkdir()
        request = setup_prompt(instructions, overview, deadline - time.monotonic(), previous, error)
        (folder / "prompt.txt").write_text(request)
        settings = dict(
            model=model,
            temperature=0.5,
            max_tokens=output_cap,
            output_token_ceiling=output_cap,
            request_attempts=1,
            transport_attempts=3,
            request_deadline=deadline,
            timeout=min(600, deadline - time.monotonic()),
            usage_context={"stage": "official_setup", "attempt": attempt},
        )
        settings["response_format"] = {"type": "json_object"}
        if model == "deepseek/deepseek-v4.1-flash":
            settings.update(reasoning={"effort": "none"})
        (folder / "request_settings.json").write_text(json.dumps(settings, indent=2))
        os.environ["ACE_API_USAGE_PATH"] = str(output / "api_usage.jsonl")
        try:
            text, *_ = llm_api.query(request, None, **settings)
            (folder / "response.txt").write_text(text)
            previous = json.loads(text)
            files = previous["files"]
            if set(files) != {"setup.py", "validation.py"}:
                raise ValueError("Exactly setup.py and validation.py required")
            work = folder / "work"
            work.mkdir()
            shutil.copytree(public, work / "input")
            for name, source in files.items():
                compile(source, name, "exec")
                (work / name).write_text(source)
            before = {
                str(p.relative_to(work / "input")): file_ref(p)
                for p in (work / "input").rglob("*")
                if p.is_file()
            }
            os.environ.pop("ACE_CORESET_POLICY", None)
            stage_validation_tool(work)
            interpreter = Interpreter(work, timeout=min(180, deadline - time.monotonic()))
            program = SETUP_CHECK_CODE
            try:
                result = interpreter.run(program)
            finally:
                interpreter.cleanup_session()
            (folder / "console.log").write_text("".join(result.term_out))
            if result.exc_type:
                raise ValueError("".join(result.term_out)[-12000:])
            from ace.protocol import verify_ref

            for ref in before.values():
                verify_ref(ref)
            document = validate_setup(
                json.loads((work / "setup.json").read_text()), public, require_split_policy=True
            )
            for name in (
                "setup.py",
                "validation.py",
                "setup.json",
                "split_audit.json",
                "fixture_result.json",
                "probe_result.json",
                "setup_location.json",
                "metric_reference.json",
            ):
                shutil.copy2(work / name, output / name)
            (output / "decision.json").write_text(
                json.dumps(
                    dict(
                        rationale=previous["rationale"],
                        attempt=attempt,
                        input_contract="official public files unchanged",
                        decisions="agent-owned split and validation metric",
                        fixture=json.loads((work / "fixture_result.json").read_text()),
                        real_probe=json.loads((work / "probe_result.json").read_text()),
                    ),
                    indent=2,
                )
            )
            return document
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            (folder / "error.txt").write_text(error)
            if isinstance(exc, llm_api.APICreditError):
                raise
            if isinstance(exc, llm_api.APIOutputLimitError):
                if output_cap >= 32768:
                    raise RuntimeError(
                        "Setup output still truncated at 32768 tokens; no identical-cap retry"
                    ) from exc
                output_cap = 32768
    raise RuntimeError("Setup failed after 10 repairs: " + error)


VALIDATION_PROMPT = ROOT / "prompts/validation_selection.txt"
VALIDATION_PROGRAM = r"""import copy, json, random
from pathlib import Path
import numpy as np
import validation_split
ctx = json.loads(Path('context.json').read_text())
results = []
for i in range(2):
    random.seed(ctx['seed'])
    np.random.seed(ctx['seed'])
    request = copy.deepcopy(ctx)
    request['work_dir'] = 'working/replay_' + str(i)
    Path(request['work_dir']).mkdir(parents=True)
    results.append(validation_split.build_split(request))
if json.dumps(results[0], sort_keys=True, allow_nan=False) != json.dumps(results[1], sort_keys=True, allow_nan=False):
    raise ValueError('Validation selection must reproduce with the same seed and fresh scratch directory')
Path('plan.json').write_text(json.dumps(results[0], allow_nan=False))"""


def apply_plan(document, plan, profile):
    rows = sorted(document["train"] + document["validation"], key=lambda r: r["image_id"])
    ids = {r["image_id"] for r in rows}
    groups, strata, val = (plan.get("groups"), plan.get("strata"), plan.get("validation_ids"))
    for field, mapping in [("groups", groups), ("strata", strata)]:
        if (
            not isinstance(mapping, dict)
            or set(mapping) != ids
            or any((not isinstance(v, str) or not v.strip() for v in mapping.values()))
        ):
            raise ValueError(field + " must cover each development ID with a nonempty string")
    if (
        not isinstance(val, list)
        or any((not isinstance(i, str) for i in val))
        or len(set(val)) != len(val)
        or (not set(val) <= ids)
        or (not val)
        or (len(ids) - len(val) < 4)
    ):
        raise ValueError("Invalid validation IDs, test ID contamination or insufficient training cases")
    selected = set(val)
    memberships = {}
    for i, g in groups.items():
        if g in memberships and memberships[g] != (i in selected):
            raise ValueError("Independent group crosses train/validation: " + g)
        memberships[g] = i in selected
    existing = {}
    for row in rows:
        existing.setdefault(row["unit_id"], []).append(row["image_id"])
    linked = (
        list(existing.values())
        + profile["exact_duplicate_groups"]
        + [p[:2] for p in profile["similar_pairs"]]
    )
    for linked_ids in linked:
        if len({groups[i] for i in linked_ids}) > 1:
            raise ValueError("Declared/duplicate/similar source group was split: " + str(linked_ids[:6]))
    for key in ("independent_unit", "grouping_evidence", "stratification_basis", "stratification_reason"):
        if not isinstance(plan.get(key), str) or not plan[key].strip():
            raise ValueError("Missing " + key)
    if not isinstance(plan.get("exception_reason"), str):
        raise ValueError("exception_reason must be a string")
    if not isinstance(plan.get("limitations"), list) or not isinstance(plan.get("diagnostics"), dict):
        raise ValueError("Return limitations and diagnostics")
    if set(strata.values()) == {"all"}:
        if plan["stratification_basis"].strip().lower() != "none":
            raise ValueError(
                "Stratification claim contradicts output: all cases use all; report basis=none or implement the declared strata"
            )
    result = copy.deepcopy(document)
    result["train"] = []
    result["validation"] = []
    counts = {"train": {}, "validation": {}}
    for row in rows:
        row = copy.deepcopy(row)
        i = row["image_id"]
        row["unit_id"] = groups[i]
        split = "validation" if i in selected else "train"
        result[split].append(row)
        s = strata[i]
        counts[split][s] = counts[split].get(s, 0) + 1
    result["independent_unit"] = plan["independent_unit"]
    result["rationale"] = (
        "Validation selection before training: "
        + plan["grouping_evidence"]
        + " "
        + plan["stratification_reason"]
    )
    result["split_policy"] = dict(
        seed=42,
        grouping_evidence=plan["grouping_evidence"],
        stratification=dict(
            basis=plan["stratification_basis"], reason=plan["stratification_reason"], counts=counts
        ),
        exception_reason=plan["exception_reason"],
    )
    validate_split_policy(result, required=True)
    return result


def execute(source, rows, public, profile, evidence, folder, deadline):
    from ace.execution.interpreter import Interpreter

    work = folder / "work"
    work.mkdir()
    stage_training(public, work, rows, deadline)
    compile(source, "validation_split.py", "exec")
    (work / "validation_split.py").write_text(source)
    context = dict(
        records=rows,
        input_dir="input",
        seed=42,
        profile=profile,
        prior_grouping_evidence=evidence,
        available_target_files=sorted({p for r in rows for p in r["target_files"]}),
    )
    (work / "context.json").write_text(json.dumps(context))
    refs = [file_ref(p) for p in (work / "input").rglob("*") if p.is_file()]
    refs.extend([file_ref(work / "validation_split.py"), file_ref(work / "context.json")])
    os.environ.pop("ACE_CORESET_POLICY", None)
    interpreter = Interpreter(work, timeout=min(240, max(1, deadline - time.monotonic())))
    try:
        result = interpreter.run(VALIDATION_PROGRAM)
    finally:
        interpreter.cleanup_session()
    (folder / "console.log").write_text("".join(result.term_out))
    if result.exc_type:
        raise ValueError("".join(result.term_out)[-12000:])
    for ref in refs:
        verify_ref(ref)
    return json.loads((work / "plan.json").read_text())


def prepare_validation(
    public, instructions, document, discovery, output, model, deadline, *, query=None, profile=None
):
    from ace.generation.generator import decode
    import ace.generation.llm as llm_api

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = sorted(document["train"] + document["validation"], key=lambda r: r["image_id"])
    if profile is None:
        profile = collect(rows, public, min(deadline, time.monotonic() + 300))
    profile = dict(profile)
    profile.pop("target_table_warning", None)
    try:
        profile["target_tables"] = target_tables(rows, public)
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        profile["target_tables"] = []
        profile["target_table_warning"] = type(exc).__name__ + ": " + str(exc)
        profile["limitations"] = list(profile["limitations"]) + [
            "Optional scalar-table inspection unavailable: " + profile["target_table_warning"]
        ]
    (output / "input_profile.json").write_text(json.dumps(profile, indent=2))
    if profile["errors"]:
        raise ValueError("Development audit has unreadable inputs: " + str(profile["errors"][:5]))
    if query is None:
        from ace.generation.llm import load_credentials

        load_credentials()

        def query(prompt, payload):
            settings = dict(
                model=model,
                temperature=0.3,
                max_tokens=16384,
                output_token_ceiling=16384,
                request_deadline=deadline,
                timeout=min(600, deadline - time.monotonic()),
                request_attempts=1,
                transport_attempts=3,
                usage_context={"stage": "validation_selection"},
            )
            settings["response_format"] = {"type": "json_object"}
            if model == "deepseek/deepseek-v4.1-flash":
                settings.update(reasoning={"effort": "none"})
            return llm_api.query(prompt, json.dumps(payload), **settings)[0]

    evidence = document.get("split_policy", {}).get("grouping_evidence", "Unknown")
    base = dict(
        task=instructions,
        development_cases=len(rows),
        input_audit=summary(profile),
        example_records=rows[:6],
        prior_grouping_evidence=evidence,
        target_tables=profile["target_tables"],
        available_target_files=sorted({p for r in rows for p in r["target_files"]})[:12],
    )
    previous = None
    error = None
    for attempt in range(4):
        if time.monotonic() >= deadline:
            raise TimeoutError("Validation selection preparation deadline")
        trial = output / f"attempt_{attempt:02d}"
        trial.mkdir()
        payload = dict(base, previous=previous, error=error, remaining_seconds=deadline - time.monotonic())
        (trial / "prompt.txt").write_text(VALIDATION_PROMPT.read_text())
        (trial / "context.json").write_text(json.dumps(payload, indent=2))
        os.environ["ACE_API_USAGE_PATH"] = str(output / "api_usage.jsonl")
        try:
            response = query(VALIDATION_PROMPT.read_text(), payload)
            (trial / "response.txt").write_text(response)
            previous = decode(response)
            if set(previous.get("files", {})) != {"validation_split.py"}:
                raise ValueError("Return exactly validation_split.py")
            source = previous["files"]["validation_split.py"]
            plan = execute(source, rows, public, profile, evidence, trial, deadline)
            final = apply_plan(document, plan, profile)
            validate_setup(final, public, require_split_policy=True)
            (output / "validation_split.py").write_text(source)
            (output / "validation_plan.json").write_text(json.dumps(plan, indent=2))
            (output / "setup.json").write_text(json.dumps(final, indent=2))
            (output / "setup.py").write_text(
                r"""# Frozen accepted manifest replay; see validation_split.py and validation_plan.json.
from pathlib import Path
Path('setup.json').write_text("""
                + repr(json.dumps(final, indent=2))
                + ")\n"
            )
            for name in (
                "validation.py",
                "fixture_result.json",
                "probe_result.json",
                "metric_reference.json",
            ):
                src = Path(discovery) / name
                if src.is_file():
                    shutil.copy2(src, output / name)
            audit = split_audit(final)
            audit.update(
                validation_agent=True,
                reproducible=True,
                exact_duplicate_crossings=0,
                audited_similarity_crossings=0,
                similarity_threshold=profile["similarity_threshold"],
                similarity_cases=profile["similarity_cases"],
                limitations=profile["limitations"] + plan["limitations"],
                diagnostics=plan["diagnostics"],
            )
            (output / "split_audit.json").write_text(json.dumps(audit, indent=2))
            (output / "decision.json").write_text(
                json.dumps(
                    dict(
                        rationale=previous.get("rationale"),
                        attempt=attempt,
                        frozen_before_training=True,
                        scope="development_only",
                        test_records_unchanged=True,
                    ),
                    indent=2,
                )
            )
            return final
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            (trial / "error.txt").write_text(error)
            if isinstance(exc, (llm_api.APICreditError, llm_api.APIOutputLimitError)):
                raise
    raise RuntimeError("Validation selection failed after bounded repair: " + str(error))
