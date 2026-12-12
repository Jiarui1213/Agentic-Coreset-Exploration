from ace import ROOT

import math
import csv
from pathlib import Path
import json, shutil, time
import hashlib


def validate_split_policy(document, *, required=False):
    policy = document.get("split_policy")
    if policy is None and (not required):
        return None
    if not isinstance(policy, dict):
        raise ValueError("New setups require split_policy with split and grouping evidence")
    if not isinstance(policy.get("grouping_evidence"), str) or not policy["grouping_evidence"].strip():
        raise ValueError("Missing split_policy.grouping_evidence")
    reason = policy.get("exception_reason")
    if not isinstance(reason, str):
        raise ValueError("split_policy.exception_reason must be a string")
    if "seed" not in policy:
        raise ValueError("split_policy.seed is required")
    seed = policy["seed"]
    if type(seed) is not int or seed != 42:
        raise ValueError("Generated splits require seed 42")
    strata = policy.get("stratification")
    if not isinstance(strata, dict):
        raise ValueError("split_policy.stratification is required")
    for key in ("basis", "reason"):
        if not isinstance(strata.get(key), str) or not strata[key].strip():
            raise ValueError("Stratification needs a basis and evidence/feasibility reason")
    if "counts" not in strata:
        raise ValueError("Stratification counts must be supplied, or explicitly null")
    counts = strata["counts"]
    if counts is not None:
        if not isinstance(counts, dict) or set(counts) != {"train", "validation"}:
            raise ValueError("Stratification counts must describe train and validation")
        for split, values in counts.items():
            if (
                not isinstance(values, dict)
                or not values
                or any(
                    (
                        not isinstance(k, str) or not k or type(v) is not int or (v < 0)
                        for k, v in values.items()
                    )
                )
                or (sum(values.values()) != len(document[split]))
            ):
                raise ValueError("Stratification case counts do not match " + split)
    units = {s: {r["unit_id"] for r in document[s]} for s in ("train", "validation")}
    if units["train"] & units["validation"]:
        raise ValueError("Train/validation unit overlap")
    n = len(units["train"]) + len(units["validation"])
    if len(units["validation"]) not in (math.floor(n / 5), math.ceil(n / 5)) and (not reason.strip()):
        raise ValueError(
            f"Generated split must target 80:20 by independent units; got {len(units['validation'])} validation groups out of {n}, expected floor(N/5)={math.floor(n / 5)} or ceil(N/5)={math.ceil(n / 5)}. Reconcile per-stratum rounding to the global quota, or explain the deviation in exception_reason (required even for a one-group difference)."
        )
    return policy


def split_audit(document):
    cases = {s: len(document[s]) for s in ("train", "validation", "test")}
    units = {s: len({r["unit_id"] for r in document[s]}) for s in cases}
    return dict(
        policy=document.get("split_policy"),
        case_counts=cases,
        unit_counts=units,
        validation_case_fraction=cases["validation"] / (cases["train"] + cases["validation"]),
        validation_unit_fraction=units["validation"] / (units["train"] + units["validation"]),
        target_validation_unit_fraction=0.2,
        evidence_scope="Counts and declared unit separation checked by host; grouping identity, randomization and stratum semantics are agent-reported, not independently certified.",
    )


def check_validation_result(result, records):
    if not isinstance(result, dict) or not isinstance(result.get("metrics"), dict):
        raise ValueError("Validation must return a score and metrics dictionary")
    if not math.isfinite(float(result["score"])):
        raise ValueError("Nonfinite validation score")
    expected = [row["image_id"] for row in records]
    actual = result.get("evaluated_ids")
    if (
        not expected
        or len(set(expected)) != len(expected)
        or (not isinstance(actual, list))
        or any((not isinstance(x, str) for x in actual))
        or (len(actual) != len(expected))
        or (len(set(actual)) != len(actual))
        or (set(actual) != set(expected))
    ):
        raise ValueError(
            "Validation case coverage mismatch: evaluated_ids must contain each requested case exactly once, after prediction/target matching; missing matches are errors, not zero scores"
        )
    return result


def check_real_validation_probe(validation, records, input_dir, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = Path(validation.probe(records, str(input_dir), str(output_dir)))
    if not path.is_file() or not path.resolve().is_relative_to(output_dir.resolve()):
        raise ValueError("Validation probe must return a CSV inside output_dir")
    check_prediction_csv(path, Path(input_dir) / "sample_submission.csv", [r["image_id"] for r in records])
    try:
        measured = validation.score(str(path), records, str(input_dir))
    except (ValueError, FileNotFoundError, KeyError) as error:
        raise ValueError(
            f"Real validation probe scorer failed: {type(error).__name__}: {error}. The prediction CSV {path} already passed the host schema/path checks. Resolve prediction-file entries relative to its parent {path.parent}, while record target_files are relative to input_dir={input_dir}. Correct validation.score/probe consistently; do not move predictions into public input. For ID mismatches, inspect CSV parsing: pandas default converts digit-only IDs such as 0003 to integer 3. Normalize requested IDs, target-table IDs and prediction IDs identically, while returning evaluated_ids in the original requested spelling."
        ) from error
    result = check_validation_result(measured, records)
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        rows = list(reader)
    missing = path.with_name("probe_missing_case.csv")
    with missing.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows[1:])
    try:
        validation.score(str(missing), records, str(input_dir))
    except (ValueError, KeyError, AssertionError):
        pass
    else:
        raise ValueError(
            "Validation accepted a prediction CSV with a missing case; score must raise on incomplete prediction/target coverage"
        )
    return result


def check_metric_reference(validation, records, input_dir, output_dir):
    import copy
    import json
    import numpy as np

    input_dir = Path(input_dir)
    reference = input_dir / "grade.py"
    if not reference.is_file():
        return {"status": "not_applicable", "reason": "No public correlation grader"}
    source = reference.read_text()
    if "kendalltau" not in source or "quality_score" not in source:
        return {"status": "not_applicable", "reason": "Not the LDCT correlation contract"}
    from scipy.stats import pearsonr, spearmanr, kendalltau

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(6):
        row = copy.deepcopy(records[i % len(records)])
        row.update(image_id=f"{i:04d}", target_files=["train_labels.csv"])
        rows.append(row)
    checks = []
    fixtures = [
        ([0, 0, 1, 2, 2, 3], [0, 1, 1, 2, 3, 2]),
        ([0, 1, 1, 2, 3, 4], [4, 3, 3, 1, 2, 0]),
        ([0, 1, 2, 3, 4, 5], [0, 2, 1, 5, 3, 4]),
    ]
    for index, (target, pred) in enumerate(fixtures):
        folder = root / str(index)
        folder.mkdir(exist_ok=True)
        for name, values in [("train_labels.csv", target), ("predictions.csv", pred)]:
            with (folder / name).open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["image_id", "quality_score"])
                writer.writerows(((r["image_id"], v) for r, v in zip(rows, values)))
        expected = sum((abs(float(fn(target, pred)[0])) for fn in (pearsonr, spearmanr, kendalltau)))
        result = check_validation_result(
            validation.score(str(folder / "predictions.csv"), rows, str(folder)), rows
        )
        if not np.isclose(result["score"], expected, atol=1e-08, rtol=1e-08):
            raise ValueError(
                f"Published LDCT metric mismatch on tied/non-perfect ranks: use abs scipy.stats.pearsonr + abs spearmanr + abs kendalltau (default tau-b), including tie correction. Fixture {index}: actual={result['score']}, expected={expected}"
            )
        checks.append({"fixture": index, "actual": result["score"], "expected": expected})
    return {
        "status": "passed",
        "reference": "Public LDCT grader: absolute Pearson + Spearman + Kendall tau-b",
        "checks": checks,
    }


INTERFACE_VERSION = "official-native-v1"
ABI = (ROOT / "prompts/agent_training_contract.txt").read_text()
SETUP_ABI = (ROOT / "prompts/setup.txt").read_text()


def official(spec):
    return spec.get("task", {}).get("interface") == INTERFACE_VERSION


def records(spec, key):
    from ace.protocol import verify_ref

    return json.loads(verify_ref(spec["task"]["setup_ref"]).read_text())[key]


def safe_relative(value):
    p = Path(value)
    if p.is_absolute() or ".." in p.parts or (not p.parts):
        raise ValueError("Unsafe public-relative path: " + str(value))
    return p


def validate_setup(document, public, *, require_split_policy=False):
    public = Path(public)
    ids = set()
    units = {}
    all_paths = set()
    coco_targets = {}
    path_roles = {}
    validate_split_policy(document, required=require_split_policy)
    for split in ("train", "validation", "test"):
        rows = document[split]
        if not rows:
            raise ValueError("Empty " + split)
        for row in rows:
            for key in ("image_id", "unit_id", "feature_image"):
                if not isinstance(row.get(key), str) or not row[key]:
                    raise ValueError("Invalid record " + key)
            if row["image_id"] in ids:
                raise ValueError("Duplicate case identifier")
            ids.add(row["image_id"])
            if split != "test" and row["unit_id"] in units and (units[row["unit_id"]] != split):
                raise ValueError(
                    "Train/validation unit overlap: unit_id "
                    + row["unit_id"]
                    + " is already in "
                    + units[row["unit_id"]]
                    + " but case "
                    + row["image_id"]
                    + " is in "
                    + split
                    + ". Assign every case of the same independent unit to one split."
                )
            units[row["unit_id"]] = split
            if not isinstance(row.get("metadata"), dict):
                raise ValueError("metadata must be dict")
            if not row["input_files"] or row["feature_image"] not in row["input_files"]:
                raise ValueError("Missing feature image")
            if split == "test" and row["target_files"]:
                raise ValueError("Test targets forbidden")
            if split != "test" and (not row["target_files"]):
                raise ValueError("Missing development targets")
            overlap = set(row["input_files"]) & set(row["target_files"])
            if overlap:
                raise ValueError(
                    "Target leakage in case "
                    + row["image_id"]
                    + ": target_files also appear in input_files: "
                    + str(sorted(overlap))
                    + ". Remove these masks/labels from input_files; keep them only in target_files. feature_image must be an inference-available image, never a target."
                )
            for field in ("input_files", "target_files"):
                for path in row[field]:
                    rel = safe_relative(path)
                    if not (public / rel).is_file() or not (public / rel).resolve().is_relative_to(
                        public.resolve()
                    ):
                        raise ValueError(
                            "File outside public input or missing: case "
                            + row["image_id"]
                            + ", "
                            + field
                            + "="
                            + str(path)
                            + ". Paths must exist relative to input/, without an extra input/ prefix."
                        )
                    shared_target = (
                        field == "target_files" and split != "test" and (str(rel) == "train_labels.csv")
                    )
                    if (
                        field == "target_files"
                        and split != "test"
                        and (rel.parts[0] == "train")
                        and (rel.suffix.lower() == ".json")
                    ):
                        if path not in coco_targets:
                            try:
                                payload = json.loads((public / rel).read_text())
                                coco_targets[path] = (
                                    isinstance(payload, dict)
                                    and isinstance(payload.get("images"), list)
                                    and isinstance(payload.get("annotations"), list)
                                    and all(
                                        (
                                            isinstance(image, dict)
                                            and "id" in image
                                            and ("file_name" in image)
                                            for image in payload["images"]
                                        )
                                    )
                                    and all(
                                        (
                                            isinstance(ann, dict) and "image_id" in ann
                                            for ann in payload["annotations"]
                                        )
                                    )
                                )
                            except (ValueError, UnicodeError):
                                coco_targets[path] = False
                        shared_target = shared_target or coco_targets[path]
                    if path in path_roles and path_roles[path] != field:
                        raise ValueError("Target leakage across cases: " + path)
                    path_roles[path] = field
                    if not shared_target and rel.parts[0] != ("test" if split == "test" else "train"):
                        raise ValueError("Wrong official split")
                    if path in all_paths and (not shared_target):
                        raise ValueError("Duplicate case file " + path)
                    all_paths.add(path)
    expected = {
        str(p.relative_to(public)) for s in ("train", "test") for p in (public / s).rglob("*") if p.is_file()
    }
    if "train_labels.csv" in all_paths:
        expected.add("train_labels.csv")
    if all_paths != expected:
        raise ValueError(
            "Case discovery must cover all official train/test files: missing "
            + str(sorted(expected - all_paths)[:10])
        )
    if (public / "sample_submission.csv").is_file():
        import pandas as pd

        sample = pd.read_csv(public / "sample_submission.csv")
        key = submission_id_column(sample)
        chosen = csv_id_values([r["image_id"] for r in document["test"]], key)
        if len(chosen) != len(sample) or not chosen.is_unique or set(chosen) != set(sample[key].astype(str)):
            raise ValueError("Setup test IDs do not match the official sample submission")
    if len(document["train"]) < 4:
        raise ValueError("The curriculum needs at least four training cases")
    for key in ("independent_unit", "rationale", "metric_name", "metric_rationale"):
        if not isinstance(document.get(key), str) or not document[key]:
            raise ValueError("Missing setup rationale " + key)
    return document


def stage_public(public, work, rows, include_targets=True, all_test=False):
    public = Path(public)
    work = Path(work)
    (work / "input").mkdir(parents=True, exist_ok=True)
    paths = set()
    for row in rows:
        paths.update(row["input_files"])
        if include_targets:
            paths.update(row["target_files"])
    paths.update((str(p.relative_to(public)) for p in public.iterdir() if p.is_file()))
    for name in sorted(paths):
        rel = safe_relative(name)
        dst = work / "input" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(public / rel, dst)


def stage_training(public, work, rows, deadline):
    import shutil

    public = Path(public).resolve()
    work = Path(work)
    for name in sorted({p for r in rows for k in ("input_files", "target_files") for p in r[k]}):
        if time.monotonic() >= deadline:
            raise TimeoutError("Training-data staging deadline")
        rel = safe_relative(name)
        src = (public / rel).resolve()
        if not src.is_relative_to(public):
            raise ValueError("Training input escapes public root")
        dst = work / "input" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if str(rel) == "train_labels.csv":
            import pandas as pd

            table = pd.read_csv(src)
            key = submission_id_column(table)
            ids = set(csv_id_values([r["image_id"] for r in rows], key))
            table[table[key].astype(str).isin(ids)].to_csv(dst, index=False)
        elif rel.suffix.lower() == ".json" and any((name in r["target_files"] for r in rows)):
            payload = json.loads(src.read_text())
            if (
                isinstance(payload, dict)
                and isinstance(payload.get("images"), list)
                and isinstance(payload.get("annotations"), list)
            ):
                linked = [r for r in rows if name in r["target_files"]]
                filenames = {Path(p).name for r in linked for p in r["input_files"]}
                images = [im for im in payload["images"] if Path(im["file_name"]).name in filenames]
                if len(images) != len(linked):
                    raise ValueError("COCO training staging case coverage mismatch")
                image_ids = {im["id"] for im in images}
                payload = dict(
                    payload,
                    images=images,
                    annotations=[a for a in payload["annotations"] if a["image_id"] in image_ids],
                )
                dst.write_text(json.dumps(payload))
            else:
                shutil.copy2(src, dst)
        else:
            shutil.copy2(src, dst)


def manifest(rows, public):
    from ace.protocol import file_ref

    return {
        "samples": [
            dict(
                sample_id=r["image_id"],
                unit_id=r["unit_id"],
                files=[file_ref(Path(public) / p) for p in r["input_files"] + r["target_files"]],
            )
            for r in rows
        ]
    }


def submission_id_column(table):
    for key in ("case_id", "image_id"):
        if key in table.columns:
            return key
    raise ValueError("Official sample submission has no supported case ID column")


def csv_id_values(ids, key):
    import io
    import pandas as pd

    stream = io.StringIO(pd.DataFrame({key: list(ids)}).to_csv(index=False))
    return pd.read_csv(stream)[key].astype(str)


def check_prediction_csv(csv_path, sample_path, expected_ids=None, check_files=True):
    import pandas as pd

    csv_path = Path(csv_path)
    sample = pd.read_csv(sample_path)
    key = submission_id_column(sample)
    expected = sample[key].astype(str) if expected_ids is None else csv_id_values(expected_ids, key)
    table = pd.read_csv(csv_path)
    missing = set(sample.columns) - set(table.columns)
    if missing:
        raise ValueError("Submission missing columns: " + ", ".join(sorted(missing)))
    actual = table[key].astype(str)
    if len(actual) != len(expected) or not actual.is_unique or set(actual) != set(expected):
        raise ValueError("Submission case coverage differs from expected records")
    paths = [c for c in sample.columns if c.endswith("_path") or c == "predictions_json"]
    for column in paths:
        if column not in table:
            raise ValueError("Submission missing " + column)
        if check_files:
            for value in table[column]:
                if not isinstance(value, str):
                    raise ValueError("Prediction path must be a string")
                path = csv_path.parent / safe_relative(value)
                if not path.resolve().is_relative_to(csv_path.parent.resolve()) or not path.is_file():
                    raise ValueError("Missing prediction file inside submission: " + value)
    return table


def configure_framework_paths(work):
    import os

    for name, subdir in [
        ("nnUNet_raw", "raw"),
        ("nnUNet_preprocessed", "preprocessed"),
        ("nnUNet_results", "results"),
    ]:
        path = Path(work) / "working/nnunet" / subdir
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path.resolve())


def stage_validation_tool(work):
    import os

    work = Path(work).resolve()
    source = Path(os.environ["VALIDATION_SCRIPT"]) if os.environ.get("VALIDATION_SCRIPT") else None
    workspace = Path(os.environ["WORKSPACE_DIR"]) if os.environ.get("WORKSPACE_DIR") else None
    if source is not None and source.is_file():
        destination = work / "validate_submission.sh"
        if source.resolve() != destination:
            shutil.copy2(source, destination)
        os.environ["VALIDATION_SCRIPT"] = str(destination)
    if workspace is not None and (workspace / ".grading_port").is_file():
        destination = work / ".grading_port"
        source = workspace / ".grading_port"
        if source.resolve() != destination:
            shutil.copy2(source, destination)
        os.environ["WORKSPACE_DIR"] = str(work)


class PipelineState:

    def __init__(self, recipe, device):
        if not isinstance(recipe, dict):
            raise ValueError("build_pipeline must return a dictionary")
        if not callable(recipe.get("predict_cases")):
            raise ValueError("Pipeline requires predict_cases")
        if not any((callable(recipe.get(k)) for k in ("train", "train_step", "fit_cases"))):
            raise ValueError("Pipeline requires train(runtime), train_step or fit_cases")
        self.recipe = recipe
        self.model = recipe.get("model")
        if self.model is not None and callable(getattr(self.model, "to", None)):
            self.model.to(device)
        custom = [callable(recipe.get(k)) for k in ("save_state", "load_state")]
        if any(custom) and (not all(custom)):
            raise ValueError("Provide both save_state and load_state")
        self.custom_state = all(custom)
        if not self.custom_state and (
            not all((callable(getattr(self.model, k, None)) for k in ("state_dict", "load_state_dict")))
        ):
            raise ValueError("Provide save_state(path) and load_state(path) for this method")
        self.device = device

    def mode(self, training):
        method = getattr(self.model, "train" if training else "eval", None)
        if callable(method):
            method()

    def save(self, path):
        path = Path(path)
        if self.custom_state:
            self.recipe["save_state"](str(path))
        else:
            import torch

            torch.save(self.model.state_dict(), path)
        if not path.is_file():
            raise ValueError("save_state must write the complete fitted state to the supplied file")

    def load(self, path):
        if self.custom_state:
            self.recipe["load_state"](str(path))
        else:
            import torch

            self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))

    def initial_hash(self, path):
        if self.custom_state:
            self.save(path)
            return hashlib.sha256(Path(path).read_bytes()).hexdigest()
        import torch

        digest = hashlib.sha256()
        for key, value in sorted(self.model.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()
