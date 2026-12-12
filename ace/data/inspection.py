"""Inspection support for ACE."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from ace.protocol import file_ref, verify_ref

POLICY = "on-demand-training-v1"
CHECKS = {"metadata", "intensity", "spatial_sample", "pair_similarity"}
MAX_SHARED_OBSERVATIONS = 16
MAX_SHARED_CONTEXT = 10000
NOTICE = "Small training-sample measurements, not population statistics or visual interpretation. Volumes use the central voxel-axis-2 slice. Matching IDs/shapes, correlation and spatial samples do not establish anatomical registration. Unknown correspondence stays unknown. Supplemental probes do not read shared label tables. No training or validation is performed."
INSTRUCTIONS = r"""Read shared_data_summary first: it contains earlier training-sample observations
and baseline_eda from this run, with their scope and evidence references. The
baseline profiles training manifests/headers and a broader deterministic pixel
sample; its coverage/status distinguish full-pool facts from sampled results.
Reuse established facts.
Use inspect_data only when a property relevant to the proposed method remains
unresolved or needs additional sample coverage. If no shared observations exist,
establish the needed facts before choosing a method. Return only
{"inspect_data":{"question":"what matters for method choice", "checks":["metadata","intensity"], "sample_ids":["training ID"]}}.
Omit sample_ids to inspect up to three spread-out training cases. Available checks:
metadata (shape/channels/spacing), intensity (sampled values), spatial_sample (8x8
numeric grid, not a viewed image), pair_similarity (same-grid input/target statistics,
not registration evidence). Request only what helps; results are cached and carried
forward. No general Python execution or visual interpretation is available here.
Use the results to search/read relevant method guides. If an unresolved property
changes suitability, compare candidates with different assumptions before choosing
one; carry the chosen assumption into implementation and later improvement."""


def enabled(spec):
    return spec.get("generator", {}).get("generation", {}).get("data_inspection") == POLICY


def configure_access(spec, folder, *, max_cases=64):
    if enabled(spec):
        spec["task"].pop("data_observations", None)
        from ace.data.profile import EDA_POLICY as EDA_POLICY, validate_max_cases

        spec["task"]["data_access"] = dict(
            policy=POLICY,
            baseline_policy=EDA_POLICY,
            baseline_max_cases=validate_max_cases(max_cases),
            cache_directory=str(Path(folder).resolve()),
        )


def _write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _plane(array):
    import numpy as np

    value = np.asarray(array)
    if value.ndim == 3:
        value = value.astype(float).mean(axis=-1)
    if value.ndim != 2:
        raise ValueError("Spatial comparison requires a two-dimensional image plane")
    return value


def _correlation(left, right):
    import numpy as np

    valid = np.isfinite(left) & np.isfinite(right)
    x, y = (left[valid].astype(float), right[valid].astype(float))
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def inspect_rows(rows, checks, deadline):
    import numpy as np
    from ace.data.profile import inspect_file

    result = dict(
        policy=POLICY,
        scope="training_only",
        status="complete",
        notice=NOTICE,
        checks=checks,
        visual_input_to_model=False,
        cases=[],
    )
    for row in rows:
        if time.monotonic() >= deadline:
            result["status"] = "partial"
            break
        case = dict(sample_id=row["sample_id"], files=[])
        result["cases"].append(case)
        arrays = []
        for item in row["files"]:
            if time.monotonic() >= deadline:
                result["status"] = "partial"
                break
            try:
                fact, array = inspect_file(item, with_array=True)
                if "intensity" not in checks:
                    for key in (
                        "sampled_values",
                        "finite_fraction",
                        "percentiles",
                        "nonzero_fraction",
                        "sampled_unique_values",
                    ):
                        fact.pop(key, None)
                if array is not None:
                    plane = _plane(array)
                    if "spatial_sample" in checks:
                        ys = np.linspace(0, plane.shape[0] - 1, min(8, plane.shape[0]), dtype=int)
                        xs = np.linspace(0, plane.shape[1] - 1, min(8, plane.shape[1]), dtype=int)
                        grid = plane[np.ix_(ys, xs)].astype(float)
                        fact["spatial_sample"] = dict(
                            rows=ys.tolist(),
                            columns=xs.tolist(),
                            channel_reduction="mean" if array.ndim == 3 else "none",
                            values=[
                                [round(float(v), 4) if np.isfinite(v) else None for v in line]
                                for line in grid
                            ],
                        )
                    arrays.append((item, plane))
                case["files"].append(fact)
            except Exception as error:
                case["files"].append(
                    dict(
                        path=item["path"],
                        role=item["role"],
                        status="unavailable",
                        error=type(error).__name__ + ": " + str(error)[:250],
                    )
                )
                result["status"] = "partial"
        if "pair_similarity" in checks:
            pairs = []
            inputs = [(item, a) for item, a in arrays if item["role"] == "input"]
            targets = [(item, a) for item, a in arrays if item["role"] == "target"]
            for left, a in inputs[:1]:
                for right, b in targets[:3]:
                    pair = dict(
                        input=left["path"],
                        target=right["path"],
                        same_shape=a.shape == b.shape,
                        correspondence="not_established_by_this_probe",
                    )
                    if a.shape == b.shape:
                        ys = np.arange(0, a.shape[0], max(1, (a.shape[0] + 255) // 256))
                        xs = np.arange(0, a.shape[1], max(1, (a.shape[1] + 255) // 256))
                        x, y = (a[np.ix_(ys, xs)].astype(float), b[np.ix_(ys, xs)].astype(float))
                        valid = np.isfinite(x) & np.isfinite(y)
                        pair.update(
                            sampled_grid_shape=list(x.shape),
                            pearson=_correlation(x, y),
                            mean_absolute_difference=(
                                float(np.abs(x[valid] - y[valid]).mean()) if valid.any() else None
                            ),
                            difference_units="original stored intensity units; no normalization or registration",
                        )
                    pairs.append(pair)
            case["pair_similarity"] = pairs
            if not pairs:
                case["pair_similarity_status"] = (
                    "unavailable: no readable role-labelled input/target image pair"
                )
    return result


class Inspector:

    def __init__(self, spec, folder, deadline, references=()):
        self.spec, self.deadline = (spec, deadline)
        self.folder = Path(folder)
        identity = dict(
            policy=POLICY,
            public=spec["task"].get("public_data_path"),
            setup=spec["task"].get("setup_ref"),
            train=spec["data"].get("manifests", {}).get("D"),
        )
        self.dataset_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self.cache = (
            Path(
                spec["task"]
                .get("data_access", {})
                .get("cache_directory", self.folder.parent / "data_inspection")
            )
            / self.dataset_key
        )
        self.seconds_used = 0.0
        self.results = []
        for ref in references[-2:]:
            result = json.loads(verify_ref(ref["artifact"]).read_text())
            if result["dataset_key"] != self.dataset_key:
                raise ValueError("Inherited inspection belongs to different training data")
            self.results.append(dict(ref, result=result, cache_hit=True))
        self.shared_index = self.cache / "shared_index.json"
        self.shared = []
        if self.shared_index.exists():
            index = json.loads(self.shared_index.read_text())
            if index.get("dataset_key") != self.dataset_key:
                raise ValueError("Shared inspection belongs to different training data")
            for record in index["observations"][-MAX_SHARED_OBSERVATIONS:]:
                if self._fresh(record):
                    result = json.loads(verify_ref(record["artifact"]).read_text())
                    if (
                        result.get("dataset_key") != self.dataset_key
                        or result.get("scope") != "training_only"
                    ):
                        raise ValueError("Shared inspection must describe this run's training data")
                    self.shared.append(dict(record, result=result))
        self.baseline = None
        from ace.data.profile import EDA_POLICY as EDA_POLICY

        if spec["task"].get("data_access", {}).get("baseline_policy") == EDA_POLICY:
            self._baseline_eda()
            _write(self.cache / "shared_summary.json", self.summary())

    def _baseline_eda(self):
        from ace.data.profile import (
            training_rows,
            EDA_POLICY as EDA_POLICY,
            DEFAULT_MAX_CASES,
            validate_max_cases,
        )

        configuration = dict(
            policy=EDA_POLICY,
            max_cases=validate_max_cases(
                self.spec["task"]["data_access"].get("baseline_max_cases", DEFAULT_MAX_CASES)
            ),
        )
        rows = training_rows(self.spec)
        paths = sorted({f["path"] for row in rows for f in row["files"]})
        stamps = [[p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns] for p in paths]
        index_path = self.cache / "baseline_index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text())
            if (
                index.get("dataset_key") == self.dataset_key
                and index.get("input_stamps") == stamps
                and (index.get("configuration") == configuration)
            ):
                self.baseline = dict(
                    report=json.loads(verify_ref(index["artifact"]).read_text())["report"],
                    artifact=index["artifact"],
                )
                return
        allowance = min(45.0, self.deadline - time.monotonic())
        report = dict(
            policy=EDA_POLICY,
            scope="training_only",
            status="unavailable",
            training_cases=len(rows),
            max_cases=configuration["max_cases"],
            reason="No time remains for initial EDA",
        )
        details = None
        self.cache.mkdir(parents=True, exist_ok=True)
        if allowance > 0.1:
            try:
                with tempfile.TemporaryDirectory(prefix="baseline-", dir=self.cache) as temporary:
                    work = Path(temporary)
                    _write(
                        work / "request.json",
                        dict(
                            rows=rows,
                            max_cases=configuration["max_cases"],
                            deadline=time.monotonic() + allowance - 0.05,
                        ),
                    )
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "ace.data.profile",
                            str(work / "request.json"),
                            str(work / "result.json"),
                        ],
                        capture_output=True,
                        timeout=allowance,
                    )
                    if proc.returncode:
                        raise RuntimeError(proc.stderr.decode(errors="replace")[-400:])
                    result = json.loads((work / "result.json").read_text())
                    report, details = (result["report"], result["details"])
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                report["reason"] = type(error).__name__ + ": " + str(error)[:400]
        stamp_key = hashlib.sha256(json.dumps([configuration, stamps]).encode()).hexdigest()
        path = self.cache / ("baseline_eda-" + stamp_key + ".json")
        _write(path, dict(report=report, details=details))
        _write(self.cache / "baseline_eda.json", dict(report=report, details=details))
        self.baseline = dict(report=report, artifact=file_ref(path))
        _write(
            index_path,
            dict(
                dataset_key=self.dataset_key,
                input_stamps=stamps,
                configuration=configuration,
                artifact=self.baseline["artifact"],
            ),
        )

    def _baseline_context(self):
        if not self.baseline:
            return None

        def compact(value):
            if isinstance(value, dict):
                return {
                    k: compact(v)
                    for k, v in value.items()
                    if k not in ("planned_ids", "inspected_ids", "header_errors")
                }
            if isinstance(value, list):
                return [compact(v) for v in value[:3]]
            return value

        result = dict(
            report=compact(self.baseline["report"]),
            artifact=self.baseline["artifact"],
            context_notice="Lists show at most three entries; full counts and observations are in the artifact.",
        )
        for key in ("metadata", "label_tables", "file_headers"):
            if len(json.dumps(result)) <= 5500:
                break
            if key in result["report"]:
                result["report"].pop(key)
                result.setdefault("omitted_sections", []).append(key)
        return result

    @staticmethod
    def _fresh(record):
        try:
            for path, size, modified in record["input_stamps"]:
                stamp = Path(path).stat()
                if (stamp.st_size, stamp.st_mtime_ns) != (size, modified):
                    return False
            return True
        except OSError:
            return False

    def summary(self):
        summary = dict(
            dataset_key=self.dataset_key,
            scope="training_only",
            notice=NOTICE,
            observations=[],
            omitted_observations=0,
        )
        if self.baseline:
            summary["baseline_eda"] = self._baseline_context()
        file_fields = (
            "path",
            "role",
            "status",
            "shape",
            "dtype",
            "image_mode",
            "spacing",
            "axis_codes",
            "sample_region",
            "finite_fraction",
            "percentiles",
            "nonzero_fraction",
            "reason",
            "error",
        )
        for row in reversed(self.shared):
            if not self._fresh(row):
                continue
            result = row["result"]
            cases = []
            for case in result["cases"]:
                compact = dict(
                    sample_id=case["sample_id"],
                    files=[{k: f[k] for k in file_fields if k in f} for f in case["files"]],
                )
                for key in ("pair_similarity", "pair_similarity_status"):
                    if key in case:
                        compact[key] = case[key]
                cases.append(compact)
            observation = dict(
                question=row["question"],
                artifact=row["artifact"],
                checks=result["checks"],
                status=result["status"],
                cases=cases,
            )
            trial = dict(summary, observations=[observation] + summary["observations"])
            if len(json.dumps(trial)) <= MAX_SHARED_CONTEXT - 128:
                summary = trial
            else:
                summary["omitted_observations"] += 1
        return summary

    def _share(self, entry, stamps):
        record = dict(
            question=entry["question"],
            artifact=entry["artifact"],
            input_stamps=[list(s) for s in stamps],
            result=entry["result"],
        )
        self.shared = [
            r for r in self.shared if r["artifact"]["path"] != entry["artifact"]["path"] and self._fresh(r)
        ][-(MAX_SHARED_OBSERVATIONS - 1) :] + [record]
        _write(
            self.shared_index,
            dict(
                dataset_key=self.dataset_key,
                observations=[{k: v for k, v in r.items() if k != "result"} for r in self.shared],
            ),
        )
        _write(self.cache / "shared_summary.json", self.summary())

    def references(self):
        return [{k: row[k] for k in ("question", "artifact")} for row in self.results]

    def read(self, request):
        from ace.data.profile import selected_records

        if not isinstance(request, dict) or set(request) - {"question", "checks", "sample_ids"}:
            raise ValueError("inspect_data accepts question, checks, and optional training sample_ids")
        question = request.get("question")
        checks = request.get("checks", ["metadata", "intensity"])
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 500:
            raise ValueError("State a short data question relevant to method choice")
        if (
            not isinstance(checks, list)
            or not checks
            or any((not isinstance(v, str) or v not in CHECKS for v in checks))
        ):
            raise ValueError(
                "Unknown inspection check; use metadata/intensity/spatial_sample/pair_similarity"
            )
        checks = sorted(set(checks))
        rows = selected_records(self.spec, request.get("sample_ids"))
        stamps = [
            (f["path"], Path(f["path"]).stat().st_size, Path(f["path"]).stat().st_mtime_ns)
            for row in rows
            for f in row["files"]
        ]
        key = hashlib.sha256(
            json.dumps(dict(rows=rows, checks=checks, stamps=stamps), sort_keys=True).encode()
        ).hexdigest()
        path = self.cache / (key + ".json")
        hit = path.exists()
        if hit:
            result = json.loads(path.read_text())
        else:
            allowance = min(20.0 - self.seconds_used, self.deadline - time.monotonic())
            if allowance <= 0.1:
                return dict(
                    question=question,
                    status="unavailable",
                    reason="Data inspection time allowance exhausted; use existing evidence",
                )
            self.cache.mkdir(parents=True, exist_ok=True)
            started = time.monotonic()
            try:
                with tempfile.TemporaryDirectory(prefix="read-", dir=self.cache) as temporary:
                    work = Path(temporary)
                    _write(
                        work / "request.json", dict(rows=rows, checks=checks, deadline=started + allowance)
                    )
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "ace.data.inspection",
                            str(work / "request.json"),
                            str(work / "result.json"),
                        ],
                        capture_output=True,
                        timeout=allowance,
                    )
                    if proc.returncode:
                        raise RuntimeError(proc.stderr.decode(errors="replace")[-400:])
                    result = json.loads((work / "result.json").read_text())
                result["dataset_key"] = self.dataset_key
                if result["status"] == "complete":
                    _write(path, result)
                else:
                    self.folder.mkdir(parents=True, exist_ok=True)
                    path = self.folder / ("partial-inspection-" + key + ".json")
                    _write(path, result)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
                return dict(
                    question=question,
                    status="unavailable",
                    reason=type(error).__name__ + ": " + str(error)[:400],
                )
            finally:
                self.seconds_used += time.monotonic() - started
        entry = dict(question=question, artifact=file_ref(path), cache_hit=hit, result=result)
        self.results = [r for r in self.results if r["artifact"]["path"] != str(path.resolve())][-1:] + [
            entry
        ]
        self._share(entry, stamps)
        return entry


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    _write(Path(sys.argv[2]), inspect_rows(request["rows"], request["checks"], request["deadline"]))
