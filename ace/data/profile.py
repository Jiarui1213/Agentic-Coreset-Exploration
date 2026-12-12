"""Training-data profiling and image readers."""

from pathlib import Path
import json, sys, time
import csv
import math
from collections import Counter, defaultdict
import random
from ace.protocol import file_ref, verify_ref


def _tiff_layout(series):
    axes = series.axes
    shape = series.shape
    if axes not in ("YX", "YXS", "YXC", "SYX", "CYX"):
        raise ValueError("Unsupported TIFF raster axes: " + axes)
    channel_axis = axes.index("S") if "S" in axes else axes.index("C") if "C" in axes else None
    header = dict(
        shape=[int(shape[axes.index("Y")]), int(shape[axes.index("X")])],
        channels=int(shape[channel_axis]) if channel_axis is not None else 1,
        dtype=str(series.dtype),
        axes=axes,
        mode="TIFF",
    )
    return (channel_axis, header)


def raster_header(path):
    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as image:
            return _tiff_layout(image.series[0])[1]
    from PIL import Image

    with Image.open(path) as im:
        return dict(shape=[im.height, im.width], channels=len(im.getbands()), mode=im.mode)


def raster_array(path):
    import numpy as np

    if Path(path).suffix.lower() in (".tif", ".tiff"):
        import tifffile

        with tifffile.TiffFile(path) as image:
            series = image.series[0]
            channel_axis, _ = _tiff_layout(series)
            array = series.asarray()
        return np.moveaxis(array, channel_axis, -1) if channel_axis is not None else array
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im).copy()


def selected_records(spec, sample_ids=None):
    public = Path(spec["task"]["public_data_path"]).resolve(strict=True)
    pool = _training_rows(spec)
    if sample_ids is not None:
        if (
            not isinstance(sample_ids, list)
            or not 1 <= len(sample_ids) <= 3
            or any((not isinstance(i, str) for i in sample_ids))
            or (len(set(sample_ids)) != len(sample_ids))
        ):
            raise ValueError("Select one to three distinct training sample IDs")
        available = {r["sample_id"]: i for i, r in enumerate(pool)}
        if not set(sample_ids) <= set(available):
            examples = (
                [pool[i]["sample_id"] for i in sorted({0, len(pool) // 2, len(pool) - 1})] if pool else []
            )
            raise ValueError(
                "Only training sample IDs are available for inspection. Omit sample_ids to inspect default training cases, or use exact IDs from "
                + repr(examples)
                + ". Filenames and unit_id values are not sample IDs."
            )
        indices = [available[i] for i in sample_ids]
    else:
        indices = sorted({0, len(pool) // 2, len(pool) - 1}) if pool else []
    selected = []
    for i in indices:
        row = dict(sample_id=pool[i]["sample_id"], files=[])
        for f in pool[i]["files"][:4]:
            path = Path(f["path"])
            path = (public / path).resolve(strict=True)
            if not path.is_relative_to(public):
                raise ValueError("Observation file escapes public data root")
            row["files"].append(dict(f, path=str(path)))
        selected.append(row)
    return selected


def inspect_file(item, with_array=False):
    import numpy as np

    path = Path(item["path"])
    name = path.name.lower()
    fact = dict(path=str(path), role=item["role"], status="observed", file_bytes=path.stat().st_size)
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        volume = nib.load(path)
        shape = volume.shape
        if len(shape) < 3:
            raise ValueError("Expected at least three NIfTI dimensions")
        if shape[0] * shape[1] > 16000000:
            raise ValueError("Volume slice exceeds observation pixel limit")
        plane = shape[2] // 2
        key = (slice(None), slice(None), plane) + tuple((0 for _ in shape[3:]))
        arr = np.asanyarray(volume.dataobj[key])
        fact.update(
            shape=list(shape),
            dtype=str(volume.get_data_dtype()),
            spacing=list(map(float, volume.header.get_zooms())),
            axis_codes=list(nib.aff2axcodes(volume.affine)),
            affine=volume.affine.tolist(),
            sample_region=dict(voxel_axis=2, index=plane, extra_dimensions_index=0),
        )
    elif name.endswith(".npy"):
        volume = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = volume.shape
        if len(shape) >= 2 and shape[0] * shape[1] > 16000000:
            raise ValueError("Array slice exceeds observation pixel limit")
        key = (
            (slice(None), slice(None), shape[2] // 2) + tuple((0 for _ in shape[3:]))
            if len(shape) >= 3
            else (...,)
        )
        arr = np.asanyarray(volume[key])
        fact.update(
            shape=list(shape),
            dtype=str(volume.dtype),
            sample_region="central array-axis-2 slice" if len(shape) >= 3 else "array",
        )
    elif name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
        from PIL import Image

        with Image.open(path) as im:
            if im.width * im.height > 16000000:
                raise ValueError("Image exceeds bounded observation pixel limit")
            arr = np.asarray(im)
            fact.update(
                shape=list(arr.shape),
                dtype=str(arr.dtype),
                image_mode=im.mode,
                sample_region="first image frame",
            )
    else:
        fact.update(status="metadata_only", reason="Non-image file; table contents not inspected")
        return (fact, None) if with_array else fact
    values = arr.reshape(-1)[:: max(1, (arr.size + 65535) // 65536)]
    finite = values[np.isfinite(values)]
    fact.update(
        sampled_values=int(values.size),
        finite_fraction=float(np.isfinite(values).mean()) if values.size else None,
        percentiles=(
            dict(
                zip(
                    ["p0", "p1", "p50", "p99", "p100"], map(float, np.percentile(finite, [0, 1, 50, 99, 100]))
                )
            )
            if finite.size
            else {}
        ),
        nonzero_fraction=float(np.count_nonzero(finite) / finite.size) if finite.size else None,
    )
    if finite.size and np.issubdtype(finite.dtype, np.integer):
        unique = np.unique(finite)
        if len(unique) <= 32:
            fact["sampled_unique_values"] = unique.tolist()
    fact["artifact"] = file_ref(path)
    if item.get("expected_sha256") and fact["artifact"]["sha256"] != item["expected_sha256"]:
        raise ValueError("Training file differs from its manifest")
    return (fact, arr) if with_array else fact


EDA_POLICY = "training-baseline-eda-v1"
DEFAULT_MAX_CASES = 64
GROUP_FIELDS = ("organ", "modality", "source", "site", "scanner", "class")


def _training_rows(spec):
    from ace.execution.interface import official, records
    from ace.protocol import verify_ref

    if official(spec):
        raw = records(spec, "train")
        rows = [
            dict(
                sample_id=r["image_id"],
                unit_id=r.get("unit_id", r["image_id"]),
                metadata=r.get("metadata", {}),
                files=[
                    dict(path=p, role=role)
                    for key, role in (("input_files", "input"), ("target_files", "target"))
                    for p in r[key]
                ],
            )
            for r in raw
        ]
    else:
        raw = json.loads(verify_ref(spec["data"]["manifests"]["D"]).read_text())["samples"]
        rows = [
            dict(
                sample_id=r["sample_id"],
                unit_id=r.get("unit_id", r["sample_id"]),
                metadata={},
                files=[
                    dict(path=f["path"], role="unspecified", expected_sha256=f["sha256"]) for f in r["files"]
                ],
            )
            for r in raw
        ]
    return rows


def training_rows(spec):
    public = Path(spec["task"]["public_data_path"]).resolve(strict=True)
    rows = _training_rows(spec)
    for row in rows:
        for f in row["files"]:
            path = (public / f["path"]).resolve(strict=True)
            if not path.is_relative_to(public):
                raise ValueError("EDA file escapes public data root")
            f["path"] = str(path)
    return rows


def distribution(values):
    counts = Counter((json.dumps(v, sort_keys=True) for v in values))
    return dict(
        total=sum(counts.values()),
        distinct=len(counts),
        most_common=[dict(value=json.loads(k), count=n) for k, n in counts.most_common(6)],
    )


def validate_max_cases(value):
    if type(value) is not int or value < 0:
        raise ValueError("EDA max_cases must be a nonnegative integer; 0 removes the case-count cap")
    return value


def representatives(rows, max_cases=DEFAULT_MAX_CASES):
    validate_max_cases(max_cases)
    groups = defaultdict(list)
    for row in rows:
        key = tuple((str(row["metadata"].get(k, "unknown")) for k in GROUP_FIELDS))
        groups[key].append(row)
    rng = random.Random(42)
    for values in groups.values():
        rng.shuffle(values)
    chosen, remaining, units = ([], [], set())
    while any(groups.values()):
        for key in sorted(groups):
            if not groups[key]:
                continue
            row = groups[key].pop()
            if row["unit_id"] not in units:
                units.add(row["unit_id"])
                chosen.append(row)
            else:
                remaining.append(row)
    return (chosen + remaining)[: max_cases or None]


def group_coverage(rows, planned, inspected, fields):
    result = {}
    for field in fields:
        values = lambda items: {
            json.dumps(r["metadata"].get(field, "unknown"), sort_keys=True) for r in items
        }
        eligible, chosen, observed = (values(rows), values(planned), values(inspected))
        missing = sorted(eligible - observed)
        result[field] = dict(
            total_groups=len(eligible),
            planned_groups=len(chosen),
            inspected_groups=len(observed),
            uncovered_count=len(missing),
            uncovered_values=[json.loads(v) for v in missing[:20]],
            uncovered_examples=[
                dict(
                    value=json.loads(v),
                    training_sample_ids=[
                        r["sample_id"]
                        for r in rows
                        if json.dumps(r["metadata"].get(field, "unknown"), sort_keys=True) == v
                    ][:3],
                )
                for v in missing[:20]
            ],
        )
    return result


def image_header(path):
    name = path.name.lower()
    if name.endswith((".nii", ".nii.gz")):
        import nibabel as nib

        image = nib.load(path)
        return dict(
            shape=list(image.shape),
            dtype=str(image.get_data_dtype()),
            spacing=list(map(float, image.header.get_zooms())),
            axis_codes=list(nib.aff2axcodes(image.affine)),
        )
    if name.endswith(".npy"):
        import numpy as np

        image = np.load(path, mmap_mode="r", allow_pickle=False)
        return dict(shape=list(image.shape), dtype=str(image.dtype))
    if name.endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")):
        return raster_header(path)
    return None


def label_table(path, ids, deadline):
    columns = defaultdict(list)
    matched = set()
    duplicates = set()
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        key = next((k for k in ("image_id", "case_id", "sample_id") if k in (reader.fieldnames or [])), None)
        if key is None:
            return dict(path=str(path), status="unavailable", reason="No exact supported case-ID column")
        fields = [k for k in reader.fieldnames if k != key][:8]
        complete = True
        for row in reader:
            if time.monotonic() >= deadline:
                complete = False
                break
            if row[key] not in ids:
                continue
            if row[key] in matched:
                duplicates.add(row[key])
            matched.add(row[key])
            for field in fields:
                columns[field].append(row[field])
    result = dict(
        path=str(path),
        matched_training_ids=len(matched),
        requested_training_ids=len(ids),
        duplicate_training_ids=sorted(duplicates)[:6],
        status="complete" if complete and matched == ids and (not duplicates) else "partial",
        columns={},
    )
    for field, values in columns.items():
        dist = distribution(values)
        item = dict(count=len(values), missing=sum((v == "" for v in values)))
        if dist["distinct"] <= 20:
            item["value_counts"] = dist
        try:
            numeric = [float(v) for v in values if v != ""]
            finite = [v for v in numeric if math.isfinite(v)]
            item["nonfinite"] = len(numeric) - len(finite)
            if finite:
                import numpy as np

                item["numeric"] = dict(
                    mean=float(np.mean(finite)), std=float(np.std(finite)), min=min(finite), max=max(finite)
                )
        except ValueError:
            item["value_counts"] = dist
        result["columns"][field] = item
    return result


def capture(rows, deadline, max_cases=DEFAULT_MAX_CASES):
    from ace.data.inspection import inspect_rows

    validate_max_cases(max_cases)
    report = dict(
        policy=EDA_POLICY,
        scope="training_only",
        status="complete",
        training_cases=len(rows),
        independent_units=len({r["unit_id"] for r in rows}),
        metadata={
            k: distribution([r["metadata"].get(k, "unknown") for r in rows])
            for k in GROUP_FIELDS
            if any((k in r["metadata"] for r in rows))
        },
        limitations=[
            "Case/unit/metadata counts use the training manifest; group identity is not independently verified.",
            "Headers cover only the successfully scanned files; pixel and pair statistics use the reported case/sample scope.",
            "A case-count budget is a cost control, not a guarantee of statistical representativeness. Unobserved groups require targeted checks.",
            "Volume pixel statistics use a central slice, not whole volumes. Numerical agreement does not prove anatomical registration.",
            "No visual interpretation, model training or held-out case scoring is performed.",
        ],
        file_headers={},
        header_files_scanned=0,
        nonimage_files=0,
        header_errors=[],
        label_tables=[],
    )
    files = {}
    table_ids = defaultdict(set)
    for row in rows:
        for f in row["files"]:
            files[f["path"], f["role"]] = f
            if f["role"] == "target" and Path(f["path"]).suffix.lower() == ".csv":
                table_ids[f["path"]].add(row["sample_id"])
    report["eligible_files"] = len(files)
    headers = defaultdict(lambda: defaultdict(list))
    header_deadline = min(deadline, time.monotonic() + max(0, deadline - time.monotonic()) * 0.5)
    for f in files.values():
        if time.monotonic() >= header_deadline:
            report["status"] = "partial"
            break
        try:
            header = image_header(Path(f["path"]))
            if header is None:
                report["nonimage_files"] += 1
            else:
                report["header_files_scanned"] += 1
            for key, value in (header or {}).items():
                headers[f["role"]][key].append(value)
        except Exception as error:
            report["status"] = "partial"
            if len(report["header_errors"]) < 6:
                report["header_errors"].append(dict(path=f["path"], error=str(error)[:200]))
    report["file_headers"] = {
        role: {k: distribution(v) for k, v in fields.items()} for role, fields in headers.items()
    }
    for path, ids in table_ids.items():
        if time.monotonic() >= deadline:
            report["status"] = "partial"
            break
        try:
            report["label_tables"].append(label_table(Path(path), ids, deadline))
        except Exception as error:
            report["label_tables"].append(dict(path=path, status="unavailable", reason=str(error)[:200]))
    selected = representatives(rows, max_cases)
    details = inspect_rows(selected, ["metadata", "intensity", "pair_similarity"], deadline)
    inspected_ids = {
        c["sample_id"] for c in details["cases"] if any(("finite_fraction" in f for f in c["files"]))
    }
    inspected = [r for r in selected if r["sample_id"] in inspected_ids]
    report["pixel_sample"] = dict(
        max_cases=max_cases,
        case_count_cap="none" if max_cases == 0 else max_cases,
        planned_cases=len(selected),
        planned_ids=[r["sample_id"] for r in selected],
        processed_cases=len(details["cases"]),
        inspected_cases=len(inspected),
        inspected_ids=[r["sample_id"] for r in inspected],
        status=details["status"],
        inspected_case_fraction=len(inspected) / len(rows) if rows else 0.0,
        inspected_units=len({r["unit_id"] for r in inspected}),
        selection="seed 42; known metadata groups round-robin, distinct units first",
        groups={
            k: distribution([r["metadata"].get(k, "unknown") for r in selected]) for k in report["metadata"]
        },
        inspected_groups={
            k: distribution([r["metadata"].get(k, "unknown") for r in inspected]) for k in report["metadata"]
        },
        group_coverage=group_coverage(rows, selected, inspected, report["metadata"]),
    )
    stats = defaultdict(lambda: defaultdict(list))
    pairs = []
    for case in details["cases"]:
        for f in case["files"]:
            role = stats[f["role"]]
            for key in ("finite_fraction", "nonzero_fraction"):
                if key in f:
                    role[key].append(f[key])
            for key in ("p0", "p50", "p100"):
                if key in f.get("percentiles", {}):
                    role[key].append(f["percentiles"][key])
        pairs.extend(case.get("pair_similarity", []))
    report["sampled_file_statistics"] = {
        role: {k: dict(files=len(v), min=min(v), max=max(v)) for k, v in fields.items()}
        for role, fields in stats.items()
    }
    report["sampled_pairs"] = dict(
        pairs=len(pairs),
        matching_shapes=sum((p["same_shape"] for p in pairs)),
        correspondence="not_established_by_this_profile",
    )
    if details["status"] != "complete" or any((t["status"] != "complete" for t in report["label_tables"])):
        report["status"] = "partial"
    return dict(report=report, details=details)


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    result = capture(request["rows"], request["deadline"], request.get("max_cases", DEFAULT_MAX_CASES))
    Path(sys.argv[2]).write_text(json.dumps(result, allow_nan=False))
