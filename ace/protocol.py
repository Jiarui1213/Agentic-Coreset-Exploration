"""Protocol support for ACE."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from ace.models import Metric, ProtocolError, canonical, digest


def file_ref(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def verify_ref(ref):
    path = Path(ref["path"])
    if not path.is_file():
        raise ProtocolError(f"File missing: {path}")
    return path


class Protocol:

    def __init__(self, document):
        self.document = json.loads(canonical(document))
        self.protocol_id = digest(self.document)
        transform = self.document["metric"]["transform"]
        if set(transform) != {"direction", "raw_bounds"}:
            raise ValueError("Metric transform requires only direction and explicit raw_bounds (or null)")
        self.metric = Metric(**transform)
        self.manifests = {}
        self.refs = []

    @property
    def curriculum_selection(self):
        return self.document["data"].get("selection", {}).get("mode") == "task_curriculum"

    def count(self, fidelity):
        if self.curriculum_selection and fidelity in ("L",):
            return self.document["data"]["selection"]["counts"][fidelity]
        return len(self.manifests[fidelity])

    def validate(self, cfg):
        if not self.curriculum_selection:
            raise ValueError("ACE requires a frozen task curriculum")
        d = self.document
        self.metric.validate()
        if d.get("search_mode") != "L_F":
            raise ValueError("ACE requires an L/F protocol")
        for section in ["task", "data", "metric", "fidelities", "resource", "generator", "run"]:
            if not isinstance(d.get(section), dict):
                raise ValueError(f"Missing {section} spec")
        for key in ["task_id", "description", "allowed_resources", "output_format"]:
            if not d["task"].get(key):
                raise ValueError(f"Missing TaskSpec.{key}")
        for key in ["name", "evaluator_version", "evaluator_ref"]:
            if not d["metric"].get(key):
                raise ValueError(f"Missing MetricSpec.{key}")
        for key in ["gpu_count", "gpu_memory_bytes", "ram_bytes", "cpu_count"]:
            if key not in d["resource"]:
                raise ValueError(f"Missing ResourceSpec.{key}")
        for key in [
            "model",
            "parameters",
            "implementation_ref",
            "command",
        ]:
            if key not in d["generator"]:
                raise ValueError(f"Missing GeneratorSpec.{key}")
        if not d["run"].get("run_id"):
            raise ValueError("run_id is required")
        if d["run"].get("config_hash") != digest(asdict(cfg)):
            raise ValueError("Config hash mismatch")
        if d["run"].get("search_seed") != cfg.search_seed:
            raise ValueError("Search seed mismatch")
        unit = d["data"].get("independent_unit")
        if not isinstance(unit, str) or not unit:
            raise ValueError("Declare independent unit explicitly")
        self.refs = []
        self.manifests = {}
        for name in ["D", "V", "F"]:
            ref = d["data"]["manifests"][name]
            path = verify_ref(ref)
            self.refs.append(ref)
            rows = json.loads(path.read_text())["samples"]
            ids = [r["sample_id"] for r in rows]
            if not rows or any((not isinstance(i, str) or not i for i in ids)) or len(set(ids)) != len(ids):
                raise ValueError(f"Invalid {name} sample IDs")
            if any(
                (
                    not isinstance(r.get("unit_id"), str) or not r["unit_id"] or (not r.get("files"))
                    for r in rows
                )
            ):
                raise ValueError("Each sample needs independent unit ID and file hashes")
            for row in rows:
                for item in row["files"]:
                    verify_ref(item)
                    self.refs.append(item)
            self.manifests[name] = {r["sample_id"]: r for r in rows}
        sets = {k: set(v) for k, v in self.manifests.items()}
        if not (sets["F"] == sets["D"] and sets["D"].isdisjoint(sets["V"])):
            raise ValueError("Require F=D disjoint V")
        counts = d["data"]["selection"]["counts"]
        if type(counts.get("L")) is not int or not 0 < counts["L"] < len(sets["D"]):
            raise ValueError("Require integer 0 < L_count < F_count")
        from ace.data.coreset import load_policy, validate_policy

        ref = d["data"]["selection"]["policy"]
        policy, arrays = load_policy(verify_ref(ref))
        validate_policy(policy, arrays, list(self.manifests["D"]))
        if policy["counts"] != counts:
            raise ValueError("Curriculum counts mismatch")
        self.refs.extend([ref, policy["arrays"], policy["evidence"]])
        self.refs.extend(policy.get("reference", {}).get("source_refs", []))
        if "agent_decision" in policy:
            self.refs.append(policy["agent_decision"])
        for name in ["F"]:
            if any((row != self.manifests["D"][i] for i, row in self.manifests[name].items())):
                raise ValueError("Subset sample identity differs from D")
        train_units = {r["unit_id"] for r in self.manifests["D"].values()}
        val_units = {r["unit_id"] for r in self.manifests["V"].values()}
        if train_units & val_units:
            raise ValueError("Train/validation independent-unit leakage")
        self.refs.append(d["metric"]["evaluator_ref"])
        self.refs.append(d["generator"]["implementation_ref"])
        for f in ["L", "F"]:
            spec = d["fidelities"][f]
            for key in [
                "manifest_sha256",
                "schedule",
                "checkpoint_rule",
                "seed",
                "runner_ref",
                "runner_command",
                "evaluator_version",
                "initialization_rule",
            ]:
                if key not in spec:
                    raise ValueError(f"Missing FidelitySpec[{f}].{key}")
            manifest_hash = None if f == "L" else d["data"]["manifests"][f]["sha256"]
            if spec["manifest_sha256"] != manifest_hash:
                raise ValueError("Fidelity manifest mismatch")
            if type(spec["seed"]) is not int:
                raise ValueError("Invalid fidelity seed")
            schedule = spec["schedule"]
            if f == "F":
                from ace.execution.training import validate_final_schedule

                validate_final_schedule(schedule)
                if spec["checkpoint_rule"] != "best_validation":
                    raise ValueError("F requires the best-validation checkpoint")
                if type(d["task"].get("test_count")) is not int or d["task"]["test_count"] <= 0:
                    raise ValueError("F requires test_count for output planning")
            else:
                from ace.execution.training import L_STOPPING_POLICY

                if (
                    schedule.get("unit") != "agent_plan"
                    or "count" in schedule
                    or spec["checkpoint_rule"] != "agent_declared"
                ):
                    raise ValueError("L requires a finite candidate training plan")
                if schedule.get("stopping_policy") not in (None, L_STOPPING_POLICY):
                    raise ValueError("Unknown L stopping policy")
            if spec["initialization_rule"] != "fresh_from_declared_source":
                raise ValueError("Warm-start is not supported")
            if spec["evaluator_version"] != d["metric"]["evaluator_version"]:
                raise ValueError("Evaluator version mismatch")
            self.refs.append(spec["runner_ref"])
        self.refs.extend(d.get("implementation_refs", []))
        self.refs = list({(r["path"], r["sha256"]): r for r in self.refs}.values())
        self.check_integrity()

    def check_integrity(self):
        if digest(self.document) != self.protocol_id:
            raise ProtocolError("Protocol mutated")
        for ref in self.refs:
            verify_ref(ref)

    def evaluation_identity(self, fidelity):
        # The protocol digest already binds the data, evaluator, schedule and seed.
        return dict(protocol_id=self.protocol_id, fidelity=fidelity)

    def expected_binding(self, node, fidelity, key):
        binding = dict(
            evaluation_key=key,
            code_hash=node.snapshot.code_hash,
            config_hash=node.snapshot.config_hash,
            init_hash=node.snapshot.init_hash,
            protocol_id=self.protocol_id,
            fidelity=fidelity,
            manifest_sha256=self.document["fidelities"][fidelity]["manifest_sha256"],
            validation_sha256=self.document["data"]["manifests"]["V"]["sha256"],
            evaluator_sha256=self.document["metric"]["evaluator_ref"]["sha256"],
            seed=self.document["fidelities"][fidelity]["seed"],
        )
        return binding

    def validate_report(self, report, node, fidelity, key, *, allow_pruned=False):
        if report.get("status") != "VALID":
            raise ValueError(report.get("failure_reason", "runtime"))
        expected = self.expected_binding(node, fidelity, key)
        actual = report.get("binding")
        if actual != expected:
            fields = (
                sorted(
                    (
                        k
                        for k in set(actual) | set(expected)
                        if k not in actual or k not in expected or actual[k] != expected[k]
                    )
                )
                if isinstance(actual, dict)
                else ["binding"]
            )
            raise ValueError("protocol_violation: provenance mismatch: " + ", ".join(fields))
        checks = report.get("checks", {})
        coverage_check = "sample_coverage"
        if report.get("timing", {}).get("training_coverage_policy") == "recorded-exposure-v1":
            coverage_check = "training_pool_verified"
        for check in [
            "schedule_complete",
            "split_verified",
            coverage_check,
            "metric_protocol",
            "resources_within_limits",
            "fresh_initialization",
        ]:
            if checks.get(check) is not True:
                raise ValueError(f"protocol_violation: missing verified {check}")
        if report.get("completed_schedule") != self.document["fidelities"][fidelity]["schedule"]:
            raise ValueError("protocol_violation: schedule incomplete")
        from ace.execution.training import (
            enabled as agent_training_enabled,
            validate_report as validate_agent_owned_report,
        )

        if agent_training_enabled(self.document):
            validate_agent_owned_report(report["timing"], self.document["fidelities"][fidelity]["schedule"])
        if fidelity != "L" and self.document["fidelities"]["L"]["schedule"]["unit"] == "agent_plan":
            old = node.evaluations.get("L")
            full_only = fidelity == "F" and node.birth_fidelity == "F"
            if full_only:
                declared = (
                    node.snapshot.method_config.get("generation", {})
                    .get("plan", {})
                    .get("execution_contract", {})
                    .get("training_plan")
                )
                if declared is not None and report["timing"].get("training_plan") != declared:
                    raise ValueError("Full-search training plan differs from checked candidate")
            elif (
                old is None
                or old.status != "VALID"
                or report["timing"].get("training_plan") != old.report["timing"]["training_plan"]
            ):
                raise ValueError("Candidate training plan changed between fidelities")
        artifacts = report.get("artifacts", {})
        for name in ["checkpoint", "validation_predictions", "provenance"]:
            if name not in artifacts:
                raise ValueError(f"invalid_artifacts: missing {name}")
        from ace.execution.runner import pruned_files

        pruned = pruned_files(report) if allow_pruned else ()
        for ref in artifacts.values():
            if ref["path"] in pruned:
                continue
            try:
                verify_ref(ref)
            except ProtocolError as error:
                raise ValueError("invalid_artifacts: " + str(error)) from error
        from ace.data.coreset import load_policy, validate_curriculum_report

        ref = self.document["data"]["selection"]["policy"]
        if artifacts.get("selection_policy") != ref:
            raise ValueError("Wrong task curriculum policy")
        policy, arrays = load_policy(verify_ref(ref))
        validate_curriculum_report(
            report["timing"],
            policy,
            arrays,
            fidelity,
            allow_resampling=coverage_check == "training_pool_verified",
        )
        raw = report["raw_metric"]
        self.metric.score(raw)
        return raw

    def validate_output(self, result, node, record):
        if result.get("status") != "VALID" or result.get("source_evaluation_id") != record.evaluation_id:
            raise ValueError("invalid_artifacts: final output source mismatch")
        for check in ["predictions_valid", "provenance_valid"]:
            if result.get(check) is not True:
                raise ValueError("invalid_artifacts: missing " + check)
        for name in ["checkpoint", "predictions", "code", "config", "environment", "provenance"]:
            try:
                verify_ref(result["artifacts"][name])
            except (KeyError, ProtocolError) as error:
                raise ValueError(f"invalid_artifacts: {name}") from error
        if result["artifacts"]["checkpoint"] != record.report["artifacts"]["checkpoint"]:
            raise ValueError("invalid_artifacts: output checkpoint differs from evaluated checkpoint")
        for name, ref in result["artifacts"].items():
            if name.startswith("prediction_"):
                try:
                    verify_ref(ref)
                except ProtocolError as error:
                    raise ValueError("invalid_artifacts: " + name) from error
