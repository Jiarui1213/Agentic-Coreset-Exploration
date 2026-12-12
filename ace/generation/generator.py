"""Candidate prompts, reference validation, and whole-program generation."""

from ace import ROOT

import json
import re
from pathlib import Path
import copy
import time
import os
import argparse
from ace.models import digest
from ace.protocol import file_ref, verify_ref
from ace.models import write_snapshot
from ace.config import generation_settings
from ace.execution.entry import ModuleCheckError, run_entry
from ace.models import Snapshot


def code_value(value):
    if isinstance(value, dict):
        keys = [k for k in ("code", "content", "source") if k in value]
        if len(keys) == 1 and set(value) == set(keys):
            return value[keys[0]]
    return value


def path_value(value):
    return value[2:] if isinstance(value, str) and value.startswith("./") else value


def file_map(value):
    if isinstance(value, list):
        result = {}
        for row in value:
            if not isinstance(row, dict):
                raise ValueError("Each files entry must supply a path and complete source")
            paths = [k for k in ("path", "filename", "name") if k in row]
            codes = [k for k in ("code", "content", "source") if k in row]
            if len(paths) != 1 or len(codes) != 1:
                raise ValueError("Each files entry needs one unambiguous path and source")
            name = path_value(row[paths[0]])
            if not isinstance(name, str) or name in result:
                raise ValueError("File paths must be distinct strings")
            result[name] = code_value(row[codes[0]])
        return result
    if isinstance(value, dict):
        result = {}
        for name, source in value.items():
            name = path_value(name)
            if name in result:
                raise ValueError("Duplicate normalized file path")
            result[name] = code_value(source)
        return result
    return value


def decode(text):
    if not isinstance(text, str):
        raise ValueError("Expected response text")
    try:
        value = json.loads(text)
    except ValueError:
        blocks = re.findall("```(?:json|python|py)?[ \\t]*\\n(.*?)\\n```", text, re.S)
        if len(blocks) != 1 or text.count("```") != 2:
            raise ValueError("Return one JSON object or one fenced response") from None
        value = json.loads(blocks[0])
    if not isinstance(value, dict):
        raise ValueError("Expected a response object")
    if "files" in value:
        value["files"] = file_map(value["files"])
    return value


GENERATION_POLICY = "ace-whole-program-v1"
PROMPTS = ROOT / "prompts/whole_program"


def context_identity(spec, assets):
    paths = [
        "ace/generation/generator.py",
        "ace/generation/feedback.py",
        "ace/execution/entry.py",
        "ace/execution/training.py",
        "prompts/memory_usage.txt",
        "prompts/agent_training_contract.txt",
        "ace/execution/evaluation.py",
    ]
    paths += [str(p.relative_to(ROOT)) for p in sorted(PROMPTS.glob("*.txt"))]
    return dict(
        protocol=digest(spec),
        assets=assets,
        policy=GENERATION_POLICY,
        implementation={p: file_ref(ROOT / p)["sha256"] for p in paths},
    )


def verify_ready(spec, snapshot, workspace):
    state = snapshot.method_config["generation"]
    if state.get("candidate_policy") != GENERATION_POLICY or set(snapshot.files) != {"solution.py"}:
        raise ValueError("Whole-program policy requires exactly solution.py")
    if state["source_sha256"] != digest(snapshot.files):
        raise ValueError("Candidate source changed")
    for ref in state["assets"].values():
        verify_ref(ref)
    if state["context"] != context_identity(spec, state["assets"]):
        raise ValueError("Candidate context changed")
    if state.get("preparation_failure"):
        saved = json.loads(verify_ref(state["failure_artifact"]).read_text())
        if saved != state["preparation_failure"]:
            raise ValueError("Candidate failure evidence changed")
    else:
        report = state["reports"]["main"]
        saved = json.loads(verify_ref(report["report_artifact"]).read_text())
        if (
            saved != {k: v for k, v in report.items() if k != "report_artifact"}
            or report["identity"] != digest(snapshot.files)
            or report["exit_code"] != 0
        ):
            raise ValueError("Whole-program smoke report changed or failed")
        verify_ref(report["log_artifact"])
        for ref in report.get("input_refs", {}).values():
            verify_ref(ref)
        obs = json.loads(verify_ref(report["observations_artifact"]).read_text())
        if state["plan"]["execution_contract"] != {"training_plan": obs["training_plan"]}:
            raise ValueError("Training plan differs from executed program")
    write_snapshot(snapshot.files, workspace)
    return dict(ready_for_L=not bool(state.get("preparation_failure")), policy=GENERATION_POLICY)


def check_references(settings, memory_rows, request, stage, value):
    if not settings.get("require_memory_citations") or stage not in ("idea", "improve", "debug"):
        return None
    allowed = {r.get("memory_id", r.get("id")) for r in memory_rows}
    memory = value.get("memory_usage", [] if not allowed else None)
    if memory is None and (not allowed):
        memory = []
    if not isinstance(memory, list) or (allowed and (not memory)):
        raise ValueError(
            "memory_usage must cite at least one provided lesson when memory is nonempty; otherwise return []"
        )
    used = set()
    for row in memory:
        if (
            not isinstance(row, dict)
            or row.get("memory_id") not in allowed
            or row["memory_id"] in used
            or (not isinstance(row.get("application"), str))
            or (not row["application"].strip())
        ):
            raise ValueError("Cite unique supplied memory IDs and explain a concrete application")
        used.add(row["memory_id"])
    draft = value.get("draft_reference_usage", [])
    if stage == "idea":
        ids = {r["node_id"] for r in request.get("draft_reference_nodes", [])}
        if not isinstance(draft, list):
            raise ValueError("draft_reference_usage must be a list")
        cited = set()
        for row in draft:
            if (
                not isinstance(row, dict)
                or type(row.get("node_id")) is not int
                or row["node_id"] not in ids
                or (row["node_id"] in cited)
                or (not isinstance(row.get("application"), str))
                or (not row["application"].strip())
            ):
                raise ValueError(
                    "Explain the use or limitation of each supplied Top-K reference using its exact node ID"
                )
            cited.add(row["node_id"])
        if cited != ids:
            raise ValueError("Address every supplied Top-K node in draft_reference_usage")
    else:
        draft = []
    return (memory, draft)


class Generator:

    def remaining(self):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Whole-program generation deadline reached")
        return remaining

    def knowledge(self, stage, paths, module=None):
        packet = self.store.build(stage, paths)
        self.navigation.attach_sources(packet)
        return packet

    def instructions(self):
        import ace.generation.research as online_research
        from ace.data.inspection import enabled, INSTRUCTIONS

        return online_research.INSTRUCTIONS + (
            "\n" + INSTRUCTIONS.replace(', "sample_ids":["training ID"]', "") if enabled(self.spec) else ""
        )

    def ask(self, stage, template, payload, knowledge):
        while True:
            value = self._ask_once(stage, template, payload, knowledge)
            if set(value) == {"read_training_history"}:
                arg = value["read_training_history"]
                if not isinstance(arg, dict) or type(arg.get("node_id")) is not int:
                    raise ValueError(
                        "read_training_history requires node_id and fidelity from supplied history"
                    )
                key = (arg["node_id"], arg.get("fidelity"))
                if key not in self.training_histories:
                    raise ValueError("Read only a supplied L/F training history")
                obs = self.training_histories[key]
                report = json.loads(verify_ref(obs["history_artifact"]).read_text())
                result = dict(
                    node_id=key[0],
                    fidelity=key[1],
                    status=obs.get("status"),
                    score=obs.get("score"),
                    epochs=report.get("timing", {}).get("epochs", []),
                )
                knowledge = dict(knowledge, training_history=result)
                self.history_reads.append(
                    dict(node_id=key[0], fidelity=key[1], artifact=obs["history_artifact"])
                )
                (self.folder / "training_history_reads.json").write_text(
                    json.dumps(self.history_reads, indent=2)
                )
                continue
            if len(value) != 1 or not set(value) <= self.navigation.tools:
                return value
            knowledge = self.navigation.respond(value, stage, knowledge, self.knowledge)
            (self.folder / "knowledge_requests.json").write_text(
                json.dumps(self.navigation.requests, indent=2)
            )

    def __init__(self, request, folder, query=None, main_runner=run_entry):
        from ace.generation.research import excluded_terms
        from ace.generation.research import OnlineStore, OnlineNavigation, enabled as online_enabled
        from ace.data.inspection import Inspector, enabled as inspection_enabled

        self.request = request
        self.spec = request["task_protocol"]
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.deadline = request["absolute_monotonic_deadline"]
        self.query = query
        self.settings = dict(generation_settings(True), **self.spec["generator"].get("generation", {}))
        if not online_enabled(self.spec):
            raise ValueError("Online research must be configured")
        self.store = OnlineStore(excluded_terms(self.spec["task"]))
        prior = (
            (request.get("parent") or {})
            .get("method_config", {})
            .get("generation", {})
            .get("knowledge_context", {})
        )
        inspector = (
            Inspector(self.spec, self.folder, self.deadline, prior.get("data_inspections", []))
            if inspection_enabled(self.spec)
            else None
        )
        self.navigation = OnlineNavigation(self.store, self.folder, self.deadline, inspector)
        if prior.get("online_state"):
            self.navigation.restore(prior["online_state"])
        self.memory = copy.deepcopy(request.get("retrieved_memory", []))
        for row in self.memory:
            if (
                not request.get("experience_run_id")
                or not request.get("protocol_id")
                or row.get("run_id") != request["experience_run_id"]
                or (row.get("protocol_id") != request["protocol_id"])
            ):
                raise ValueError("Experience must belong to this run and protocol")
        task = self.spec["task"]
        observations = task.get("data_observations")
        if (
            observations
            and json.loads(verify_ref(observations["artifact"]).read_text()) != observations["summary"]
        ):
            raise ValueError("Data observation summary differs from its artifact")
        from ace.generation.feedback import compact_context

        tree, feedback = compact_context(request.get("tree_summary", []), request.get("parent_feedback", {}))
        self.training_histories = {
            (node["node_id"], obs["fidelity"]): obs
            for node in tree
            for obs in node.get("observations", [])
            if obs.get("history_artifact")
        }
        self.history_reads = []
        self.base = dict(
            task_description=task["description"],
            allowed_resources=task.get("allowed_resources"),
            metric=self.spec.get("metric"),
            validation_source=task.get("validation_source"),
            setup_decision=task.get("setup_decision"),
            example_records=task.get("example_records"),
            data_observations=(observations or {}).get("summary"),
            environment=self.spec["resource"]["environment"],
            hardware=self.spec["resource"].get("hardware"),
            budget_context=request.get("budget_context", {}),
            parent_feedback=feedback,
            previous_ideas=tree,
            lessons=self.memory,
            active_fidelities=["L", "F"],
            evaluation_fidelity=request.get("fidelity", "L"),
            selection=task.get("selection_description", self.spec["data"].get("selection", {}).get("counts")),
            draft_reference_nodes=copy.deepcopy(request.get("draft_reference_nodes", [])),
        )
        if self.spec["data"].get("selection", {}).get("mode") == "task_curriculum":
            from ace.execution.runner import AGENT_CURRICULUM_CONTRACT

            self.base["selection"] = AGENT_CURRICULUM_CONTRACT
        self.calls = 0
        self.knowledge_delivery = []
        self.main_runner = main_runner
        self.repairs = []
        self.cap = self.settings.get("code_generation_max_tokens", 32768)
        self.last_response = None
        self.repair_context = False

    def _ask_once(self, stage, template, payload, knowledge):
        self.remaining()
        self.calls += 1
        response_repair = bool(payload.get("response_failure") and payload.get("previous_response"))
        self.repair_context = stage == "debug" or response_repair
        base = dict(self.base)
        if self.repair_context:
            for key in ("previous_ideas", "parent_feedback", "lessons", "draft_reference_nodes"):
                base.pop(key, None)
        if response_repair:
            prompt = "Repair the previous response using the supplied response_failure. Preserve the intended candidate and obey the output and runtime contracts. Do not redesign the method or perform unrelated research."
        else:
            prompt = (PROMPTS / template).read_text()
        prompt += (
            r"""

"""
            + (ROOT / "prompts/whole_program/output.txt").read_text()
        )
        prompt += (
            r"""

"""
            + (ROOT / "prompts/agent_training_contract.txt").read_text()
        )
        if self.settings.get("require_memory_citations") and (not self.repair_context):
            prompt += "\n" + (ROOT / "prompts/memory_usage.txt").read_text()
        prompt += "\n" + self.instructions()
        from ace.generation.assets import ASSET_REQUEST_SCHEMA

        prompt += r"""
PUBLIC WEIGHT REQUEST FORMAT
""" + json.dumps(
            ASSET_REQUEST_SCHEMA
        )
        prompt += r"""
TASK AND EXECUTION CONTEXT
""" + json.dumps(
            dict(base, remaining_seconds=self.remaining())
        )
        if self.training_histories and (not self.repair_context):
            prompt += '\nFull epoch histories remain in the supplied history_artifact files. When a curve is needed, return {"read_training_history":{"node_id":1,"fidelity":"L"}} using an actual supplied node/fidelity; then continue the task. No test results are available through this tool.'
        prompt += r"""
METHOD GUIDANCE
""" + json.dumps(
            knowledge
        )
        if self.navigation.consecutive_budget_denials:
            prompt += "\nUse only the allowed_tools in the current tool_budget. Do not repeat denied requests. If none remain, finish from supplied evidence and state limitations."
        prompt += r"""
CANDIDATE CONTEXT
""" + json.dumps(
            payload
        )
        folder = self.folder / f"call_{self.calls:02d}_{stage}"
        folder.mkdir()
        (folder / "prompt.txt").write_text(prompt)
        params = self.spec["generator"].get("parameters", {})
        settings = dict(
            model=self.spec["generator"].get("model"),
            temperature=params.get("temperature", 0.5),
            max_tokens=self.cap,
            output_token_ceiling=max(16384, self.cap),
            request_attempts=1,
            transport_attempts=3,
            request_deadline=self.deadline,
            timeout=min(self.remaining(), self.settings.get("api_call_timeout_s", 600)),
            usage_context=dict(stage=stage, call=self.calls, candidate_policy=GENERATION_POLICY),
        )
        settings["response_format"] = {"type": "json_object"}
        if settings["model"] == "deepseek/deepseek-v4.1-flash":
            settings.update(reasoning={"effort": self.settings.get("deepseek_reasoning_effort", "low")})
        (folder / "request_settings.json").write_text(json.dumps(settings, indent=2))
        delivery = dict(
            call=self.calls,
            stage=stage,
            response_received=False,
            cards=[
                {k: c[k] for k in ("path", "sha256", "kind") if k in c} for c in knowledge.get("cards", [])
            ],
            sources=[
                {
                    k: v[k]
                    for k in ("url", "artifact", "kind", "start_line", "end_line", "total_lines")
                    if k in v
                }
                for v in knowledge.get("source_texts", [])
            ],
            data_inspections=self.navigation.inspector.references() if self.navigation.inspector else [],
            baseline_eda=knowledge.get("shared_data_summary", {}).get("baseline_eda", {}).get("artifact"),
        )
        self.knowledge_delivery.append(delivery)
        self.last_response = None
        if self.query is None:
            import ace.generation.llm as llm_api

            os.environ["ACE_API_USAGE_PATH"] = str(self.folder / "api_usage.jsonl")
            text, *_ = llm_api.query(prompt, None, **settings)
        else:
            text = self.query(stage, payload, knowledge)
        self.last_response = text
        (folder / "response.txt").write_text(text)
        self.remaining()
        delivery["response_received"] = True
        self.navigation.mark_delivered(knowledge)
        (self.folder / "knowledge_delivery.json").write_text(json.dumps(self.knowledge_delivery, indent=2))
        value = json.loads(text)
        if not isinstance(value, dict):
            raise ValueError("Return one JSON object")
        return value

    def run(self):
        from ace.generation.assets import fetch_assets, validate_asset_requests

        operator = self.request["operator"]
        parent = self.request.get("parent")
        if operator not in ("DRAFT", "IMPROVE", "DEBUG"):
            raise ValueError("Unknown candidate operator")
        prior = (parent or {}).get("method_config", {}).get("generation", {})
        if operator != "DRAFT":
            if not parent:
                raise ValueError("Improve/Debug requires a parent")
            verify_ready(self.spec, Snapshot(**parent), self.folder / "parent_checked")
        stage = "idea" if operator == "DRAFT" else operator.lower()
        from ace.generation.feedback import repair_feedback

        payload = dict(
            operator=operator,
            parent_files=parent["files"] if parent else {},
            parent_idea=prior.get("idea"),
            failure=repair_feedback(self.request.get("failure_report")),
            available_assets=prior.get("assets", {}),
        )
        for attempt in range(3):
            try:
                knowledge = (
                    {"cards": []}
                    if operator == "DEBUG"
                    or (payload.get("response_failure") and payload.get("previous_response"))
                    else self.knowledge(stage, [])
                )
                value = self.ask(stage, operator.lower() + ".txt", payload, knowledge)
                files = value.get("files")
                if (
                    not isinstance(files, dict)
                    or set(files) != {"solution.py"}
                    or (not isinstance(files["solution.py"], str))
                    or (not files["solution.py"].strip())
                ):
                    raise ValueError("files must contain exactly one complete nonempty solution.py")
                if not isinstance(value.get("idea"), str) or not value["idea"].strip():
                    raise ValueError("Return an idea explaining Model, Data, Training and Evaluation")
                references = self.validate_references(stage, value)
                if operator == "DRAFT":
                    self.navigation.validate_idea_evidence(value)
                    self.navigation.focus_references(value["idea"])
                validate_asset_requests(value.get("assets", []))
                assets = copy.deepcopy(prior.get("assets", {}))
                assets.update(
                    fetch_assets(value.get("assets", []), self.folder / f"assets_{attempt}", self.deadline)
                )
                break
            except (ValueError, TypeError, KeyError, OSError) as error:
                if isinstance(error, TimeoutError) or attempt == 2:
                    raise
                truncated = type(error).__name__ == "APIOutputLimitError"
                if truncated:
                    ceiling = self.settings.get("implementation_retry_max_tokens", 65536)
                    if self.cap >= ceiling:
                        raise
                    self.cap = ceiling
                detail = dict(
                    category="output_limit" if truncated else "response",
                    stage=stage,
                    error_type=type(error).__name__,
                    detail=str(error)[-6000:],
                )
                self.repairs.append(detail)
                payload = dict(payload, response_failure=detail, previous_response=self.last_response)
                (self.folder / "repairs.json").write_text(json.dumps(self.repairs, indent=2))
        memory, draft = references or ([], [])
        state = dict(
            candidate_policy=GENERATION_POLICY,
            release=self.spec.get("system_version"),
            idea=dict(idea_id=self.folder.name, method=value["idea"], text=value["idea"]),
            plan=dict(execution_contract=None),
            assets=assets,
            context=context_identity(self.spec, assets),
            source_sha256=digest(files),
            reports={},
            proposal_change=dict(rationale=value.get("rationale", value["idea"])),
            memory_usage=memory,
            draft_reference_usage=draft,
            knowledge_delivery=self.knowledge_delivery,
            knowledge_requests=self.navigation.requests,
            knowledge_context=dict(
                online_state=self.navigation.export(),
                data_inspections=self.navigation.inspector.references() if self.navigation.inspector else [],
                sources=[
                    dict(url=v["url"], artifact=v["artifact"]) for v in self.navigation.sources.values()
                ],
            ),
        )
        try:
            compile(files["solution.py"], "solution.py", "exec")
            report = self.main_runner(
                self.spec, files, digest(files), self.folder / "entry_smoke", self.deadline, assets
            )
        except (ModuleCheckError, SyntaxError) as error:
            failure = dict(
                status="FAILED",
                failure_reason="whole-program entry: " + type(error).__name__,
                traceback=str(error)[-16000:],
            )
            path = self.folder / "entry_failure.json"
            path.write_text(json.dumps(failure, indent=2))
            state.update(preparation_failure=failure, failure_artifact=file_ref(path))
        else:
            path = self.folder / "entry_report.json"
            path.write_text(json.dumps(report, indent=2))
            report["report_artifact"] = file_ref(path)
            state["reports"]["main"] = report
            observations = json.loads(verify_ref(report["observations_artifact"]).read_text())
            state["plan"]["execution_contract"] = {"training_plan": observations["training_plan"]}
        snapshot = Snapshot(
            files,
            dict(interface="agent_owned_whole_program_v1", generation=state),
            (
                copy.deepcopy(parent["initialization"])
                if parent
                else dict(source="declared_in_code", seed=self.spec["fidelities"]["L"]["seed"])
            ),
        )
        verify_ready(self.spec, snapshot, self.folder / "candidate")
        (self.folder / "generation.json").write_text(
            json.dumps(
                dict(
                    state,
                    llm_calls=self.calls,
                    repairs=self.repairs,
                    smoke_is_search_evaluation=False,
                    execution_failure_is_search_visible=True,
                ),
                indent=2,
            )
        )
        return snapshot

    def validate_references(self, stage, value):
        if self.repair_context:
            return None
        return check_references(self.settings, self.memory, self.request, stage, value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    from ace.generation.llm import load_credentials

    load_credentials()
    if request.get("operation") == "execution_review":
        from ace.generation.feedback import review

        args.response.write_text(json.dumps(review(request, args.response.parent), indent=2) + "\n")
        return
    from dataclasses import asdict

    snapshot = Generator(request, args.response.parent).run()
    args.response.write_text(json.dumps(asdict(snapshot), indent=2) + "\n")


if __name__ == "__main__":
    main()
