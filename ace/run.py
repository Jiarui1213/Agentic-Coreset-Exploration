"""Task preparation, search launch, and terminal ReX-MLE grading."""

from ace import ROOT

import json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
import argparse
from dataclasses import asdict

BENCH = Path(os.environ.get("ACE_BENCH_ROOT", str(ROOT.parent / "task/benchmark")))
TASKS = {
    "dentex": "dentex",
    "usenhance": "usenhance",
    "isles22": "isles22",
    "topcow-mra-cls": "topcow-track2-task3",
    "neurips-cellseg": "neurips-cellseg",
}


def instructions(public, hardware, seconds, steps=2000):
    import string

    generic = (BENCH / "environment/instructions.txt").read_text().replace("/home/", "")
    duration = f"{seconds // 3600}hrs {seconds % 3600 // 60}mins {seconds % 60}secs"
    notes = string.Template((ROOT / "prompts/run_notes.txt").read_text()).substitute(
        HARDWARE=hardware, TIME_LIMIT=duration, STEP_LIMIT=str(steps)
    )
    text = (
        generic
        + "\n"
        + notes
        + r"""
COMPETITION INSTRUCTIONS
------

"""
        + (public / "description.md").read_text()
    )
    if (public / "grade.py").exists():
        text += (
            r"""

GRADING SCRIPT
------

"""
            + (public / "grade.py").read_text()
        )
    return text


def stop_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def run_one(args):
    from ace.generation.llm import load_credentials
    from ace.execution.gpu import detect_hardware

    sys.path.insert(0, str(BENCH))
    from rexmle.registry import registry
    from rexmle.grade import grade_csv
    from grading_server_standalone import GradingServerManager

    hardware = detect_hardware()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    hardware_path = out / "hardware_profile.json"
    hardware_path.write_text(json.dumps(hardware, indent=2))
    challenge = registry.set_data_dir(args.data_root.resolve()).get_challenge(TASKS[args.task])
    public = challenge.public_dir
    if not public.exists() or not challenge.answers.exists():
        raise FileNotFoundError("Prepared public/private task data missing")
    workspace = out / "workspace"
    workspace.mkdir()
    for name in ("data", "submission", "logs", "code", "agent"):
        (workspace / name).mkdir()
    for item in public.iterdir():
        (workspace / "data" / item.name).symlink_to(item)
    for name in ("instructions.txt", "validate_submission.sh"):
        shutil.copy2(BENCH / "environment" / name, workspace / name)
    os.chmod(workspace / "validate_submission.sh", 493)
    text = instructions(public, hardware["selected_device"]["name"], args.seconds)
    (out / "official_instructions.txt").write_text(text)
    env = load_credentials(environ=os.environ.copy())
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(key, str(hardware["cpu_count"]))
    env.update(
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        SUBMISSION_DIR=str(workspace / "submission"),
        LOGS_DIR=str(workspace / "logs"),
        CODE_DIR=str(workspace / "code"),
        AGENT_DIR=str(workspace / "agent"),
        DATA_DIR=str(public),
        INSTRUCTIONS_FILE=str(workspace / "instructions.txt"),
        VALIDATION_SCRIPT=str(workspace / "validate_submission.sh"),
        WORKSPACE_DIR=str(workspace),
        TIME_LIMIT_SECS=str(args.seconds),
        STEP_LIMIT="2000",
        COMPETITION_ID=challenge.id,
    )
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH", ""))))
    command = [
        sys.executable,
        "-m",
        "ace.run",
        "prepare",
        "--public",
        str(public),
        "--instructions",
        str(out / "official_instructions.txt"),
        "--output",
        str(out / "ace"),
        "--task",
        args.task,
        "--seconds",
        str(args.seconds),
        "--model",
        args.model,
        "--penalty",
        str(args.penalty),
        "--eda-max-cases",
        str(getattr(args, "eda_max_cases", 64)),
        "--lf",
        str(args.lf),
        "--coreset",
        str(args.coreset),
        "--hardware-profile",
        str(hardware_path),
    ]
    status = dict(
        status="RUNNING",
        system_version="ace",
        task=args.task,
        budget_seconds=args.seconds,
        l_share=args.lf,
        coreset=args.coreset,
        model=args.model,
        started_at=time.time(),
        command=command,
        test_scoring="Official terminal grade only; not available to search",
    )
    server = GradingServerManager(challenge.id, challenge.private_dir)
    proc = None

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    previous = {sig: signal.signal(sig, interrupted) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        server.start()
        (workspace / ".grading_port").write_text(str(server.port))
        (out / "status.json").write_text(json.dumps(status, indent=2))
        with (out / "console.log").open("w") as log:
            proc = subprocess.Popen(
                command,
                cwd=workspace / "agent",
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            try:
                code = proc.wait(timeout=args.seconds + 180)
            except subprocess.TimeoutExpired:
                stop_group(proc)
                code = 124
        status["returncode"] = code
        from ace.execution.runner import selected_submission

        value, prediction, collection_source = selected_submission(out / "ace/search")
        status.update(result=value, submission_collection_source=collection_source)
        if prediction:
            shutil.copytree(prediction.parent, workspace / "submission", dirs_exist_ok=True)
        shutil.copytree(workspace / "submission", out / "submission")
        grade = grade_csv(out / "submission/submission.csv", challenge, submission_dir=out / "submission")
        (out / "test_grade.json").write_text(json.dumps(grade.to_dict(), indent=2))
        status.update(
            status=(
                "COMPLETED"
                if grade.valid_submission and (code == 0 or collection_source == "committed_submission")
                else "INVALID_SUBMISSION"
            ),
            test_metrics=grade.metrics,
        )
    except KeyboardInterrupt:
        status["status"] = "STOPPED"
        raise
    except Exception as error:
        status.update(status="FAILED", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        if proc is not None:
            stop_group(proc)
        server.stop()
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        status["finished_at"] = time.time()
        (out / "status.json").write_text(json.dumps(status, indent=2))
    if status["status"] != "COMPLETED":
        raise RuntimeError("Experiment did not produce a valid final submission; inspect status.json")


def prepare_task():
    started = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("--public", type=Path, required=True)
    p.add_argument("--instructions", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--model", required=True)
    p.add_argument("--penalty", type=float, default=0.2)
    from ace.config import L_SHARE, CORESET

    p.add_argument("--lf", type=float, default=L_SHARE)
    p.add_argument("--coreset", type=float, default=CORESET)
    p.add_argument(
        "--eda-max-cases",
        type=int,
        default=64,
        help="Initial EDA pixel-case cap; 0 removes the case-count cap",
    )
    p.add_argument("--hardware-profile", type=Path)
    a = p.parse_args()
    if not 0 <= a.penalty < 1:
        p.error("--penalty must be in [0,1)")
    if a.seconds <= 150:
        p.error("--seconds must exceed 150 to accommodate preparation and output")
    if a.eda_max_cases < 0:
        p.error("--eda-max-cases must be nonnegative")
    from ace.protocol import file_ref, Protocol
    from ace.models import digest
    from ace.execution.interface import ABI, INTERFACE_VERSION as VERSION, manifest
    from ace.data.setup import setup_agent
    from ace.execution.training import agent_schedule, agent_final_schedule
    from ace.config import configure
    from ace.config import generation_settings, environment
    from ace.execution.runner import run_bounded, AGENT_CURRICULUM_CONTRACT

    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    status = dict(
        status="PREPARING",
        started_at=time.time(),
        budget_seconds=a.seconds,
        l_share=a.lf,
        coreset=a.coreset,
        model=a.model,
        interface=VERSION,
        task=a.task,
    )

    def save():
        (out / "launch.json").write_text(json.dumps(status, indent=2))

    save()
    deadline = started + 0.6 * a.seconds
    try:
        from ace.execution.gpu import detect_hardware

        hardware = (
            json.loads(a.hardware_profile.read_text())
            if a.hardware_profile
            else detect_hardware(timeout=min(120.0, max(1.0, deadline - time.monotonic())))
        )
        if not a.hardware_profile:
            (out / "hardware_profile.json").write_text(json.dumps(hardware, indent=2))
        document = setup_agent(
            a.public, a.instructions.read_text(), out / "case_discovery", a.model, deadline
        )
        from ace.data.setup import prepare_validation as prepare_validation

        document = prepare_validation(
            a.public,
            a.instructions.read_text(),
            document,
            out / "case_discovery",
            out / "setup",
            a.model,
            deadline,
        )
        refs = {}
        for key, split in [("D", "train"), ("V", "validation")]:
            path = out / f"{key}.json"
            path.write_text(json.dumps(manifest(document[split], a.public)))
            refs[key] = file_ref(path)
        refs["F"] = refs["D"]
        from ace.data.inspection import configure_access

        preparation = dict(
            task=dict(
                description=a.instructions.read_text(),
                public_data_path=str(a.public),
                setup_ref=file_ref(out / "setup/setup.json"),
                interface=VERSION,
            ),
            data={"manifests": refs},
            resource={"hardware": hardware},
            generator={"generation": {"data_inspection": "on-demand-training-v1"}},
        )
        configure_access(preparation, out / "data_inspection", max_cases=a.eda_max_cases)
        path = out / "selection_request.json"
        path.write_text(
            json.dumps(
                dict(
                    spec=preparation,
                    output=str(out / "selection"),
                    model=a.model,
                    deadline=deadline,
                    coreset=a.coreset,
                )
            )
        )
        run_bounded(
            [sys.executable, "-m", "ace.data.coreset", "--request", str(path)],
            out / "selection.log",
            deadline,
        )
        policy = json.loads((out / "selection/selection_policy.json").read_text())
        selection = dict(
            mode="task_curriculum",
            version=policy["version"],
            policy=file_ref(out / "selection/selection_policy.json"),
            counts=policy["counts"],
        )
        selection_contract = AGENT_CURRICULUM_CONTRACT
        runner = ROOT / "ace/execution/evaluation.py"
        generator = ROOT / "ace/generation/generator.py"
        validator = out / "setup/validation.py"
        spec = dict(
            system_version="ace",
            task=dict(
                task_id=a.task,
                description=a.instructions.read_text(),
                allowed_resources="Follow the official benchmark instructions.",
                output_format=ABI + "\n" + selection_contract,
                interface=VERSION,
                public_data_path=str(a.public),
                test_count=len(document["test"]),
                setup_ref=file_ref(out / "setup/setup.json"),
                validation_ref=file_ref(validator),
                setup_decision={
                    k: document[k]
                    for k in ("rationale", "independent_unit", "metric_name", "metric_rationale")
                },
                example_records={k: document[k][:2] for k in ("train", "validation", "test")},
                validation_source=validator.read_text(),
                research_excluded_terms=[
                    a.task,
                    {
                        "dentex": "DENTEX",
                        "isles22": "ISLES",
                        "topcow-mra-cls": "TopCoW",
                        "neurips-cellseg": "NeurIPS 2022 Cell Segmentation",
                        "usenhance": "USenhance",
                    }[a.task],
                ],
            ),
            data=dict(
                independent_unit=document["independent_unit"],
                manifests=refs,
                selection=selection,
                split_audit=file_ref(out / "setup/split_audit.json"),
            ),
            metric=dict(
                name=document["metric_name"],
                evaluator_version="agent-frozen-validation-v1",
                evaluator_ref=file_ref(validator),
                transform=dict(direction=1, raw_bounds=None),
            ),
            fidelities={
                f: dict(
                    manifest_sha256=refs["F"]["sha256"] if f == "F" else None,
                    schedule=(
                        agent_final_schedule() if f == "F" else agent_schedule(efficient_validation=True)
                    ),
                    checkpoint_rule="best_validation" if f == "F" else "agent_declared",
                    seed=42,
                    runner_ref=file_ref(runner),
                    runner_command=[sys.executable, "-m", "ace.execution.evaluation"],
                    evaluator_version="agent-frozen-validation-v1",
                    initialization_rule="fresh_from_declared_source",
                )
                for f in ("L", "F")
            },
            resource=dict(
                gpu_count=1,
                gpu_memory_bytes=hardware["selected_device"]["total_memory_bytes"],
                ram_bytes=hardware["ram_bytes"],
                cpu_count=hardware["cpu_count"],
                hardware=hardware,
                environment=dict(
                    python=sys.version.split()[0],
                    packages={k: v for k, v in environment()["packages"].items() if v is not None},
                ),
            ),
            generator=dict(
                model=a.model,
                generation=generation_settings(True),
                experience_enabled=True,
                parameters=dict(temperature=0.5, max_tokens=16384),
                implementation_ref=file_ref(generator),
                command=[sys.executable, "-m", "ace.generation.generator"],
            ),
            run=dict(run_id=out.name, search_seed=42),
            implementation_refs=[
                file_ref(p)
                for folder in ("ace", "prompts")
                for p in sorted((ROOT / folder).rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts and (p.suffix != ".pyc")
            ],
        )
        cfg, spec = configure(spec, a.seconds, a.penalty, l_share=a.lf, coreset=a.coreset)
        configure_access(spec, out / "data_inspection", max_cases=a.eda_max_cases)
        spec["run"].update(
            config_hash=digest(asdict(cfg)),
            search_seed=cfg.search_seed,
            preparation_seconds=time.monotonic() - started,
        )
        Protocol(spec).validate(cfg)
        (out / "task_protocol.json").write_text(json.dumps(spec, indent=2))
        (out / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
        status.update(
            status="RUNNING_SEARCH",
            setup_counts={k: len(document[k]) for k in ("train", "validation", "test")},
        )
        save()
        run_bounded(
            [
                sys.executable,
                "-m",
                "ace.run",
                "search",
                "--config",
                str(out / "config.json"),
                "--protocol",
                str(out / "task_protocol.json"),
                "--output",
                str(out / "search"),
                "--started-monotonic",
                str(started),
            ],
            out / "search.log",
            started + a.seconds,
        )
        status["status"] = json.loads((out / "search/final_result.json").read_text())["status"]
    except Exception as exc:
        status.update(status="FAILED", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        status["elapsed_seconds"] = time.monotonic() - started
        save()


def run_search():
    task_started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--started-monotonic", type=float, help="Shared launch clock, including task preparation"
    )
    args = parser.parse_args()
    if args.started_monotonic is not None:
        if args.started_monotonic > task_started:
            raise ValueError("Launch clock is in the future")
        task_started = args.started_monotonic
    from ace.config import Config
    from ace.agent import Agent
    from ace.protocol import Protocol
    from ace.execution.runner import CommandGenerator, CommandEvaluator

    cfg = Config(**json.loads(args.config.read_text()))
    protocol = Protocol(json.loads(args.protocol.read_text()))
    if args.started_monotonic is None:
        task_started -= protocol.document.get("run", {}).get("preparation_seconds", 0.0)
    generator = CommandGenerator(protocol.document["generator"]["command"])
    evaluator = CommandEvaluator(protocol)
    controller = Agent(cfg, protocol, generator, evaluator, args.output, started=task_started)
    result = controller.run()
    print(json.dumps(result, indent=2))
    if result["status"] != "COMPLETED":
        raise SystemExit(1)


if __name__ == "__main__":
    command = sys.argv.pop(1) if len(sys.argv) > 1 else ""
    if command == "prepare":
        prepare_task()
    elif command == "search":
        run_search()
    else:
        raise SystemExit("Use python run.py TASK; internal commands: prepare, search")
