"""Run ACE: one run per chosen task, one after another.

Settings come from the command line, then the environment, then .env, then the
defaults. The API key, API address and model have no default: set them in .env
(see README.md).
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
from ace.config import CORESET, HOURS, L_SHARE, TASKS, checked, seconds

FILE_KEYS = ("ACE_MODEL", "ACE_TASK_ROOT", "ACE_OUTPUT_ROOT")


def env_file_settings(path):
    found = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            key = key.strip().removeprefix("export ").strip()
            if sep and key in FILE_KEYS:
                found[key] = value.strip().strip("\"'")
    return found


def chosen(names):
    return TASKS if "all" in names else tuple((t for t in TASKS if t in names))


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "tasks",
        nargs="+",
        choices=(*TASKS, "all"),
        metavar="TASK",
        help="all, or one or more of: " + ", ".join(TASKS),
    )
    parser.add_argument(
        "--hours", type=float, default=HOURS, help=f"Search budget per task (default {HOURS:g})"
    )
    parser.add_argument(
        "--lf",
        type=float,
        default=L_SHARE,
        help=f"Share of the budget for low fidelity; full fidelity gets the rest (default {L_SHARE:g})",
    )
    parser.add_argument(
        "--coreset",
        type=float,
        default=CORESET,
        help=f"Fraction of training cases in the low-fidelity curriculum (default {CORESET:g})",
    )
    parser.add_argument("--gpu", help="One GPU index or UUID; default: $CUDA_VISIBLE_DEVICES")
    parser.add_argument("--model", help="Required here, in $ACE_MODEL or in .env; there is no default")
    parser.add_argument("--output-root", type=Path, help="Default: $ACE_OUTPUT_ROOT, then .env, then ./runs")
    parser.add_argument(
        "--task-root",
        type=Path,
        help="Prepared task bundle with data/ and benchmark/. Default: $ACE_TASK_ROOT, then .env, then ../task",
    )
    args = parser.parse_args(argv)
    try:
        checked(args.hours, args.lf, args.coreset)
    except ValueError as error:
        parser.error(str(error))
    if args.gpu is not None and (not args.gpu.strip() or "," in args.gpu):
        parser.error("--gpu must identify exactly one GPU")
    from_file = env_file_settings(Path(os.environ.get("ACE_ENV_FILE", str(ROOT / ".env"))))

    def setting(flag, key, default):
        return flag if flag is not None else os.environ.get(key) or from_file.get(key) or default

    model = setting(args.model, "ACE_MODEL", None)
    if not model:
        parser.error("No model is set. Put ACE_MODEL in .env or pass --model")
    output_root = Path(setting(args.output_root, "ACE_OUTPUT_ROOT", ROOT / "runs")).expanduser().resolve()
    task_root = Path(setting(args.task_root, "ACE_TASK_ROOT", ROOT.parent / "task")).expanduser().resolve()
    tasks = chosen(args.tasks)
    batch = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    data_root = task_root / "data"
    if output_root == data_root.resolve() or data_root.resolve() in output_root.parents:
        parser.error("--output-root must be outside task data")
    plan = [
        dict(
            task=task,
            output=str(output_root / f"{batch}-{task}-{args.hours:g}h-lf{args.lf:g}-cs{args.coreset:g}"),
        )
        for task in tasks
    ]
    print(
        json.dumps(
            dict(
                settings=dict(hours=args.hours, lf=args.lf, coreset=args.coreset, model=model),
                task_root=str(task_root),
                cuda_visible_devices=args.gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "CUDA default"),
                runs=plan,
            ),
            indent=2,
        ),
        flush=True,
    )
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ.update(
        PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1", ACE_BENCH_ROOT=str(task_root / "benchmark")
    )
    from ace.generation.llm import load_credentials

    load_credentials()
    from ace.generation.llm import api_settings

    api = api_settings()
    missing = [
        name
        for name, value in (("ACE_API_KEY", api["key"]), ("ACE_API_BASE_URL", api["base_url"]))
        if not value
    ]
    if missing:
        parser.error("Set " + " and ".join(missing) + " in .env (see README.md)")
    from ace.run import run_one

    failed = []
    for run in plan:
        print("Running: " + run["task"] + " -> " + run["output"], flush=True)
        try:
            run_one(
                SimpleNamespace(
                    task=run["task"],
                    output=Path(run["output"]),
                    seconds=seconds(args.hours),
                    lf=args.lf,
                    coreset=args.coreset,
                    model=model,
                    data_root=data_root,
                    penalty=0.2,
                    eda_max_cases=64,
                )
            )
        except KeyboardInterrupt:
            return 130
        except Exception:
            traceback.print_exc()
            failed.append(dict(task=run["task"], output=run["output"]))
    if failed:
        print(json.dumps({"failed_runs": failed}), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
