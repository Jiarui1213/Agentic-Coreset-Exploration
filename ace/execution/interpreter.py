"""Interpreter support for ACE."""

from ace import ROOT

import logging
import os
import queue
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing import Process, Queue
from pathlib import Path
import humanize
from dataclasses_json import DataClassJsonMixin

logger = logging.getLogger("ace_runtime")


@dataclass
class ExecutionResult(DataClassJsonMixin):
    term_out: list[str]
    exec_time: float
    exc_type: str | None
    exc_info: dict | None = None
    exc_stack: list[tuple] | None = None


def exception_summary(e, working_dir, exec_file_name, format_tb_ipython):
    if format_tb_ipython:
        import IPython.core.ultratb

        tb = IPython.core.ultratb.VerboseTB(tb_offset=1, color_scheme="NoColor")
        tb_str = str(tb.text(*sys.exc_info()))
    else:
        tb_lines = traceback.format_exception(e)
        tb_str = "".join(
            [l for l in tb_lines if "ace/execution/interpreter.py" not in l and "importlib" not in l]
        )
    tb_str = tb_str.replace(str(working_dir / exec_file_name), exec_file_name)
    exc_info = {}
    if hasattr(e, "args"):
        exc_info["args"] = [str(i) for i in e.args]
    for att in ["name", "msg", "obj"]:
        if hasattr(e, att):
            exc_info[att] = str(getattr(e, att))
    tb = traceback.extract_tb(e.__traceback__)
    exc_stack = [(t.filename, t.lineno, t.name, t.line) for t in tb]
    return (tb_str, e.__class__.__name__, exc_info, exc_stack)


class RedirectQueue:

    def __init__(self, queue):
        self.queue = queue

    def write(self, msg):
        self.queue.put(msg)

    def flush(self):
        pass


class Interpreter:

    def __init__(
        self,
        working_dir: Path | str,
        timeout: int = 3600,
        format_tb_ipython: bool = False,
        agent_file_name: str = "runfile.py",
    ):
        self.working_dir = Path(working_dir).resolve()
        assert self.working_dir.exists(), f"Working directory {self.working_dir} does not exist"
        self.timeout = timeout
        self.format_tb_ipython = format_tb_ipython
        self.agent_file_name = agent_file_name
        self.process: Process = None

    def child_proc_setup(self, result_outq: Queue) -> None:
        import shutup

        shutup.mute_warnings()
        os.chdir(str(self.working_dir))
        sys.path.insert(0, str(self.working_dir))
        if os.environ.get("ACE_CORESET_POLICY"):
            import importlib

            source_root = ROOT
            sys.path.insert(0, str(source_root))
            runtime = importlib.import_module("ace.data.coreset")
            if Path(runtime.__file__).resolve().parent != source_root / "ace" / "data":
                raise RuntimeError("Expected the controller-provided ace.data.coreset package")
        sys.stdout = sys.stderr = RedirectQueue(result_outq)

    def _run_session(self, code_inq: Queue, result_outq: Queue, event_outq: Queue) -> None:
        try:
            self.child_proc_setup(result_outq)
        except BaseException:
            event_outq.put(("state:setup_failed", traceback.format_exc()))
            return
        global_scope: dict = {
            "__name__": "__main__",
            "__file__": str(self.working_dir / self.agent_file_name),
            "__package__": None,
        }
        while True:
            code = code_inq.get()
            os.chdir(str(self.working_dir))
            with open(self.agent_file_name, "w") as f:
                f.write(code)
            event_outq.put(("state:ready",))
            try:
                exec(compile(code, self.agent_file_name, "exec"), global_scope)
            except BaseException as e:
                tb_str, e_cls_name, exc_info, exc_stack = exception_summary(
                    e, self.working_dir, self.agent_file_name, self.format_tb_ipython
                )
                result_outq.put(tb_str)
                if e_cls_name == "KeyboardInterrupt":
                    e_cls_name = "TimeoutError"
                event_outq.put(("state:finished", e_cls_name, exc_info, exc_stack))
            else:
                event_outq.put(("state:finished", None, None, None))
            os.remove(self.agent_file_name)
            result_outq.put("<|EOF|>")

    def create_process(self) -> None:
        self.code_inq, self.result_outq, self.event_outq = (Queue(), Queue(), Queue())
        self.process = Process(
            target=self._run_session, args=(self.code_inq, self.result_outq, self.event_outq)
        )
        self.process.start()

    def cleanup_session(self):
        if self.process is None:
            return
        self.process.terminate()
        self.process.join(timeout=2)
        if self.process.exitcode is None:
            logger.warning("Child process failed to terminate gracefully, killing it..")
            self.process.kill()
            self.process.join()
        self.process.close()
        self.process = None

    def run(self, code: str, reset_session=True) -> ExecutionResult:
        logger.info(f"REPL is executing code (reset_session={reset_session})")
        if reset_session:
            if self.process is not None:
                self.cleanup_session()
            self.create_process()
        else:
            assert self.process is not None
        assert self.process.is_alive()
        self.code_inq.put(code)
        output: list[str] = []
        output_finished = False

        def collect_output(timeout=0):
            nonlocal output_finished
            if output_finished:
                return
            try:
                message = self.result_outq.get(timeout=timeout)
            except queue.Empty:
                return
            if message == "<|EOF|>":
                output_finished = True
            else:
                output.append(message)

        try:
            ready_timeout = 120
            state = self.event_outq.get(timeout=ready_timeout)
        except queue.Empty:
            msg = "REPL child process failed to start execution"
            logger.critical(msg)
            queue_dump = ""
            while not self.result_outq.empty():
                queue_dump = self.result_outq.get()
                logger.error(f"REPL output queue dump: {queue_dump[:1000]}")
            self.cleanup_session()
            return ExecutionResult(
                term_out=[msg, queue_dump], exec_time=0, exc_type="RuntimeError", exc_info={}, exc_stack=[]
            )
        if state[0] == "state:setup_failed":
            logger.critical("REPL child process setup failed:\n%s", state[1])
            self.cleanup_session()
            return ExecutionResult(
                term_out=["REPL child process setup failed:\n" + state[1]],
                exec_time=0,
                exc_type="RuntimeError",
                exc_info={},
                exc_stack=[],
            )
        assert state[0] == "state:ready", state
        start_time = time.time()
        child_in_overtime = False
        while True:
            for _ in range(1000):
                previous_count = len(output)
                collect_output()
                if output_finished or len(output) == previous_count:
                    break
            try:
                state = self.event_outq.get(timeout=1)
                assert state[0] == "state:finished", state
                exec_time = time.time() - start_time
                break
            except queue.Empty:
                if not child_in_overtime and (not self.process.is_alive()):
                    msg = "REPL child process died unexpectedly"
                    logger.critical(msg)
                    queue_dump = ""
                    while not self.result_outq.empty():
                        queue_dump = self.result_outq.get()
                        logger.error(f"REPL output queue dump: {queue_dump[:1000]}")
                    self.cleanup_session()
                    return ExecutionResult(
                        term_out=[msg, queue_dump],
                        exec_time=0,
                        exc_type="RuntimeError",
                        exc_info={},
                        exc_stack=[],
                    )
                if self.timeout is None:
                    continue
                running_time = time.time() - start_time
                if running_time > self.timeout:
                    assert reset_session, "Timeout ocurred in interactive session"
                    os.kill(self.process.pid, signal.SIGINT)
                    child_in_overtime = True
                    if running_time > self.timeout + 60:
                        logger.warning("Child failed to terminate, killing it..")
                        self.cleanup_session()
                        state = (None, "TimeoutError", {}, [])
                        exec_time = self.timeout
                        break
        collection_deadline = time.monotonic() + 10
        while not output_finished and time.monotonic() < collection_deadline:
            collect_output(timeout=min(0.1, max(0, collection_deadline - time.monotonic())))
        if not output_finished:
            output.append("Interpreter output collection ended without EOF.\n")
            if state[1] is None:
                state = ("state:finished", "OutputCollectionError", {}, [])
        e_cls_name, exc_info, exc_stack = state[1:]
        if e_cls_name == "TimeoutError":
            output.append(
                f"TimeoutError: Execution exceeded the time limit of {humanize.naturaldelta(self.timeout)}"
            )
        else:
            output.append(
                f"Execution time: {humanize.naturaldelta(exec_time)} seconds (time limit is {humanize.naturaldelta(self.timeout)})."
            )
        return ExecutionResult(output, exec_time, e_cls_name, exc_info, exc_stack)
