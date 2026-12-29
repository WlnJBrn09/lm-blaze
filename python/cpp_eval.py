"""Local C++ compilation and correctness runner for completion fixtures.

This is a local evaluator, not a security sandbox. It writes candidate source
and binaries in a temporary directory, compiles with `c++ -std=c++17`, and runs
with CPU-time, address-space and wall-clock limits. Do not run untrusted code
outside an environment that is already isolated from valuable data.

Each JSONL record has `prompt` and `completion` strings (a model generation may
replace `completion`). Optional fields:

- `preamble`: source prepended before `prompt + completion` (for includes).
- `reference`: alternative completion, selected with `--reference`.
- `tests`: list of correctness cases. Each case is either:
  * a string containing a C++ harness appended to the candidate source; or
  * an object with optional `source` (also appended), `input` (stdin),
    `expected_stdout` (exact stdout match), `expected_exit` (default 0),
    `timeout` (seconds, capped by `--run-timeout`) and `name`.

A case with no `source` runs the compiled candidate as a standalone program.
Records without `tests` are reported as skipped; the bundled C++ fixtures only
contain completion strings and no reference tests.
"""

import argparse
import json
import math
import os
import resource
import signal
import subprocess
import tempfile
from pathlib import Path

MAX_OUTPUT = 2000


def _text(value, limit=MAX_OUTPUT):
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode(errors="replace")
    return value[:limit]


def _limits(cpu_seconds, memory_mb, fsize=1 << 20):
    def apply():
        cpu = max(1, int(math.ceil(cpu_seconds)))
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        if memory_mb:
            size = int(memory_mb) * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (size, size))
        resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


def _run(command, *, cwd, timeout, stdin=None, limits=None):
    """Run one child process with a wall-clock timeout and group kill."""
    try:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdin=None if stdin is None else subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            start_new_session=True,
            preexec_fn=limits,
        )
    except OSError as error:
        return {"returncode": None, "stdout": "", "stderr": str(error), "timeout": False,
                "error": str(error)}
    try:
        stdout, stderr = process.communicate(stdin, timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
    return {
        "returncode": process.returncode,
        "stdout": _text(stdout),
        "stderr": _text(stderr),
        "timeout": timed_out,
        "error": None,
    }


def source_for(record, completion=None, *, use_reference=False):
    """Combine preamble, prompt and a candidate completion into one source string."""
    if use_reference:
        if "reference" not in record:
            raise ValueError("record has no reference completion")
        continuation = record["reference"]
    elif completion is not None:
        continuation = completion
    else:
        continuation = record.get("completion", "")
    return record.get("preamble", "") + record["prompt"] + continuation


def compile_source(
    source,
    *,
    compiler="c++",
    workdir,
    name="candidate",
    timeout=10.0,
    flags=("-std=c++17", "-O2", "-pipe"),
):
    """Compile one C++ translation unit and return the executable path or an error."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    source_path = workdir / f"{name}.cpp"
    executable = workdir / name
    source_path.write_text(source)
    result = _run(
        [compiler, *flags, str(source_path), "-o", str(executable)],
        cwd=workdir,
        timeout=timeout,
        limits=_limits(timeout, 0, fsize=64 << 20),
    )
    ok = not result["timeout"] and not result["error"] and result["returncode"] == 0
    return {
        "ok": ok,
        "timeout": result["timeout"],
        "returncode": result["returncode"],
        "stderr": result["stderr"],
        "executable": str(executable) if ok else None,
    }


def run_program(executable, *, workdir, timeout=2.0, stdin="", memory_mb=512):
    """Execute one compiled binary with resource limits and capture its output."""
    result = _run(
        [str(executable)],
        cwd=workdir,
        timeout=timeout,
        stdin=stdin,
        limits=_limits(timeout, memory_mb),
    )
    result["status"] = (
        "timeout"
        if result["timeout"]
        else "error"
        if result["error"] or result["returncode"] is None
        else "finished"
    )
    return result


def _check_run(run, case):
    expected_exit = int(case.get("expected_exit", 0))
    expected_stdout = case.get("expected_stdout")
    if run["status"] == "timeout":
        return "timeout"
    if run["status"] == "error":
        return "error"
    if run["returncode"] != expected_exit:
        return "fail"
    if expected_stdout is not None and run["stdout"] != expected_stdout:
        return "fail"
    return "pass"


def _compile_error(name, compile_result):
    return {
        "name": name,
        "status": "compile_error",
        "stdout": "",
        "stderr": compile_result["stderr"],
        "returncode": compile_result["returncode"],
        "timeout": compile_result["timeout"],
    }


def evaluate_record(
    record,
    completion=None,
    *,
    use_reference=False,
    compiler="c++",
    compile_timeout=10.0,
    run_timeout=2.0,
    memory_mb=512,
):
    """Compile and test one record, returning a JSON-serializable result."""
    tests = record.get("tests") or []
    summary = {
        "domain": record.get("domain"),
        "status": "skipped",
        "reason": "no tests",
        "compile": None,
        "tests": [],
        "passed": 0,
        "failed": 0,
        "total": len(tests),
    }
    if not tests:
        return summary
    base = source_for(record, completion, use_reference=use_reference)
    with tempfile.TemporaryDirectory(prefix="blaze-cpp-", dir="/tmp") as tmp:
        root = Path(tmp)
        compiled_program = None
        program_failure = None
        for index, case in enumerate(tests):
            if isinstance(case, str):
                case = {"source": case}
            if not isinstance(case, dict):
                raise ValueError("each test must be a source string or an object")
            name = case.get("name", f"test{index}")
            if "source" in case:
                compile_result = compile_source(
                    base + "\n" + case["source"],
                    compiler=compiler,
                    workdir=root,
                    name=f"test{index}",
                    timeout=compile_timeout,
                )
                if not compile_result["ok"]:
                    if summary["compile"] is None:
                        summary["compile"] = compile_result
                    summary["tests"].append(_compile_error(name, compile_result))
                    summary["failed"] += 1
                    continue
                if summary["compile"] is None:
                    summary["compile"] = compile_result
                executable = compile_result["executable"]
            else:
                if program_failure is not None:
                    summary["compile"] = summary["compile"] or program_failure
                    summary["tests"].append(_compile_error(name, program_failure))
                    summary["failed"] += 1
                    continue
                if compiled_program is None:
                    program_compile = compile_source(
                        base,
                        compiler=compiler,
                        workdir=root,
                        name="program",
                        timeout=compile_timeout,
                    )
                    if not program_compile["ok"]:
                        program_failure = program_compile
                        summary["compile"] = program_compile
                        summary["tests"].append(_compile_error(name, program_compile))
                        summary["failed"] += 1
                        continue
                    compiled_program = program_compile["executable"]
                executable = compiled_program
            timeout = min(float(case.get("timeout", run_timeout)), float(run_timeout))
            run = run_program(
                executable,
                workdir=root,
                timeout=timeout,
                stdin=case.get("input", ""),
                memory_mb=memory_mb,
            )
            status = _check_run(run, case)
            summary["tests"].append(
                {
                    "name": name,
                    "status": status,
                    "returncode": run["returncode"],
                    "stdout": run["stdout"],
                    "stderr": run["stderr"],
                    "timeout": run["timeout"],
                }
            )
            if status == "pass":
                summary["passed"] += 1
            else:
                summary["failed"] += 1
        statuses = [item["status"] for item in summary["tests"]]
        if statuses and all(status == "pass" for status in statuses):
            summary["status"] = "pass"
        elif statuses and all(status == "compile_error" for status in statuses):
            summary["status"] = "compile_error"
        elif statuses and all(status == "timeout" for status in statuses):
            summary["status"] = "timeout"
        else:
            summary["status"] = "fail"
        return summary


def load_generations(path):
    """Load JSONL generations as a list of completion strings."""
    values = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"generation line {number}: {error}") from error
        if isinstance(item, str):
            values.append(item)
        elif isinstance(item, dict) and isinstance(item.get("completion"), str):
            values.append(item["completion"])
        else:
            raise ValueError("each generation must be a string or object with completion")
    return values


def evaluate_dataset(
    path,
    *,
    generations=None,
    use_reference=False,
    compiler="c++",
    compile_timeout=10.0,
    run_timeout=2.0,
    memory_mb=512,
):
    """Evaluate every JSONL record and return per-record results plus totals."""
    records = []
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"data line {number}: {error}") from error
        records.append(record)
    if generations is not None and len(generations) != len(records):
        raise ValueError("generation count must match record count")
    results = []
    totals = {"pass": 0, "fail": 0, "compile_error": 0, "timeout": 0, "skipped": 0, "error": 0}
    for index, record in enumerate(records):
        completion = None if generations is None else generations[index]
        try:
            result = evaluate_record(
                record,
                completion,
                use_reference=use_reference,
                compiler=compiler,
                compile_timeout=compile_timeout,
                run_timeout=run_timeout,
                memory_mb=memory_mb,
            )
        except (KeyError, ValueError) as error:
            result = {
                "domain": record.get("domain"),
                "status": "error",
                "reason": str(error),
                "compile": None,
                "tests": [],
                "passed": 0,
                "failed": 0,
                "total": 0,
            }
        result["index"] = index
        result["id"] = record.get("id", f"record-{index}")
        totals[result["status"]] = totals.get(result["status"], 0) + 1
        results.append(result)
    evaluated = len(results) - totals["skipped"]
    return {
        "records": results,
        "totals": totals,
        "evaluated": evaluated,
        "passed_tests": sum(item["passed"] for item in results),
        "failed_tests": sum(item["failed"] for item in results),
        "total_tests": sum(item["total"] for item in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--generations", type=Path, help="JSONL completions aligned with data")
    parser.add_argument("--reference", action="store_true", help="use each record's reference")
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--compile-timeout", type=float, default=10.0)
    parser.add_argument("--run-timeout", type=float, default=2.0)
    parser.add_argument("--memory-mb", type=int, default=512)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.generations and args.reference:
        parser.error("choose --generations or --reference, not both")
    if min(args.compile_timeout, args.run_timeout) <= 0 or args.memory_mb < 0:
        parser.error("timeouts must be positive and memory nonnegative")
    generations = load_generations(args.generations) if args.generations else None
    summary = evaluate_dataset(
        args.data,
        generations=generations,
        use_reference=args.reference,
        compiler=args.compiler,
        compile_timeout=args.compile_timeout,
        run_timeout=args.run_timeout,
        memory_mb=args.memory_mb,
    )
    text = json.dumps(summary, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
