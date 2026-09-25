#!/usr/bin/env python3
"""V1.2-C/D final completion validation + practical completion lock runner.

A thin orchestration layer over ``src/pipeline_v12d.py``. It performs no
experiment, no training, no inference, no measurement, and no TEST access:
validation is read-only over the frozen repository, and the full applicable
test suite is the only external gate consumed here.

Modes:
  verify    read-only integrity/readiness verification (writes NOTHING)
  execute   requires ``--authorized-commit <sha>`` + ``--allow-governed-execution``;
            persists results/v12d/v12d_pytest_run.json,
            results/v12d/v12d_validation_report.json and
            results/v12d/v12d_completion_lock.json deterministically
            (idempotent resume; a conflicting existing completion lock fails
            closed unless ``--force``).

Full-suite gate: ``--run-suite`` executes the full applicable test suite
(``.venv/bin/python -m pytest``) and records its outcome before any lock is
generated; alternatively ``--pytest-summary <file>`` consumes a previously
recorded green run.

Authorization: ``--authorized-commit`` must equal HEAD == origin/main, and
``src/pipeline_v12d.py`` must byte-match the reviewed V1.2-C/D implementation
commit.

Run with the repo virtualenv:
    .venv/bin/python scripts/run_v12d.py verify --authorized-commit <sha>
    .venv/bin/python scripts/run_v12d.py execute --authorized-commit <sha> \
        --allow-governed-execution --run-suite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.pipeline_v12d as v12d

STAGE = "V1.2-D"
PIPELINE_RELATIVE_PATH = "src/pipeline_v12d.py"
DEFAULT_SUITE_COMMAND = [str(REPO_ROOT / ".venv" / "bin" / "python"), "-m", "pytest"]
ALLOWED_AUTHORIZED_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
VERIFY_MARKER = "V12D_READINESS_REPORT"

_A_COUNTER = re.compile(r"(\d[\d,]*)\s+(\w+)")


def parse_pytest_tail(stdout: str, exit_code: int) -> dict[str, Any]:
    passed = 0
    failed = 0
    skipped = 0
    for raw_count, kind in _A_COUNTER.findall(stdout):
        count = int(raw_count.replace(",", ""))
        if kind in ("passed", "xfailed"):
            passed += count
        elif kind in ("failed", "error"):
            failed += count
        elif kind in ("skipped", "xpassed"):
            skipped += count
    duration_match = re.search(r"in\s+([\d.]+)s", stdout)
    if exit_code != 0 and (passed + failed) == 0:
        failed = 1
    return {
        "exit_code": int(exit_code),
        "tests_total": int(passed + failed + skipped),
        "tests_passed": int(passed),
        "tests_failed": int(failed),
        "tests_skipped": int(skipped),
        "duration_seconds": float(duration_match.group(1)) if duration_match else 0.0,
    }


def run_full_suite(command: list[str] = DEFAULT_SUITE_COMMAND) -> dict[str, Any]:
    completed = subprocess.run(
        command, cwd=str(REPO_ROOT), capture_output=True, text=True, check=False
    )
    summary = parse_pytest_tail(completed.stdout + completed.stderr, completed.returncode)
    summary["full_suite_command"] = " ".join(command)
    summary["recorded_at_utc"] = datetime.now(timezone.utc).isoformat()
    return summary


def head_and_origin() -> tuple[str, str]:
    head = v12d.current_head(REPO_ROOT)
    origin = subprocess.run(
        ["git", "rev-parse", "origin/main"], cwd=str(REPO_ROOT),
        capture_output=True, text=True, check=False,
    ).stdout.strip()
    return head, origin


def print_readiness() -> dict[str, Any]:
    head, origin = head_and_origin()
    report = {
        "marker": VERIFY_MARKER,
        "stage": STAGE,
        "status": "READY" if (head == origin == v12d.EXPECTED_HEAD) else "NOT_READY",
        "head": head,
        "origin_main": origin,
        "expected_head": v12d.EXPECTED_HEAD,
        "pipeline_sha256": hashlib.sha256(
            (REPO_ROOT / PIPELINE_RELATIVE_PATH).read_bytes()
        ).hexdigest(),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if report["status"] != "READY":
        raise SystemExit(2)
    return report


def load_given_summary(path: Path) -> dict[str, Any]:
    if not path.exists():
        print(f"error: pytest summary file absent: {path}")
        raise SystemExit(2)
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(summary, dict) or "exit_code" not in summary:
        print("error: pytest summary is malformed.")
        raise SystemExit(2)
    return summary


def persist_or_resume(summary: Mapping[str, Any], force: bool) -> dict[str, Any]:
    directory = (REPO_ROOT / "results" / "v12d")
    lock_path = directory / v12d.COMPLETION_LOCK_NAME
    if lock_path.exists():
        stashed = json.loads(lock_path.read_text(encoding="utf-8"))
        if stashed.get("status") == "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED" and \
                v12d.verify_completion_lock(stashed)["passed"] and not force:
            print(f"error: existing valid completion lock at {lock_path}; "
                  "refusing to overwrite (use --force to regenerate).")
            raise SystemExit(2)
    return v12d.run_v12d(root=REPO_ROOT, pytest_summary=dict(summary))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="V1.2-C/D completion validation runner")
    parser.add_argument("mode", choices=("verify", "execute"))
    parser.add_argument("--authorized-commit", required=True,
                        help="full 40-hex SHA that must equal HEAD == origin/main")
    parser.add_argument("--allow-governed-execution", action="store_true",
                        help="required for the execute mode")
    parser.add_argument("--run-suite", action="store_true",
                        help="run the full applicable test suite and record its summary")
    parser.add_argument("--pytest-summary", type=Path, default=None,
                        help="consume a recorded pytest summary JSON instead of running the suite")
    parser.add_argument("--force", action="store_true",
                        help="regenerate an existing completion lock")
    args = parser.parse_args(argv)

    if not ALLOWED_AUTHORIZED_COMMIT_RE.match(args.authorized_commit):
        print("error: --authorized-commit must be a 40-hex SHA.")
        return 2
    head, origin = head_and_origin()
    if head != args.authorized_commit or origin != args.authorized_commit:
        print(f"error: authorized-commit {args.authorized_commit} != HEAD {head} / origin/main {origin}.")
        return 2

    if args.mode == "verify":
        print_readiness()
        return 0

    if not args.allow_governed_execution:
        print("error: execute mode requires --allow-governed-execution.")
        return 2
    if args.run_suite and args.pytest_summary is not None:
        print("error: --run-suite and --pytest-summary are mutually exclusive.")
        return 2
    if not args.run_suite and args.pytest_summary is None:
        print("error: execute requires --run-suite or --pytest-summary <file>.")
        return 2

    if args.run_suite:
        print(f"[{STAGE}] running full applicable test suite ...")
        summary = run_full_suite()
        print(f"[{STAGE}] suite exit_code={summary['exit_code']} "
              f"({summary['tests_passed']} passed / {summary['tests_failed']} failed / "
              f"{summary['tests_skipped']} skipped in {summary['duration_seconds']:.1f}s)")
    else:
        summary = load_given_summary(Path(args.pytest_summary))

    if int(summary["exit_code"]) != 0 or int(summary["tests_failed"]) != 0:
        print(f"error: full-suite gate is red (exit_code={summary['exit_code']}, "
              f"failed={summary['tests_failed']}); no completion lock is generated.")
        return 1

    print_readiness()
    result = persist_or_resume(summary, args.force)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())