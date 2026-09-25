"""V1.2-C/D practical completion validation pipeline unit tests.

All tests are fast and self-contained: they exercise the deterministic
validation logic over synthetic (temp-directory) fixtures and monkeypatched
expectations, and never write to ``results/`` or the real repo. A small set of
read-only checks against the real frozen checkpoint is gated on ``HEAD ==
5466d69...`` (the V1.2-D starting checkpoint) and is skipped after the stage
commit advances HEAD.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src.pipeline_v12d as v12d

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REAL_CAPABILITY = PROJECT_ROOT / "results" / "green_evaluation" / "energy_capability.json"


def _has_frozen_checkpoint() -> bool:
    return v12d.current_head() == v12d.EXPECTED_HEAD


# --------------------------------------------------------------------------- #
# canonical encoding + hashing
# --------------------------------------------------------------------------- #


def test_canonical_json_sorted_keys_and_determinism():
    a = {"z": 1, "a": {"q": [2, 1], "p": None}}
    b = {"a": {"p": None, "q": [2, 1]}, "z": 1}
    assert v12d.canonical_json(a) == v12d.canonical_json(b)
    raw = v12d.canonical_json(a)
    assert raw.startswith('{"a":{"p":null,"q":[2,1]},')
    assert raw.endswith('"z":1}')
    assert ", " not in raw
    assert "':'" not in raw


def test_sha256_of_canonical_known_vector():
    digest = v12d.sha256_of_canonical({"hello": "world"})
    assert re.fullmatch(r"[0-9a-f]{64}", digest)
    assert digest == v12d.sha256_of_canonical({"hello": "world"})


def test_sha256_file(tmp_path: Path):
    target = tmp_path / "payload.bin"
    raw = b"governed evidence bytes"
    target.write_bytes(raw)
    import hashlib
    assert v12d.sha256_file(target) == hashlib.sha256(raw).hexdigest()


# --------------------------------------------------------------------------- #
# HEAD guard
# --------------------------------------------------------------------------- #


def test_assert_expected_head_matches_current(monkeypatch):
    head = v12d.current_head()
    monkeypatch.setattr(v12d, "EXPECTED_HEAD_ORIGIN_MAIN", head)
    assert v12d.assert_expected_head(expected_head=head, expected_origin_main=None) == head


def test_assert_expected_head_rejects_wrong(monkeypatch):
    monkeypatch.setattr(v12d, "current_head", lambda root=None: "0" * 40)
    with pytest.raises(v12d.V12DHeadMismatchError):
        v12d.assert_expected_head("1" * 40, expected_origin_main=None)


# --------------------------------------------------------------------------- #
# terminology scans
# --------------------------------------------------------------------------- #


def test_scan_energy_claims_rejects_positive_claim():
    lines = ["The framework saves 30 Joules of energy per validation."]
    result = v12d.scan_energy_claims(lines)
    assert result["passed"] is False
    assert result["findings"][0]["line"] == 1


def test_scan_energy_claims_accepts_negation_heading_and_future_work(monkeypatch):
    lines = [
        "No Joules, Watts, or kWh are claimed as measured values.",
        "It forbids energy-saving claims.",
        "# Energy Savings In Future Work",
        "Olist external validation; energy measurement isFutureWorkFuture for a runtime.",
        "Future Work: energy-per-transaction estimates after valid measurement.",
    ]
    monkeypatch.setattr(v12d, "FUTURE_WORK_SPAN", (5, 5))
    result = v12d.scan_energy_claims(lines)
    assert result["passed"] is True, result["findings"]


def test_scan_multiobjective_rejects_positive_implementation_claim():
    lines = ["The constrained optimizer is an NSGA-II implementation."]
    assert v12d.scan_multiobjective(lines)["passed"] is False


def test_scan_multiobjective_accepts_negation_and_future_work():
    lines = [
        "NSGA-II and MOPSO were not implemented.",
        "True Pareto optimization is Future Work.",
        "Historical multi-objective requirements are superseded.",
    ]
    assert v12d.scan_multiobjective(lines)["passed"] is True


def test_scan_final_test_boundary_rejects_unqualified_access():
    lines = ["The winner was tuned on the final-test partition."]
    assert v12d.scan_final_test_boundary(lines)["passed"] is False


def test_scan_final_test_boundary_accepts_confirmatory_and_negative():
    lines = [
        "Locked final-test evaluation was confirmatory and was not used to tune the winner.",
        "Post-lock final-test performance is reported descriptively.",
    ]
    assert v12d.scan_final_test_boundary(lines)["passed"] is True


def test_scan_superiority_rejects_positive_and_accepts_negation():
    assert v12d.scan_superiority(["The hybrid is superior to all baselines."])["passed"] is False
    assert v12d.scan_superiority(["No empirical claim of superiority over centralized systems."])["passed"] is True


def test_scan_prd_includes_all_categories():
    result = v12d.scan_prd(["No energy claims.", "NSGA-II is Future Work."])
    for key in ("energy_claims", "multi_objective_as_implemented",
                "final_test_boundary", "superiority_claims"):
        assert key in result


# --------------------------------------------------------------------------- #
# semantic lock re-verification
# --------------------------------------------------------------------------- #


def test_semantic_reverify_passes():
    payload = {"stage": "V1.2-D", "status": "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED"}
    document = {"semantic_payload": payload,
                "semantic_result_lock_sha256": v12d.sha256_of_canonical(payload)}
    result = v12d._semantic_reverify(document, "lock")
    assert result["semantic_reverify"] is True
    assert result["recomputed"] == result["stored"]


def test_semantic_reverify_fails_on_corruption():
    payload = {"stage": "V1.2-D"}
    document = {"semantic_payload": payload,
                "semantic_result_lock_sha256": v12d.sha256_of_canonical({"stage": "V1.2-C"})}
    assert v12d._semantic_reverify(document, "lock")["semantic_reverify"] is False


# --------------------------------------------------------------------------- #
# evidence inventory
# --------------------------------------------------------------------------- #


def test_verify_inventory_passes(tmp_path: Path):
    inventory = []
    for index, (name, content) in enumerate([
        ("docs/a.md", b"alpha"),
        ("docs/b.md", b"beta"),
    ]):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        inventory.append((name, v12d.sha256_file(path), "evidence_document", False))
    result = v12d.verify_inventory(
        inventory=tuple(inventory), aggregate_files=(), root=tmp_path,
        aggregate_dir=tmp_path,
    )
    assert result["passed"] is True
    assert result["count"] == 2


def test_verify_inventory_rejects_hash_mismatch(tmp_path: Path):
    target = tmp_path / "lock.json"
    target.write_bytes(b"x")
    inventory = (("lock.json", "0" * 64, "result_lock", False),)
    result = v12d.verify_inventory(
        inventory=inventory, aggregate_files=(), root=tmp_path, aggregate_dir=tmp_path,
    )
    assert result["passed"] is False
    assert result["failures"][0]["relpath"] == "lock.json"


def test_verify_inventory_raises_on_missing(tmp_path: Path):
    inventory = (("docs/absent.json", "0" * 64, "result_lock", False),)
    with pytest.raises(v12d.V12DInventoryError):
        v12d.verify_inventory(
            inventory=inventory, aggregate_files=(), root=tmp_path, aggregate_dir=tmp_path,
        )


def test_verify_inventory_semantic_mismatch_fails(tmp_path: Path):
    payload = {"k": 1}
    lock = {"semantic_payload": payload,
            "semantic_result_lock_sha256": v12d.sha256_of_canonical({"k": 2})}
    target = tmp_path / "lock.json"
    target.write_text(json.dumps(lock), encoding="utf-8")
    inventory = (("lock.json", v12d.sha256_file(target), "result_lock", True),)
    result = v12d.verify_inventory(
        inventory=inventory, aggregate_files=(), root=tmp_path, aggregate_dir=tmp_path,
    )
    assert result["passed"] is False


# --------------------------------------------------------------------------- #
# hypothesis evidence mapping
# --------------------------------------------------------------------------- #


def _write_aggregate(aggregate_dir: Path, name: str, per_policy: dict) -> None:
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    document = {"experiment_id": name.replace(".json", ""), "per_policy": per_policy}
    (aggregate_dir / name).write_text(json.dumps(document), encoding="utf-8")


def test_hypothesis_evidence_cross_check_passes(tmp_path: Path):
    rates = {"validation_outcome": {"numerator": 13050, "denominator": 13050}}
    per_policy = {pol: {"rates": dict(rates)} for pol in v12d.GOVERNED_POLICIES}
    _write_aggregate(tmp_path, "E01.json", per_policy)
    (tmp_path / "results" / "v11e").mkdir(parents=True)
    (tmp_path / "results" / "v11e" / "v11e_experiment_result_lock.json").write_bytes(b"{}")
    evidence = {
        "H6": {"stages": ("V1.1-E",),
               "artifacts": ("results/v11e/v11e_experiment_result_lock.json", "E01.json")},
    }
    numeric = {
        "H6": {"aggregate": "E01.json", "metric": "validation_outcome",
               "per_policy": {"B0": {"numerator": 13050, "denominator": 13050},
                              "B1": {"numerator": 13050, "denominator": 13050},
                              "P": {"numerator": 13050, "denominator": 13050}}},
    }
    result = v12d.verify_hypothesis_evidence(
        evidence, numeric, aggregate_dir=tmp_path, root=tmp_path,
    )
    assert result["passed"] is True


def test_hypothesis_evidence_cross_check_fails_on_count_mismatch(tmp_path: Path):
    rates = {"validation_outcome": {"numerator": 400, "denominator": 13050}}
    _write_aggregate(tmp_path, "E01.json", {pol: {"rates": dict(rates)} for pol in v12d.GOVERNED_POLICIES})
    evidence = {"H6": {"stages": ("V1.1-E",), "artifacts": ("E01.json",)}}
    numeric = {"H6": {"aggregate": "E01.json", "metric": "validation_outcome",
                      "per_policy": {"B0": {"numerator": 13050, "denominator": 13050}}}}
    result = v12d.verify_hypothesis_evidence(
        evidence, numeric, aggregate_dir=tmp_path, root=tmp_path,
    )
    assert result["passed"] is False
    assert result["failures"][0]["hypothesis"] == "H6"


def test_hypothesis_evidence_missing_artifact_fails(tmp_path: Path):
    evidence = {"H1": {"stages": ("V0.6",), "artifacts": ("results/absent/lock.json",)}}
    result = v12d.verify_hypothesis_evidence(
        evidence, {}, aggregate_dir=tmp_path, root=tmp_path,
    )
    assert result["passed"] is False
    assert result["failures"][0]["missing"] == ["results/absent/lock.json"]


# --------------------------------------------------------------------------- #
# completion contract assessment
# --------------------------------------------------------------------------- #

_GREEN_PYTEST = {
    "exit_code": 0, "tests_total": 10, "tests_passed": 10,
    "tests_failed": 0, "tests_skipped": 0, "duration_seconds": 1.0,
}


def _monkeypatch_assessment(monkeypatch, root: Path) -> Path:
    monkeypatch.setattr(v12d, "assert_expected_head",
                        lambda *a, **k: v12d.EXPECTED_HEAD)
    monkeypatch.setattr(v12d, "load_config",
                        lambda *a, **k: {
                            "starting_checkpoint": {"head": v12d.EXPECTED_HEAD,
                                                    "head_origin_main": v12d.EXPECTED_HEAD_ORIGIN_MAIN},
                            "governed_document": {"prd_final_sha256": v12d.EXPECTED_PRD_SHA256,
                                                  "prd_before_v12d_corrections_sha256": v12d.EXPECTED_PRD_BR1_BEFORE_SHA256},
                        })
    monkeypatch.setattr(v12d, "verify_config_pins", lambda config: None)
    monkeypatch.setattr(v12d, "verify_inventory",
                        lambda *a, **k: {"passed": True, "count": 3, "items": [], "failures": []})
    monkeypatch.setattr(v12d, "verify_hypothesis_evidence",
                        lambda *a, **k: {"passed": True, "count": 11, "items": [], "failures": []})
    monkeypatch.setattr(v12d, "current_head", lambda root=None: v12d.EXPECTED_HEAD)
    (root / "docs").mkdir(parents=True, exist_ok=True)
    (root / "notebooks").mkdir(parents=True, exist_ok=True)
    (root / "notebooks" / "v11_blockchain_ai_evaluation.ipynb").write_bytes(b"{}")
    prd = (root / "docs" / "PhD_PRD.md")
    prd.write_text(
        "# PRD\n\n"
        "## Future Work\n"
        "Olist multi-objective direct-energy scalability Future Work.\n\n"
        "DataCo Smart Supply Chain (governed empirical dataset) is the dataset.\n\n"
        "No Joules are claimed. NSGA-II is Future Work. "
        "Locked final-test evaluation was confirmatory and was not used to tune the winner.\n",
        encoding="utf-8",
    )
    return prd


def test_assess_contract_items_all_pass(tmp_path: Path, monkeypatch):
    prd = _monkeypatch_assessment(monkeypatch, tmp_path)
    prd_sha = v12d.sha256_file(prd)
    result = v12d.assess_contract_items(
        root=tmp_path, prd_sha256=prd_sha, pytest_summary=_GREEN_PYTEST, config_path="unused",
        aggregate_dir=tmp_path,
    )
    assert result["passed"] is True
    assert result["overall_status"] == "PASS"
    for entry in result["contract_items"].values():
        assert entry.get("passed") is True, entry


def test_assess_contract_items_fails_on_red_pytest(tmp_path: Path, monkeypatch):
    prd = _monkeypatch_assessment(monkeypatch, tmp_path)
    prd_sha = v12d.sha256_file(prd)
    red = dict(_GREEN_PYTEST, exit_code=1, tests_failed=2)
    result = v12d.assess_contract_items(
        root=tmp_path, prd_sha256=prd_sha, pytest_summary=red, config_path="unused",
        aggregate_dir=tmp_path,
    )
    assert result["passed"] is False
    assert result["contract_items"]["8_full_applicable_test_suite_passes"]["passed"] is False


def test_assess_contract_items_missing_pytest_is_red(tmp_path: Path, monkeypatch):
    prd = _monkeypatch_assessment(monkeypatch, tmp_path)
    result = v12d.assess_contract_items(
        root=tmp_path, prd_sha256=v12d.sha256_file(prd), pytest_summary=None,
        config_path="unused", aggregate_dir=tmp_path,
    )
    assert result["passed"] is False


def test_assess_contract_items_raises_on_prd_mismatch(tmp_path: Path, monkeypatch):
    prd = _monkeypatch_assessment(monkeypatch, tmp_path)
    with pytest.raises(v12d.V12DPrdMismatchError):
        v12d.assess_contract_items(
            root=tmp_path, prd_sha256="0" * 64, pytest_summary=_GREEN_PYTEST,
            config_path="unused", aggregate_dir=tmp_path,
        )


def test_assess_contract_items_raises_on_inventory_failure(tmp_path: Path, monkeypatch):
    prd = _monkeypatch_assessment(monkeypatch, tmp_path)

    def _fail_inventory(*a, **k):
        return {"passed": False, "count": 0, "items": [], "failures": [{"relpath": "x"}]}

    monkeypatch.setattr(v12d, "verify_inventory", _fail_inventory)
    with pytest.raises(v12d.V12DInventoryError):
        v12d.assess_contract_items(
            root=tmp_path, prd_sha256=v12d.sha256_file(prd),
            pytest_summary=_GREEN_PYTEST, config_path="unused", aggregate_dir=tmp_path,
        )


def test_build_completion_lock_and_verify():
    payload = {"marker": v12d.MARKER, "kind": v12d.VALIDATION_KIND,
               "overall_status": "PASS", "head": v12d.EXPECTED_HEAD,
               "prd_sha256": v12d.EXPECTED_PRD_SHA256,
               "semantic_validation_sha256": "a" * 64,
               "passed": True,
               "contract_items": {
                   f"{index:02d}_item": {"passed": True}
                   for index in range(1, 10)
               }}
    lock = v12d.build_completion_lock(payload, _GREEN_PYTEST)
    assert lock["status"] == "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED"
    assert lock["contract_items_total"] == 9
    assert lock["contract_items_passed"] == 9
    assert lock["test_suite_gate"]["exit_code"] == 0
    verification = v12d.verify_completion_lock(lock)
    assert verification["passed"] is True
    assert verification["stored"] == lock["semantic_result_lock_sha256"]


def test_persist_v12d_writes_three_artifacts(tmp_path: Path):
    validation = {"passed": True, "overall_status": "PASS"}
    gate = {"exit_code": 0, "tests_total": 5, "tests_passed": 5,
            "tests_failed": 0, "tests_skipped": 0}
    lock = {"status": "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED",
            "test_suite_gate": gate,
            "semantic_result_lock_sha256": "b" * 64}
    pytest_summary = {"exit_code": 0, "tests_failed": 0, "tests_total": 5,
                      "tests_passed": 5, "tests_skipped": 0}
    result = v12d.persist_v12d(validation, lock, pytest_summary, v12d_dir=tmp_path)
    for name in (v12d.VALIDATION_REPORT_NAME, v12d.COMPLETION_LOCK_NAME,
                 v12d.PYTEST_SUMMARY_NAME):
        assert (tmp_path / name).exists(), name
    assert result["completion_lock_semantic_sha256"] == "b" * 64


def test_persist_v12d_refuses_failing_validation(tmp_path: Path):
    with pytest.raises(v12d.V12DValidationError):
        v12d.persist_v12d({"passed": False, "overall_status": "FAIL"},
                          {"status": "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED",
                           "test_suite_gate": {"exit_code": 0, "tests_failed": 0}},
                          {"exit_code": 0, "tests_failed": 0}, v12d_dir=tmp_path)


def test_persist_v12d_refuses_red_suite(tmp_path: Path):
    with pytest.raises(v12d.V12DPytestGateError):
        v12d.persist_v12d(
            {"passed": True, "overall_status": "PASS"},
            {"status": "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED",
             "test_suite_gate": {"exit_code": 1, "tests_failed": 1}},
            {"exit_code": 1, "tests_failed": 1}, v12d_dir=tmp_path,
        )


# --------------------------------------------------------------------------- #
# real frozen checkpoint (read-only; skipped after HEAD advances)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(not _has_frozen_checkpoint(),
                    reason="frozen V1.2-D starting checkpoint absent")
def test_real_prd_scans_pass():
    prd = (PROJECT_ROOT / "docs" / "PhD_PRD.md").read_text(encoding="utf-8").splitlines()
    assert v12d.sha256_file(PROJECT_ROOT / "docs" / "PhD_PRD.md") == v12d.EXPECTED_PRD_SHA256
    for name, scan in v12d.scan_prd(prd).items():
        assert scan["passed"] is True, f"{name}: {scan['findings']}"


@pytest.mark.skipif(not _has_frozen_checkpoint(),
                    reason="frozen V1.2-D starting checkpoint absent")
def test_real_inventory_and_hypotheses_pass():
    inventory = v12d.verify_inventory()
    assert inventory["passed"] is True, inventory["failures"][:3]
    hypotheses = v12d.verify_hypothesis_evidence()
    assert hypotheses["passed"] is True, hypotheses["failures"][:3]
    assert REAL_CAPABILITY.exists()