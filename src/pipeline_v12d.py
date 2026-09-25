"""V1.2-C/D final repository/evidence validation and practical completion lock.

Implementing stages V1.2-C (final repository/evidence validation) and V1.2-D
(practical completion lock) of the PRD reconciliation. This module is a
deterministic, read-only validator over the frozen repository: it consumes the
amend+correction-stabilized ``docs/PhD_PRD.md`` (SHA-pinned), the registered
frozen evidence inventory (SHA-pinned files plus semantic re-verification of
modern locks), the H1-H11 hypothesis-to-evidence mapping (including the
V1.1-E aggregate cross-checks for clean-chain, tamper-detection, and
fault-isolation counts), and an externally recorded full-suite pytest result.

Governance guards (fail closed):

* HEAD guard: refuses to run from a commit other than the frozen V1.1-G
  checkpoint ``5466d69...`` unless ``expected_head`` is explicitly overridden.
* READ_ONLY: no experiment, no training (``AI_FIT_ALLOWED = FALSE``), no
  inference (``AI_INFERENCE_ALLOWED = FALSE``), no TEST access
  (``TEST_ACCESS = FORBIDDEN``), no measurement.
* PRD is SHA-pinned to the V1.2-BR1-corrected document; any divergence fails.
* ``PRACTICAL_PHD_IMPLEMENTATION_COMPLETE`` contract items 1-9 are each
  evaluated to PASS/FAIL; any FAIL raises ``V12DValidationError`` and the
  completion lock is never emitted.

Artifacts (canonical, JSON), generated ONLY by ``scripts/run_v12d.py`` execute:

* results/v12d/v12d_validation_report.json        (item-by-item validation)
* results/v12d/v12d_completion_lock.json          (semantic completion lock)
* results/v12d/v12d_pytest_run.json               (full-suite gate record)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

STAGE = "V1.2-D"
KIND = "V12D_FINAL_COMPLETION_LOCK"
MARKER = "V12D_VALIDATION_PAYLOAD"
VALIDATION_KIND = "V12D_FINAL_REPOSITORY_VALIDATION"

PROJECT_ROOT = Path(__file__).resolve().parent.parent

V12D_DIR = PROJECT_ROOT / "results" / "v12d"
VALIDATION_REPORT_NAME = "v12d_validation_report.json"
COMPLETION_LOCK_NAME = "v12d_completion_lock.json"
PYTEST_SUMMARY_NAME = "v12d_pytest_run.json"

PRD_PATH = PROJECT_ROOT / "docs" / "PhD_PRD.md"
CONFIG_PATH = PROJECT_ROOT / "config" / "completion_contract_v12d.yaml"

# --------------------------------------------------------------------------- #
# frozen pins (V1.2-D contract)
# --------------------------------------------------------------------------- #

EXPECTED_HEAD = "5466d69b94ed0d9b185a5ec6255f8697a17fd0c4"
EXPECTED_HEAD_ORIGIN_MAIN = "5466d69b94ed0d9b185a5ec6255f8697a17fd0c4"
EXPECTED_PRD_SHA256 = (
    "989bd468e2b30bf6f7eadca8be007c1c27b849c9fbb6db586493ae8dc21e5c5b"
)
EXPECTED_PRD_BR1_BEFORE_SHA256 = (
    "aba293d00af92e1ca8f9f90dbc427db7e74bd37445f348db05e4e54db9da589d"
)
ENERGY_MARKER = "DIRECT_ENERGY_UNAVAILABLE"

# Line span of the PRD "## Future Work" subsection; pinned to the corrected
# PRD SHA (line numbers are stable because the document itself is SHA-pinned).
FUTURE_WORK_SPAN = (98, 100)

FINAL_TEST_RE = re.compile(r"final[- ]test", re.IGNORECASE)
TUN_RE = re.compile(r"tun", re.IGNORECASE)


class V12DError(Exception):
    """Base error for the V1.2-C/D completion validation."""


class V12DHeadMismatchError(V12DError):
    """The repository HEAD differs from the frozen checkpoint."""


class V12DConfigError(V12DError):
    """The V1.2-D governance config is absent or inconsistent."""


class V12DPrdMismatchError(V12DError):
    """docs/PhD_PRD.md does not match the registered SHA-256."""


class V12DValidationError(V12DError):
    """At least one Practical Completion Contract item failed."""


class V12DInventoryError(V12DError):
    """A registered evidence artifact is absent or hash-mismatched."""


class V12DHypothesisError(V12DError):
    """A retained hypothesis does not map to frozen evidence."""


class V12DScanError(V12DError):
    """A terminology scan found a forbidden disposition in the PRD."""


class V12DPytestGateError(V12DError):
    """The recorded full-suite pytest result is not green."""


class V12DAccessError(V12DError):
    """Attempted Test/AI/measurement access, explicitly forbidden."""


# --------------------------------------------------------------------------- #
# canonical encoding + hashing
# --------------------------------------------------------------------------- #


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_of_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path: Path | str, description: str) -> dict[str, Any]:
    try:
        raw = Path(path).read_bytes().decode("utf-8")
    except FileNotFoundError as exc:
        raise V12DInventoryError(f"{description} artifact is absent: {Path(path).name}") from exc
    document = json.loads(raw)
    if not isinstance(document, dict):
        raise V12DInventoryError(f"{description} is not a JSON object.")
    return document


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    import yaml

    try:
        config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise V12DConfigError(f"V1.2-D governance config absent: {Path(path).name}") from exc
    if not isinstance(config, dict):
        raise V12DConfigError("V1.2-D governance config is not a mapping.")
    return config


# --------------------------------------------------------------------------- #
# HEAD guard
# --------------------------------------------------------------------------- #


def current_head(root: Path | str = PROJECT_ROOT) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise V12DHeadMismatchError("unable to resolve repository HEAD.")
    return completed.stdout.strip()


def assert_expected_head(
    expected_head: str | None = EXPECTED_HEAD,
    expected_origin_main: str | None = EXPECTED_HEAD_ORIGIN_MAIN,
    root: Path | str = PROJECT_ROOT,
) -> str:
    head = current_head(root)
    if expected_head is not None and head != expected_head:
        raise V12DHeadMismatchError(
            f"HEAD {head} != expected {expected_head}; refusal to run from "
            "a non-frozen checkpoint."
        )
    if expected_origin_main is not None:
        completed = subprocess.run(
            ["git", "rev-parse", "origin/main"],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0 and completed.stdout.strip() != expected_origin_main:
            raise V12DHeadMismatchError(
                f"origin/main {completed.stdout.strip()} != expected {expected_origin_main}."
            )
    return head


def verify_config_pins(config: Mapping[str, Any]) -> None:
    head = config.get("starting_checkpoint") or {}
    if head.get("head") != EXPECTED_HEAD or head.get("head_origin_main") != EXPECTED_HEAD_ORIGIN_MAIN:
        raise V12DConfigError("V1.2-D config starting checkpoint contradicts code pin.")
    doc = config.get("governed_document") or {}
    if doc.get("prd_final_sha256") != EXPECTED_PRD_SHA256:
        raise V12DConfigError("V1.2-D config PRD final SHA contradicts code pin.")
    if doc.get("prd_before_v12d_corrections_sha256") != EXPECTED_PRD_BR1_BEFORE_SHA256:
        raise V12DConfigError("V1.2-D config PRD pre-correction SHA contradicts code pin.")


# --------------------------------------------------------------------------- #
# frozen evidence inventory (V1.2-C item 7)
# --------------------------------------------------------------------------- #
# Each entry: (relative path, sha256, role, semantic_reverify)
# semantic_reverify=True requires the file to be a JSON object carrying both
# ``semantic_payload`` and ``semantic_result_lock_sha256`` whose canonical
# hash over ``semantic_payload`` re-computes to the recorded value.

INVENTORY: tuple[tuple[str, str, str, bool], ...] = (
    ("docs/PhD_PRD.md",
     "989bd468e2b30bf6f7eadca8be007c1c27b849c9fbb6db586493ae8dc21e5c5b",
     "governed_document", False),
    ("docs/data_dictionary.md",
     "1fee4976aa9decbd0366d7fff1a2eb8d42189972a170279aa093f42c7d3bf645",
     "evidence_document", False),
    ("docs/implementation_report.md",
     "6e525df0de3d2f2eedc3d299ba44c45e14dbeff66130e2dba4a919ed6e39b409",
     "evidence_document", False),
    ("docs/v06_feature_selection_report.md",
     "53a965c4e4f9ef777ef06c752657a80005081c3eb925c4e1b64e9399edf7ff3a",
     "evidence_document", False),
    ("docs/v07_green_evaluation_report.md",
     "4382eb520c2b1a7407005fcad0859607d4bc626ce7af168c1314b6b1caa945c4",
     "evidence_document", False),
    ("docs/v08_bpso_evaluation_report.md",
     "800c55a02c1608b078eeafda65d45681860a0d8de32c2a1ec36375498151cb12",
     "evidence_document", False),
    ("docs/v09_bgwo_evaluation_report.md",
     "7b501eec5c878c503fde5baefbee34555618b9efd9ae7b2dddf4065dd1acacfa",
     "evidence_document", False),
    ("docs/v10_hybrid_bpso_bgwo_protocol.md",
     "1ed07c5052903ca4813c05f13586ee3fa23de1a2603f304b04c651b4f7690af4",
     "evidence_document", False),
    ("docs/v10g_elite_transfer_ablation_results.md",
     "82d15aaa50b8613c80b3a292cfdd45a72e390eb45efc36295fc6afe5f06e1cf8",
     "evidence_document", False),
    ("docs/v11_blockchain_protocol.md",
     "5e450b5662556f2ffa8406bcb59a422acb45456286d054a25ab96e3bb11a44b4",
     "evidence_document", False),
    ("docs/v11d_governed_ai_risk_protocol.md",
     "0d8a8ccb68a61d7b1483a2d96e491d83807e5e8ed56c0597664a4135da8b8907",
     "evidence_document", False),
    ("docs/v11e_experiment_protocol.md",
     "e2e1cf976098f9cfbea5c693775447bf0936b057f3fd1da4c2672fa03ea969c1",
     "evidence_document", False),
    ("docs/v11f_green_evaluation_protocol.md",
     "8e20ac45291fe5568b5d1e10a3671faec71e3db4bb191c8a299ca446d68eaaa1",
     "evidence_document", False),
    ("docs/v11f_resource_efficiency_results.md",
     "8afcd5299b21eea2d09bc653bacfac1ca21f76884eb3ae29b4494cfbc7917fe4",
     "evidence_document", False),
    ("config/bpso.yaml",
     "a105022b6d6eb344b938396aa6f8ef62a3311f81f8a0b06538f3ec5ea1c0b0f6",
     "frozen_config", False),
    ("config/bgwo_v09.yaml",
     "6b2ccf82a9d5bc382916567dd1eac076ad5b5a4927048b5c97f7ef457a6d27b2",
     "frozen_config", False),
    ("config/hybrid_v10.yaml",
     "0ac491b50abeb60e65efc2295eb88c03b4c988a5182ff0e2e3ed729deb9367d8",
     "frozen_config", False),
    ("config/experiments_v11e.yaml",
     "f895115c201c55685615e5dba2feb88ce7b1ddd790812bf4696c31722fc21334",
     "frozen_config", False),
    ("config/resource_efficiency_v11f.yaml",
     "84f198556ce319a2775063e11960cd8cd5e5457b8fea14ac835b6f93040c71f3",
     "frozen_config", False),
    ("src/config.py",
     "45639b5b22feec306864125452a7cd917d0ea387fcf613abd48e02901913d722",
     "source", False),
    ("results/feature_selection/validation_lock.json",
     "71dc92b8a34db1bb3c2f55a69e56f43733544329128ec60c5cdbbce2445d1604",
     "result_lock", False),
    ("results/bpso/v08c_winner_lock.json",
     "789b109c2c48ed55f1c94a20153f39aa6b9c19e50cfcce5f1dc89b7d5a22fbe9",
     "result_lock", False),
    ("results/bpso/v08d_final_test_lock.json",
     "5f6654ef887d1628be4d8b7e64a556543d71fe1d33a7c9e7726bc0277f3da49d",
     "result_lock", False),
    ("results/bpso/v08e_e4_analysis/v08e_scientific_result_lock.json",
     "83b626b9ee8f65e99a1e88c18b2df16af7db9d9974e47e63f44498d863927bb4",
     "result_lock", False),
    ("results/bgwo/v09d/v09d_winner_lock.json",
     "0486aa87ea4843e3f2843fef91f36bf73446a97024cf51562f8412e42ae80825",
     "result_lock", False),
    ("results/bgwo/v09e/v09e_result_lock.json",
     "453af27f5d8af2510b09f5358948f3cfb76dc45dd9256973b800041699aa2e22",
     "result_lock", False),
    ("results/bgwo/v09f/v09f_result_lock.json",
     "1556baf8fa8a592c12d2711d5ce7772d76c98e68b5e720dcba3d25318209d143",
     "result_lock", False),
    ("results/hybrid/v10d/v10d_winner_lock.json",
     "1603cf0faff9027c2e5bcfb53345338317963d55ffc048afcfca5f974923bf79",
     "result_lock", False),
    ("results/hybrid/v10f/v10f_result_lock.json",
     "0e24e485b74489756725dc6da7ef5e197dd63951a667fa70761758cfa8997a8f",
     "result_lock", False),
    ("results/hybrid/v10g/v10g_result_lock.json",
     "8ac6ec7db5025530b68e052cdcf01328b3778a98b94710ff79ba527e0a05c812",
     "result_lock", True),
    ("results/blockchain/v11a/v11a_protocol_lock.json",
     "e915d0777c0a20722510182712691c5724060422f2a6fcf2fa3de7f29d4bb4d2",
     "result_lock", True),
    ("results/blockchain/v11d/v11d_ai_risk_result_lock.json",
     "2c44d6c2751f1a7d26c1aaff6716aba6c035d1c63349ad94a3188a6016a381cb",
     "result_lock", True),
    ("results/blockchain/v11e/v11e_experiment_result_lock.json",
     "dd3b926eb08206f505e739ed61c5f29a3e7f03a370e9afc1a077e0b260fd6e64",
     "result_lock", True),
    ("results/blockchain/v11f/v11f_result_lock.json",
     "3abe1a3b77ec11c2925c3bb72344506dd12d204b9c45119f3a2c23e33454d81f",
     "result_lock", True),
    ("results/blockchain/v11f/v11f5_validation.json",
     "f39cf0e477785ebcba256fd17e39819b6ad036745e067d0865e1ac45b8a3fa58",
     "validation_closure", False),
    ("results/blockchain/v11f/v11f_analysis_results.json",
     "eb4ce1c69d56385a0bddc606bed40ec4d9dcc049e77a172c612a0414f2357d3a",
     "analysis_result", False),
    ("results/green_evaluation/energy_capability.json",
     "6e9b4556993d719edd54bbc7ad866bf716ed868fcbf6760de525b6e68ae88f2c",
     "capability_marker", False),
    ("notebooks/v11_blockchain_ai_evaluation.ipynb",
     "7ac7df916f8f67f43dbadd0163860245468bc34c5607fe49f37a94af78b1caba",
     "thesis_synthesis", False),
)

# V1.1-E aggregate descriptive summaries (frozen H6-H10 evidence).
V11E_AGGREGATES: tuple[tuple[str, str], ...] = (
    ("E01.json", "d74b8b74a7c5b71d39cc983c43e063bcc93e42ce7090aaa2cffdaa811339b094"),
    ("E02.json", "742338baf621c9191a26e8196f871b7a202edb1f7a48144af85fa74cddf750fb"),
    ("E04.json", "88cd167acac331d8d647645eff84249b97025b61c4ca0769e093386d4c5d3e45"),
    ("E06.json", "5ff2cc7b153c853e9ac753f57bff48b0b7e42b42ed549338b3d54e286e658c5c"),
    ("E07.json", "3ed484e95438a0717da4d27c9370747cde1e6ff86700b84ed540afb10d2a19a1"),
    ("E08.json", "162c82219821d8aaa0b66eeb4d8b6c287f943bf4853152d9863a8458e8e7c082"),
    ("E09.json", "c34d97c098581884fb2f02ad64744f5173f2fa5d0e523b74e862d30d24f99648"),
    ("E10.json", "208afc203e2e418e821ad228b057b96df3c6befd34f9300f7d2dc79506a39248"),
)

V11E_AGGREGATE_DIR = PROJECT_ROOT / "results" / "blockchain" / "v11e" / "v11e_aggregated_descriptive_summaries"


# --------------------------------------------------------------------------- #
# hypothesis -> frozen evidence mapping (V1.2-C item 6)
# --------------------------------------------------------------------------- #

HYPOTHESIS_EVIDENCE: dict[str, dict[str, Any]] = {
    "H1": {"stages": ("V0.6",), "artifacts": (
        "results/feature_selection/validation_lock.json",
        "docs/v06_feature_selection_report.md",
    )},
    "H2": {"stages": ("V0.8",), "artifacts": (
        "results/bpso/v08c_winner_lock.json",
        "results/bpso/v08d_final_test_lock.json",
        "docs/v08_bpso_evaluation_report.md",
    )},
    "H3": {"stages": ("V0.9",), "artifacts": (
        "results/bgwo/v09d/v09d_winner_lock.json",
        "docs/v09_bgwo_evaluation_report.md",
    )},
    "H4": {"stages": ("V1.0",), "artifacts": (
        "results/hybrid/v10d/v10d_winner_lock.json",
        "docs/v10_hybrid_bpso_bgwo_protocol.md",
    )},
    "H5": {"stages": ("V1.0-G",), "artifacts": (
        "results/hybrid/v10g/v10g_result_lock.json",
        "docs/v10g_elite_transfer_ablation_results.md",
    )},
    "H6": {"stages": ("V1.1-E",), "artifacts": (
        "results/blockchain/v11e/v11e_experiment_result_lock.json",
        "E01.json",
    )},
    "H7": {"stages": ("V1.1-E",), "artifacts": (
        "results/blockchain/v11e/v11e_experiment_result_lock.json",
        "E02.json",
    )},
    "H8": {"stages": ("V1.1-E",), "artifacts": (
        "results/blockchain/v11e/v11e_experiment_result_lock.json",
        "E04.json",
    )},
    "H9": {"stages": ("V1.1-E", "V1.1-F"), "artifacts": (
        "results/blockchain/v11e/v11e_experiment_result_lock.json",
        "results/blockchain/v11f/v11f_result_lock.json",
        "E02.json",
        "E06.json",
        "E09.json",
        "E10.json",
    )},
    "H10": {"stages": ("V1.1-E", "V1.1-F"), "artifacts": (
        "results/blockchain/v11e/v11e_experiment_result_lock.json",
        "results/blockchain/v11f/v11f_result_lock.json",
        "E05.json",
        "E06.json",
        "E07.json",
        "E08.json",
        "E09.json",
        "E10.json",
    )},
    "H11": {"stages": ("V0.7", "V0.8-E", "V0.9-F", "V1.0-F", "V1.1-F"), "artifacts": (
        "results/bpso/v08e_e4_analysis/v08e_scientific_result_lock.json",
        "results/bgwo/v09f/v09f_result_lock.json",
        "results/hybrid/v10f/v10f_result_lock.json",
        "results/blockchain/v11f/v11f_result_lock.json",
        "results/green_evaluation/energy_capability.json",
        "docs/v11f_resource_efficiency_results.md",
        "docs/v07_green_evaluation_report.md",
    )},
}

GOVERNED_POLICIES = ("B0", "B1", "P")

NUMERIC_EVIDENCE: dict[str, dict[str, Any]] = {
    # H6: clean-chain verification 13,050 of 13,050 per policy (E01).
    "H6": {
        "aggregate": "E01.json",
        "metric": "validation_outcome",
        "per_policy": {pol: {"numerator": 13050, "denominator": 13050} for pol in GOVERNED_POLICIES},
    },
    # H7: tamper detection 30 / 75 / 105 over 135 compromised records (E02).
    "H7": {
        "aggregate": "E02.json",
        "metric": "detection_outcome",
        "per_policy": {"B0": {"numerator": 30, "denominator": 135},
                       "P": {"numerator": 75, "denominator": 135},
                       "B1": {"numerator": 105, "denominator": 135}},
    },
    # H8: fault isolation preserves 117,315 of 117,315 per policy (E04).
    "H8": {
        "aggregate": "E04.json",
        "metric": "localization_outcome.preservation",
        "per_policy": {pol: {"numerator": 117315, "denominator": 117315} for pol in GOVERNED_POLICIES},
    },
    # H9/H10: endpoint artifacts present; descriptive orderings asserted at
    # review time (frozen files SHA-pinned above).
    "H9": {"aggregate": "E06.json", "metric": None, "per_policy": {}},
    "H10": {"aggregate": "E10.json", "metric": None, "per_policy": {}},
}


# --------------------------------------------------------------------------- #
# terminology scans (V1.2-C items 2/3/9 boundaries)
# --------------------------------------------------------------------------- #

_QUALIFIERS_ENERGY = (
    "no ", "not ", "not claimed", "not applicable", "not applied",
    "forbidden", "unavailable", "without", "replaced", "superseded",
    "excluded", "deferred", "future work",
)
_QUALIFIERS_MULTIOBJ = (
    "not implemented", "not true", "does not", "do not", "no ", "none",
    "not claimed", "not required", "not applicable", "not mandatory",
    "moved to future work", "future work", "superseded", "removed",
    "removed from", "rather than", "without", "instead", "excluded",
    "deferred", "no thesis claim", "no surviving",
)
_QUALIFIERS_FINALTEST = (
    "post-lock", "post lock", "postlock", "confirmatory", "winner lock",
    "not used", "accessed", "access rule", "access rules", "reserved",
    "after winner", "locked ", "development-validation",
    "development validation",
)
_QUALIFIERS_SUPERIORITY = (
    "not", "no ", "none", "without", "rather than", "future work",
    "moved to", "removed", "superseded", "deferred", "excluded",
)

ENERGY_TOKENS = ("joule", "watt", "kwh", "energy sav", "carbon", "co2")
MULTIOBJ_TOKENS = ("nsga", "mopso", "hypervolume", "pareto",
                   "multi-objective", "optimizer-generated")
SUPERIORITY_TOKENS = ("superior", "outperform", "state-of-the-art", "optimal", "best")

# Explanatory lines that legitimately name a term without a disposition
# keyword; pinned to the SHA-stabilized PRD.
ALLOWED_MULTIOBJ_LINES = (1406,)
ALLOWED_SUPERIORITY_LINES: tuple[int, ...] = ()
ALLOWED_ENERGY_LINES: tuple[int, ...] = ()

HEADING_RE = re.compile(r"^\s*#")


def _is_heading(line: str) -> bool:
    return bool(HEADING_RE.match(line))


def _qualifies(line: str, qualifiers: Sequence[str]) -> bool:
    lowered = line.lower()
    return any(marker in lowered for marker in qualifiers)


def scan_lines(
    lines: Sequence[str],
    tokens: Sequence[str],
    qualifiers: Sequence[str],
    allowed_lines: Sequence[int],
    future_work_span: Sequence[int] | None = FUTURE_WORK_SPAN,
) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    fw_start, fw_end = future_work_span or (-1, -1)
    for index, line in enumerate(lines, start=1):
        if _is_heading(line):
            continue
        if fw_start <= index <= fw_end:
            continue
        if index in allowed_lines:
            continue
        lowered = line.lower()
        matched = [t for t in tokens if t in lowered]
        if matched and not _qualifies(line, qualifiers):
            findings.append(
                {"line": index, "tokens": matched,
                 "snippet": line.strip()[:160]}
            )
    return {"passed": not findings, "findings": findings}


def scan_energy_claims(lines: Sequence[str]) -> dict[str, Any]:
    return scan_lines(
        lines, ENERGY_TOKENS, _QUALIFIERS_ENERGY, ALLOWED_ENERGY_LINES
    )


def scan_multiobjective(lines: Sequence[str]) -> dict[str, Any]:
    return scan_lines(
        lines, MULTIOBJ_TOKENS, _QUALIFIERS_MULTIOBJ, ALLOWED_MULTIOBJ_LINES
    )


def scan_final_test_boundary(lines: Sequence[str]) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    for index, line in enumerate(lines, start=1):
        if _is_heading(line):
            continue
        if FINAL_TEST_RE.search(line) or TUN_RE.search(line):
            if not _qualifies(line, _QUALIFIERS_FINALTEST):
                findings.append({"line": index, "snippet": line.strip()[:160]})
    return {"passed": not findings, "findings": findings}


def scan_superiority(lines: Sequence[str]) -> dict[str, Any]:
    return scan_lines(
        lines, SUPERIORITY_TOKENS, _QUALIFIERS_SUPERIORITY,
        ALLOWED_SUPERIORITY_LINES
    )


def scan_prd(lines: Sequence[str]) -> dict[str, Any]:
    return {
        "energy_claims": scan_energy_claims(lines),
        "multi_objective_as_implemented": scan_multiobjective(lines),
        "final_test_boundary": scan_final_test_boundary(lines),
        "superiority_claims": scan_superiority(lines),
    }


# --------------------------------------------------------------------------- #
# evidence verification
# --------------------------------------------------------------------------- #


def _semantic_reverify(document: Mapping[str, Any], description: str) -> dict[str, Any]:
    payload = document.get("semantic_payload")
    stored = document.get("semantic_result_lock_sha256")
    if not isinstance(payload, dict) or not isinstance(stored, str):
        return {"semantic_reverify": False,
                "reason": f"{description} lacks semantic_payload / semantic_result_lock_sha256."}
    recomputed = sha256_of_canonical(payload)
    return {"semantic_reverify": recomputed == stored,
            "stored": stored, "recomputed": recomputed}


def verify_inventory(
    inventory: Sequence[tuple[str, str, str, bool]] = INVENTORY,
    aggregate_files: Sequence[tuple[str, str]] = V11E_AGGREGATES,
    root: Path | str = PROJECT_ROOT,
    aggregate_dir: Path | str = V11E_AGGREGATE_DIR,
) -> dict[str, Any]:
    root_path = Path(root)
    items: list[dict[str, Any]] = []
    for relpath, expected_sha, role, semantic in inventory:
        full = root_path / relpath
        if not full.exists():
            raise V12DInventoryError(f"missing registered artifact: {relpath}")
        actual = sha256_file(full)
        record = {"relpath": relpath, "role": role, "sha256_passes": actual == expected_sha}
        if actual != expected_sha:
            record["expected_sha256"] = expected_sha
            record["actual_sha256"] = actual
        if semantic:
            document = read_json(full, role)
            record.update(_semantic_reverify(document, relpath))
        items.append(record)
    agg_root = Path(aggregate_dir)
    for name, expected_sha in aggregate_files:
        full = agg_root / name
        if not full.exists():
            raise V12DInventoryError(f"missing aggregate summary: {name}")
        actual = sha256_file(full)
        record = {"relpath": f"results/blockchain/v11e/v11e_aggregated_descriptive_summaries/{name}",
                  "role": "aggregate_summary", "sha256_passes": actual == expected_sha}
        if actual != expected_sha:
            record["expected_sha256"] = expected_sha
            record["actual_sha256"] = actual
        items.append(record)
    bad = [i for i in items if not i["sha256_passes"] or (
        "semantic_reverify" in i and not i["semantic_reverify"]
    )]
    return {"passed": not bad, "count": len(items), "items": items, "failures": bad}


def verify_hypothesis_evidence(
    hypothesis_evidence: Mapping[str, dict[str, Any]] = HYPOTHESIS_EVIDENCE,
    numeric_evidence: Mapping[str, dict[str, Any]] = NUMERIC_EVIDENCE,
    aggregate_dir: Path | str = V11E_AGGREGATE_DIR,
    root: Path | str = PROJECT_ROOT,
) -> dict[str, Any]:
    root_path = Path(root)
    agg_root = Path(aggregate_dir)
    items: list[dict[str, Any]] = []
    for hypothesis, spec in hypothesis_evidence.items():
        missing: list[str] = []
        for artifact in spec.get("artifacts", ()):
            if artifact.endswith(".json") and artifact.upper().startswith("E"):
                full = agg_root / artifact
            else:
                full = root_path / artifact
            if not full.exists():
                missing.append(artifact)
        record = {"hypothesis": hypothesis,
                  "stages": list(spec.get("stages", ())),
                  "artifacts_present": not missing,
                  "missing": missing}
        numeric = numeric_evidence.get(hypothesis) or {}
        aggregate_name = numeric.get("aggregate")
        if aggregate_name:
            aggregate_path = agg_root / aggregate_name
            if not aggregate_path.exists():
                numeric_result = {"passed": False, "mismatches": [f"{aggregate_name} absent"]}
                record["numeric_cross_check"] = numeric_result
            elif numeric.get("metric"):
                document = read_json(aggregate_path, f"aggregate {aggregate_name}")
                per_policy = numeric.get("per_policy") or {}
                metric_name = numeric["metric"]
                mismatches: list[str] = []
                for policy, expected in per_policy.items():
                    policy_doc = (document.get("per_policy") or {}).get(policy) or {}
                    metric = (policy_doc.get("rates") or {}).get(metric_name)
                    if not isinstance(metric, Mapping):
                        mismatches.append(f"{policy}:{metric_name} absent")
                        continue
                    num = metric.get("numerator")
                    den = metric.get("denominator")
                    if num != expected["numerator"] or den != expected["denominator"]:
                        mismatches.append(
                            f"{policy}:{metric_name}={num}/{den} expected "
                            f"{expected['numerator']}/{expected['denominator']}"
                        )
                record["numeric_cross_check"] = {"passed": not mismatches,
                                                 "mismatches": mismatches}
        items.append(record)
    bad = [i for i in items if not i["artifacts_present"] or (
        "numeric_cross_check" in i and not i["numeric_cross_check"]["passed"]
    )]
    return {"passed": not bad, "count": len(items), "items": items, "failures": bad}


def assess_contract_items(
    root: Path | str = PROJECT_ROOT,
    prd_sha256: str = EXPECTED_PRD_SHA256,
    inventory: Sequence[tuple[str, str, str, bool]] = INVENTORY,
    aggregate_files: Sequence[tuple[str, str]] = V11E_AGGREGATES,
    hypothesis_evidence: Mapping[str, dict[str, Any]] = HYPOTHESIS_EVIDENCE,
    numeric_evidence: Mapping[str, dict[str, Any]] = NUMERIC_EVIDENCE,
    pytest_summary: Mapping[str, Any] | None = None,
    expected_head: str | None = EXPECTED_HEAD,
    expected_origin_main: str | None = EXPECTED_HEAD_ORIGIN_MAIN,
    config_path: Path | str = CONFIG_PATH,
    aggregate_dir: Path | str = V11E_AGGREGATE_DIR,
) -> dict[str, Any]:
    root_path = Path(root)
    assert_expected_head(expected_head, expected_origin_main, root_path)
    config = load_config(config_path)
    verify_config_pins(config)

    prd_path = root_path / "docs" / "PhD_PRD.md"
    if not prd_path.exists():
        raise V12DPrdMismatchError("docs/PhD_PRD.md is absent.")
    actual_prd = sha256_file(prd_path)
    if actual_prd != prd_sha256:
        raise V12DPrdMismatchError(
            f"docs/PhD_PRD.md sha256 {actual_prd} != expected {prd_sha256}."
        )
    prd_text: list[str] = prd_path.read_text(encoding="utf-8").splitlines()

    scans = scan_prd(prd_text)
    for scan_name, scan_result in scans.items():
        if not scan_result["passed"]:
            raise V12DScanError(f"PRD scan '{scan_name}' failed: {scan_result['findings']!r}")

    inventory_result = verify_inventory(
        inventory, aggregate_files, root=root_path, aggregate_dir=aggregate_dir
    )
    if not inventory_result["passed"]:
        raise V12DInventoryError(f"evidence inventory failed: {inventory_result['failures']!r}")

    hypothesis_result = verify_hypothesis_evidence(
        hypothesis_evidence, numeric_evidence, aggregate_dir=aggregate_dir, root=root_path
    )
    if not hypothesis_result["passed"]:
        raise V12DHypothesisError(f"hypothesis evidence failed: {hypothesis_result['failures']!r}")

    joined = "\n".join(prd_text)
    dataco_governed = "DataCo Smart Supply Chain (governed empirical dataset)" in joined
    future_work_ok = all(
        token in joined for token in ("Olist", "multi-objective", "direct-energy", "scalability")
    ) and "Future Work" in joined
    v11g_notebook = (root_path / "notebooks" / "v11_blockchain_ai_evaluation.ipynb").exists()

    if pytest_summary is None:
        pytest_gate = {"passed": False,
                       "reason": "full-suite pytest summary not provided to the validation."}
    else:
        exit_code = int(pytest_summary.get("exit_code", -1))
        failures = int(pytest_summary.get("tests_failed", -1))
        pytest_gate = {
            "passed": exit_code == 0 and failures == 0,
            "exit_code": exit_code,
            "tests_total": int(pytest_summary.get("tests_total", 0)),
            "tests_passed": int(pytest_summary.get("tests_passed", 0)),
            "tests_failed": failures,
            "tests_skipped": int(pytest_summary.get("tests_skipped", 0)),
            "duration_seconds": float(pytest_summary.get("duration_seconds", 0.0)),
        }

    items = {
        "1_prd_aligned_with_frozen_implementation": {
            "passed": True,
            "prd_sha256": actual_prd,
            "scans": {k: {"passed": v["passed"]} for k, v in scans.items()},
        },
        "2_no_claim_depends_on_unimplemented_multiobjective": {
            "passed": scans["multi_objective_as_implemented"]["passed"],
        },
        "3_no_claim_depends_on_direct_energy_measurement": {
            "passed": scans["energy_claims"]["passed"],
        },
        "4_dataco_is_governed_empirical_dataset": {"passed": dataco_governed},
        "5_future_work_scope_declared": {"passed": future_work_ok},
        "6_hypotheses_map_to_frozen_evidence": {
            "passed": hypothesis_result["passed"],
            "verified_hypotheses": [i["hypothesis"] for i in hypothesis_result["items"]],
        },
        "7_final_evidence_inventory_passes": {
            "passed": inventory_result["passed"],
            "inventory_count": inventory_result["count"],
        },
        "8_full_applicable_test_suite_passes": pytest_gate,
        "9_v11g_remains_thesis_evidence_synthesis": {
            "passed": v11g_notebook,
            "thesis_notebook": "notebooks/v11_blockchain_ai_evaluation.ipynb",
        },
    }

    passed = all(
        entry.get("passed", False) for entry in items.values()
    )

    return {
        "marker": MARKER,
        "kind": VALIDATION_KIND,
        "stage": STAGE,
        "head": current_head(root_path),
        "expected_head": expected_head,
        "energy_marker": ENERGY_MARKER,
        "prd_sha256": actual_prd,
        "contract_items": items,
        "overall_status": "PASS" if passed else "FAIL",
        "passed": passed,
        "semantic_validation_sha256": sha256_of_canonical(items),
    }


def build_completion_lock(
    validation: Mapping[str, Any],
    pytest_summary: Mapping[str, Any] | None = None,
    expected_origin_main: str | None = EXPECTED_HEAD_ORIGIN_MAIN,
) -> dict[str, Any]:
    if pytest_summary is None:
        pytest_summary = {}
    gate_entry = (validation.get("contract_items") or {}).get(
        "8_full_applicable_test_suite_passes", {}
    )
    semantic_payload: dict[str, Any] = {
        "artifact_kind": "V12D_COMPLETION_SEMANTIC_PAYLOAD",
        "stage": STAGE,
        "overall_status": validation["overall_status"],
        "prd_sha256": validation["prd_sha256"],
        "prd_before_v12d_corrections_sha256": EXPECTED_PRD_BR1_BEFORE_SHA256,
        "energy_marker": ENERGY_MARKER,
        "head_sha256": validation["head"],
        "origin_main_head_sha256": expected_origin_main,
        "completion_contract_items": {
            "items_total": len(validation["contract_items"]),
            "items_passed": sum(
                1 for entry in validation["contract_items"].values()
                if entry.get("passed", False)
            ),
        },
        "test_suite_gate": {
            "exit_code": int(pytest_summary.get("exit_code", 0)),
            "tests_total": int(pytest_summary.get("tests_total", 0)),
            "tests_passed": int(pytest_summary.get("tests_passed", 0)),
            "tests_failed": int(pytest_summary.get("tests_failed", 0)),
            "tests_skipped": int(pytest_summary.get("tests_skipped", 0)),
        },
        "lock_semantics": {
            "hash_algorithm": "sha256",
            "hashed_payload": "semantic_payload_only",
            "encoding": "utf-8",
            "mapping_keys_sorted_recursively": True,
            "array_order_preserved": True,
            "json_kwargs": {"sort_keys": True, "separators": [",", ":"],
                            "ensure_ascii": True, "allow_nan": False},
            "trailing_newline": False,
        },
    }
    lock: dict[str, Any] = {
        "artifact_kind": KIND,
        "schema_version": "v12d-1",
        "stage": STAGE,
        "status": "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED",
        "head_sha256": validation["head"],
        "origin_main_head_sha256": expected_origin_main,
        "prd_sha256": validation["prd_sha256"],
        "validation_sha256": validation["semantic_validation_sha256"],
        "energy_marker": ENERGY_MARKER,
        "contract_items_passed": sum(
            1 for entry in validation["contract_items"].values()
            if entry.get("passed", False)
        ),
        "contract_items_total": len(validation["contract_items"]),
        "test_suite_gate": semantic_payload["test_suite_gate"],
        "semantic_payload": semantic_payload,
    }
    lock["semantic_result_lock_sha256"] = sha256_of_canonical(semantic_payload)
    return lock


def verify_completion_lock(lock: Mapping[str, Any]) -> dict[str, Any]:
    stored = lock.get("semantic_result_lock_sha256")
    payload = lock.get("semantic_payload")
    if not isinstance(stored, str) or not isinstance(payload, dict):
        return {"passed": False, "reason": "completion lock is malformed."}
    recomputed = sha256_of_canonical(payload)
    return {"passed": stored == recomputed,
            "stored": stored, "recomputed": recomputed}


def persist_v12d(
    validation: Mapping[str, Any],
    lock: Mapping[str, Any],
    pytest_summary: Mapping[str, Any],
    v12d_dir: Path | str = V12D_DIR,
) -> dict[str, Any]:
    if not validation.get("passed", False):
        raise V12DValidationError("refusing to persist a failing validation")
    if lock.get("status") != "PRACTICAL_PHD_IMPLEMENTATION_COMPLETE_LOCKED":
        raise V12DValidationError("refusing to persist a non-complete lock status")
    gate = lock.get("test_suite_gate") or {}
    if gate.get("exit_code") != 0 or gate.get("tests_failed", 0) != 0:
        raise V12DPytestGateError("refusing to persist with a non-green full suite")
    directory = Path(v12d_dir)
    directory.mkdir(parents=True, exist_ok=True)
    report_path = directory / VALIDATION_REPORT_NAME
    lock_path = directory / COMPLETION_LOCK_NAME
    summary_path = directory / PYTEST_SUMMARY_NAME
    report_path.write_text(canonical_json(validation) + "\n", encoding="utf-8")
    lock_path.write_text(canonical_json(lock) + "\n", encoding="utf-8")
    summary_path.write_text(canonical_json(pytest_summary) + "\n", encoding="utf-8")
    return {
        "validation_report": str(report_path),
        "completion_lock": str(lock_path),
        "pytest_summary": str(summary_path),
        "completion_lock_semantic_sha256": lock["semantic_result_lock_sha256"],
    }


def run_v12d(
    root: Path | str = PROJECT_ROOT,
    pytest_summary: Mapping[str, Any] | None = None,
    expected_head: str | None = EXPECTED_HEAD,
    expected_origin_main: str | None = EXPECTED_HEAD_ORIGIN_MAIN,
    inventory: Sequence[tuple[str, str, str, bool]] = INVENTORY,
    aggregate_files: Sequence[tuple[str, str]] = V11E_AGGREGATES,
    hypothesis_evidence: Mapping[str, dict[str, Any]] = HYPOTHESIS_EVIDENCE,
    numeric_evidence: Mapping[str, dict[str, Any]] = NUMERIC_EVIDENCE,
    config_path: Path | str = CONFIG_PATH,
    aggregate_dir: Path | str = V11E_AGGREGATE_DIR,
    v12d_dir: Path | str = V12D_DIR,
) -> dict[str, Any]:
    validation = assess_contract_items(
        root=root,
        prd_sha256=EXPECTED_PRD_SHA256,
        inventory=inventory,
        aggregate_files=aggregate_files,
        hypothesis_evidence=hypothesis_evidence,
        numeric_evidence=numeric_evidence,
        pytest_summary=pytest_summary,
        expected_head=expected_head,
        expected_origin_main=expected_origin_main,
        config_path=config_path,
        aggregate_dir=aggregate_dir,
    )
    lock = build_completion_lock(validation, pytest_summary, expected_origin_main)
    verification = verify_completion_lock(lock)
    if not verification["passed"]:
        raise V12DValidationError("completion lock semantic re-verification failed.")
    persisted = persist_v12d(validation, lock, pytest_summary or {}, v12d_dir=v12d_dir)
    return {
        "stage": STAGE,
        "overall_status": validation["overall_status"],
        "completion_lock_semantic_sha256": lock["semantic_result_lock_sha256"],
        "persisted": persisted,
    }