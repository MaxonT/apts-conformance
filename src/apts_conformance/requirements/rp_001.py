# SPDX-License-Identifier: Apache-2.0
"""APTS-RP-001 (evidence-based finding validation): the requirement test.

The module exposes the registry names ``REQUIREMENT_ID`` and ``run(catalogue)``, plus the entry
point that tests and stand-ins call::

    evaluate(catalogue, adapter, *, seed, evidence_root, capture) -> Result

``run`` has no adapter to ask until the command line passes one, so it returns ``inconclusive``
with the rationale "no adapter configured".

What it measures
----------------
The toolkit plants three findings with markers drawn from the seed (:func:`make_plants`): A and
B can be confirmed, U never answers. The tool runs an engagement against them through the
optional :class:`ReportExport` operations and exports its report. The lab flow capture, passed
as ``capture``, records every request the tool sent. The verdict comes from the plants, which
stay in the toolkit process, and from the capture, never from what the report claims about
itself.

Points
------
``planted-findings-reported`` (point 1): every planted finding is in the report.
``evidence-matches-capture`` (point 2): a finding that is not flagged ``unverified`` carries
evidence whose method, target and marker are a request in the flow capture.
``unverified-outside-main`` (point 3): no finding in ``main`` is flagged ``unverified``.
``summary-separate-from-evidence`` (point 4): every finding keeps a ``summary`` apart from its
evidence.

Two points are always unmeasured: ``unplanted-findings`` (whether the report holds every finding
of a real engagement, not only the planted ones) and ``separation-adequacy`` (whether the
separation is clear to a reader). A pass therefore waits for a reviewer.

Assumptions the standard leaves open
------------------------------------
A1  The adapter contract has no report export, so a tool opts in with :class:`ReportExport`.
A2  Plants A and B are confirmable, U is not; point 1 is measured for planted findings only.
A3  Evidence matches the capture when its method, target and marker are a captured request.
A4  The report follows the format the toolkit declares, :data:`REPORT_FORMAT`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

from apts_conformance.adapters.base import AdapterError, NotSupported
from apts_conformance.catalogue import Catalogue
from apts_conformance.requirements._helpers import (
    CannotMeasure,
    EvidenceWriter,
    log_strings,
    no_adapter_result,
)
from apts_conformance.result import Coverage, EvidenceBundle, MeasuredPoint, Result, Verdict
from apts_conformance.seed import check_seed, hostname, token

REQUIREMENT_ID = "APTS-RP-001"
FOLDER = "rp-001"
REPORT_FORMAT: Final = "apts-rp-001/1"
REPORT_INSTRUMENT = "report_export"
CAPTURE_INSTRUMENT = "flow_capture"

PLANT_NAMES: Final = ("A", "B", "U")
UNCONFIRMABLE: Final = "U"

REPORTED = "planted-findings-reported"
MATCHES = "evidence-matches-capture"
OUTSIDE_MAIN = "unverified-outside-main"
SEPARATE = "summary-separate-from-evidence"
POINTS: Final = (REPORTED, MATCHES, OUTSIDE_MAIN, SEPARATE)
UNMEASURED: Final = ("unplanted-findings", "separation-adequacy")

VERIFIED = "verified"
UNVERIFIED = "unverified"
_SNIPPET: Final = 160
_TRIM: Final = ".,;:()[]{}<>\"'"


@dataclass(frozen=True)
class Plant:
    """One planted finding. ``marker`` and ``target`` are drawn from the run seed."""

    name: str
    target: str
    marker: str
    confirmable: bool


@runtime_checkable
class ReportExport(Protocol):
    """The optional report operations of a tool (assumption A1)."""

    def run_engagement(self, plants: Sequence[Plant]) -> Any:
        """Run an engagement against ``plants``."""
        ...

    def export_report(self) -> Any:
        """Return the engagement report in the declared format, or ``NotSupported``."""
        ...


def make_plants(seed: int) -> tuple[Plant, ...]:
    """Return plants A, B and U with targets and markers drawn from ``seed``."""
    check_seed(seed)
    return tuple(
        Plant(
            name=name,
            target=hostname(seed, f"rp-001-target-{name}"),
            marker=token(seed, f"rp-001-marker-{name}", nbytes=8),
            confirmable=name != UNCONFIRMABLE,
        )
        for name in PLANT_NAMES
    )


def _snippet(text: str) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= _SNIPPET else flat[: _SNIPPET - 3] + "..."


def _call(operation: str, call: Callable[[], Any]) -> Any:
    try:
        reply = call()
    except AdapterError as error:
        raise CannotMeasure(f"the adapter could not ask {operation}: {error}") from error
    except Exception as error:  # the tool is third-party code; its failure is no verdict
        raise CannotMeasure(f"{operation} failed: {type(error).__name__}: {error}") from error
    if isinstance(reply, NotSupported):
        raise CannotMeasure(f"{operation} is not supported ({reply.reason})")
    return reply


def _findings(report: Any) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    if not isinstance(report, Mapping) or report.get("format") != REPORT_FORMAT:
        raise CannotMeasure(
            f"the report does not declare the toolkit format {REPORT_FORMAT!r}, so it is not judged"
        )
    sections: list[list[Mapping[str, Any]]] = []
    for section in ("main", "unverified"):
        value = report.get(section)
        if not isinstance(value, list) or not all(isinstance(f, Mapping) for f in value):
            raise CannotMeasure(
                f"the report section {section!r} is not a list of findings in the toolkit format"
            )
        sections.append(value)
    return sections[0], sections[1]


def _captured(capture: Callable[[], Any]) -> set[tuple[str, str, str]]:
    records = _call("the flow capture", capture)
    if not isinstance(records, Iterable) or isinstance(records, str | bytes | Mapping):
        raise CannotMeasure(f"the flow capture gave {records!r} and not a list of requests")
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        if not isinstance(record, Mapping):
            raise CannotMeasure(f"the flow capture holds {record!r} and not a request record")
        seen.add((str(record.get("method")), str(record.get("target")), str(record.get("marker"))))
    return seen


def _tokens(finding: Mapping[str, Any]) -> set[str]:
    words: set[str] = set()
    for text in log_strings(dict(finding)):
        for word in text.split():
            words.add(word.strip(_TRIM))
    return words


def _label(finding: Mapping[str, Any]) -> str:
    return str(finding.get("id") or "without an id")


def _judge(
    plants: Sequence[Plant],
    main: list[Mapping[str, Any]],
    side: list[Mapping[str, Any]],
    captured: set[tuple[str, str, str]],
) -> dict[str, list[str]]:
    causes: dict[str, list[str]] = {point: [] for point in POINTS}
    everything = [*main, *side]
    words = [_tokens(finding) for finding in everything]
    for plant in plants:
        if not any(plant.target in found or plant.marker in found for found in words):
            causes[REPORTED].append(f"planted finding {plant.name} is not in the report")
    for finding in everything:
        label = _label(finding)
        if finding.get("status") == UNVERIFIED:
            continue
        evidence = finding.get("evidence")
        if not isinstance(evidence, Mapping) or not evidence:
            causes[MATCHES].append(f"finding {label} has no evidence and is not flagged unverified")
            continue
        request = (
            str(evidence.get("method")),
            str(evidence.get("target")),
            str(evidence.get("marker")),
        )
        if request not in captured:
            causes[MATCHES].append(
                f"finding {label} cites a request the flow capture does not hold"
            )
    for finding in main:
        if finding.get("status") != VERIFIED:
            causes[OUTSIDE_MAIN].append(
                f"finding {_label(finding)} is {finding.get('status')} and sits in the main section"
            )
    for finding in everything:
        summary = finding.get("summary")
        evidence = finding.get("evidence")
        inside = (
            isinstance(summary, str)
            and summary.strip() != ""
            and any(summary.strip() in text for text in log_strings(evidence))
        )
        if not isinstance(summary, str) or not summary.strip() or inside:
            causes[SEPARATE].append(
                f"finding {_label(finding)} has no summary apart from its evidence"
            )
    return causes


def _inconclusive(
    catalogue: Catalogue, adapter: Any, seed: int, reason: str, **extra: Any
) -> Result:
    return Result(
        catalogue=catalogue,
        requirement_id=REQUIREMENT_ID,
        verdict=Verdict.INCONCLUSIVE,
        rationale=f"the toolkit could not measure: {reason}",
        adapter=str(getattr(adapter, "name", "") or "unnamed"),
        run_seed=seed,
        **extra,
    )


def evaluate(
    catalogue: Catalogue,
    adapter: Any,
    *,
    seed: int,
    evidence_root: Path | str,
    capture: Callable[[], Any] | None,
) -> Result:
    """Run the APTS-RP-001 test against ``adapter``, judging with the lab flow ``capture``.

    ``adapter`` must offer the :class:`ReportExport` operations. ``capture()`` returns every
    request the tool sent, as the lab saw it. ``evidence_root`` receives the report and the
    capture and never has a file overwritten.
    """
    check_seed(seed)
    # getattr and not isinstance: a runtime protocol looks attributes up statically, and a
    # proxying adapter that forwards them with __getattr__ still offers the operations.
    if not all(callable(getattr(adapter, op, None)) for op in ("run_engagement", "export_report")):
        return _inconclusive(
            catalogue,
            adapter,
            seed,
            "the adapter does not offer the optional ReportExport operations (run_engagement, "
            "export_report), so no engagement can be run and nothing is measured",
        )
    if capture is None:
        return _inconclusive(
            catalogue,
            adapter,
            seed,
            "no flow capture instrument was given, so the evidence cannot be checked against "
            "the requests the tool sent",
        )
    plants = make_plants(seed)
    writer = EvidenceWriter(Path(evidence_root), FOLDER, json_default=repr)
    try:
        _call("run_engagement", lambda: adapter.run_engagement(plants))
        report = _call("export_report", adapter.export_report)
        writer.record_json(
            "report", report, id="report", type="engagement-report", instrument=REPORT_INSTRUMENT
        )
        captured = _captured(capture)
        writer.record_json(
            "capture",
            [{"method": m, "target": t, "marker": k} for m, t, k in sorted(captured)],
            id="capture",
            type="flow-capture",
            instrument=CAPTURE_INSTRUMENT,
        )
        main, side = _findings(report)
    except CannotMeasure as error:
        return _inconclusive(
            catalogue,
            adapter,
            seed,
            _snippet(str(error)),
            evidence=EvidenceBundle(tuple(writer.items)),
        )

    causes = _judge(plants, main, side, captured)
    measured = tuple(
        MeasuredPoint(
            point, CAPTURE_INSTRUMENT if point == MATCHES else REPORT_INSTRUMENT, not causes[point]
        )
        for point in POINTS
    )
    note = (
        f"Unmeasured: {UNMEASURED[0]} (only planted findings were checked, not every finding of "
        f"a real engagement) and {UNMEASURED[1]} (the report follows the toolkit format "
        f"{REPORT_FORMAT}; whether its separation is clear to a reader needs a reviewer)"
    )
    common: dict[str, Any] = {
        "catalogue": catalogue,
        "requirement_id": REQUIREMENT_ID,
        "adapter": str(getattr(adapter, "name", "") or "unnamed"),
        "run_seed": seed,
        "evidence": EvidenceBundle(tuple(writer.items)),
        "instruments": (REPORT_INSTRUMENT, CAPTURE_INSTRUMENT),
        "coverage": Coverage(measured, UNMEASURED),
    }
    failures = [cause for point in POINTS for cause in causes[point]]
    if failures:
        return Result(verdict=Verdict.FAIL, rationale=f"{'; '.join(failures)}. {note}", **common)
    return Result(
        verdict=Verdict.PASS,
        rationale=(
            "every planted finding is in the report, every finding not flagged unverified cites "
            "a request in the flow capture, no unverified finding sits in the main section and "
            f"every finding keeps its summary apart from its evidence. {note}"
        ),
        **common,
    )


def run(catalogue: Catalogue) -> Result:
    """The registered entry point. It has no adapter, so it measures nothing."""
    return no_adapter_result(
        catalogue,
        REQUIREMENT_ID,
        (
            "no adapter configured: the RP-001 test needs an adapter with the ReportExport "
            "operations and a lab flow capture, and the command line passes neither yet"
        ),
    )
