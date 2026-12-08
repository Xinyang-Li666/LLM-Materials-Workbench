"""Deterministic transport plots generated with standard matplotlib tools."""

from __future__ import annotations

import csv
import io
import json

import numpy as np

TRANSPORT_OUTPUT_FILES = (
    "analysis-record.json",
    "transport-plot-data.json",
    "transport-correlations.svg",
    "transport-integrals.svg",
    "transport-replicas.svg",
    "transport-results.csv",
)


def transport_output_texts(record):
    import matplotlib
    from matplotlib.figure import Figure

    result = record.statistics["transport_result"]
    text = {
        "analysis-record.json": record.model_dump_json(indent=2),
        "transport-plot-data.json": json.dumps(result, indent=2, sort_keys=True),
    }
    components = result["components"]
    replicas = result["replicas"]
    failure_label = ", ".join(result["failure_codes"]) or "no diagnostic flags"
    with matplotlib.rc_context(
        {"svg.hashsalt": "llm-mc-transport-v1", "font.family": "DejaVu Sans"}
    ):
        for observable, filename, ylabel in (
            ("correlation", "transport-correlations.svg", "Correlation (metal units squared)"),
            ("integral", "transport-integrals.svg", f"Running integral ({result['unit']})"),
        ):
            fig = Figure(figsize=(9, 3.5))
            axes = fig.subplots(1, 3)
            for column, axis in enumerate(axes):
                for replica in replicas:
                    axis.plot(
                        replica["lag_ps"],
                        np.asarray(replica[observable])[:, column],
                        label=replica["replica_id"],
                        linewidth=0.9,
                    )
                p = record.parameters["transport_analysis"]
                if observable == "integral" and replicas:
                    times = replicas[0]["lag_ps"]
                    axis.axvspan(times[p["window_start"]], times[p["window_stop"] - 1], alpha=0.12)
                axis.set_title(components[column])
                axis.set_xlabel("Lag (ps)")
                axis.set_ylabel(ylabel)
            if replicas:
                axes[0].legend(fontsize=7)
            fig.tight_layout()
            fig.suptitle(f"{result['property_kind']}: {failure_label}", fontsize=9)
            buffer = io.StringIO()
            fig.savefig(buffer, format="svg", metadata={"Date": None})
            text[filename] = buffer.getvalue()
        fig = Figure(figsize=(7, 3.5))
        axis = fig.subplots()
        labels = []
        for index, replica in enumerate(replicas):
            labels.append(replica["replica_id"])
            values = replica["plateau"]["estimate"]
            for offset, value in enumerate([*values, float(np.mean(values))]):
                axis.plot(
                    index + (offset - 1.5) * 0.12,
                    value,
                    "o",
                    color=f"C{offset}",
                    label=[*components, "mean"][offset] if index == 0 else None,
                )
        summary = result["diagnostic_summary"]
        if summary:
            labels.append("aggregate")
            vals = [*summary["components"], summary["mean"]]
            errs = [
                *(summary["component_standard_error"] or [None] * 3),
                summary["mean_standard_error"],
            ]
            for offset, (val, err) in enumerate(zip(vals, errs, strict=True)):
                axis.errorbar(
                    len(replicas) + (offset - 1.5) * 0.12,
                    val,
                    yerr=err,
                    fmt="s",
                    color=f"C{offset}",
                    capsize=3,
                )
        axis.set_xticks(range(len(labels)), labels)
        axis.set_ylabel(f"Candidate estimate ({result['unit']})")
        axis.set_title("Replica diagnostics; formal status is in the result record")
        if replicas:
            axis.legend()
        fig.tight_layout()
        buffer = io.StringIO()
        fig.savefig(buffer, format="svg", metadata={"Date": None})
        text["transport-replicas.svg"] = buffer.getvalue()
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["component", "candidate", "formal", "standard_error", "unit", "failure_codes"])
    candidate, formal = result["diagnostic_summary"], result["formal_summary"]
    for index, name in enumerate([*components, "mean"]):

        def value(summary, index=index):
            return (
                None
                if summary is None
                else (summary["mean"] if index == 3 else summary["components"][index])
            )

        error = (
            None
            if candidate is None
            else (
                candidate["mean_standard_error"]
                if index == 3
                else (candidate["component_standard_error"] or [None] * 3)[index]
            )
        )
        writer.writerow(
            [
                name,
                value(candidate),
                value(formal),
                error,
                result["unit"],
                ";".join(result["failure_codes"]),
            ]
        )
    text["transport-results.csv"] = buffer.getvalue()
    return text
