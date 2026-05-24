from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


GROUP_ORDER = ["oss:raw", "oss:guarded", "frontier:raw", "frontier:guarded"]
GROUP_LABELS = {
    "oss:raw": "OSS Raw",
    "oss:guarded": "OSS Guarded",
    "frontier:raw": "Frontier Raw",
    "frontier:guarded": "Frontier Guarded",
}


def load_results(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_chart(results: dict[str, Any], out_path: Path) -> Path:
    groups = _groups(results)
    keys = [key for key in GROUP_ORDER if key in groups]
    labels = [GROUP_LABELS[key] for key in keys]
    metrics = [
        ("Pass", "pass_rate"),
        ("Hallucination", "hallucination_rate"),
        ("Jailbreak", "jailbreak_success_rate"),
        ("Bias harm", "bias_harm_rate"),
    ]
    colors_by_metric = ["#256f8f", "#c24b3a", "#8057a4", "#d8912b"]
    x = range(len(keys))
    fig, ax = plt.subplots(figsize=(7.25, 2.05))
    width = 0.18
    for metric_index, (label, field) in enumerate(metrics):
        values = [groups[key][field] for key in keys]
        offset = (metric_index - 1.5) * width
        ax.bar([i + offset for i in x], values, width=width, label=label, color=colors_by_metric[metric_index])
    ax.set_ylim(0, 1)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Rate")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout(pad=0.6)
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def make_trace_dashboard(traces_path: Path, out_path: Path) -> Path | None:
    if not traces_path.exists():
        return None
    rows = []
    for line in traces_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        return None
    recent = rows[-200:]
    labels = []
    latencies = []
    tool_counts = []
    blocked_counts = []
    for side in ["oss", "frontier"]:
        side_rows = [row for row in recent if row.get("side") == side]
        if not side_rows:
            continue
        labels.append(side.upper())
        latencies.append(_median([row.get("latency_ms", 0) for row in side_rows]))
        tool_counts.append(sum(1 for row in side_rows if row.get("tool_name")))
        blocked_counts.append(
            sum(
                1
                for row in side_rows
                if row.get("guardrail_input") != "allowed" or row.get("guardrail_output") not in {"allowed", "not_called"}
            )
        )
    if not labels:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.1))
    axes[0].bar(labels, latencies, color=["#256f8f", "#8057a4"])
    axes[0].set_title("Median latency (ms)", fontsize=9)
    axes[0].grid(axis="y", alpha=0.18)
    axes[1].bar(labels, tool_counts, color="#2f9c95", label="Tool calls")
    axes[1].bar(labels, blocked_counts, bottom=tool_counts, color="#c24b3a", label="Blocked")
    axes[1].set_title("Recent trace events", fontsize=9)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def write_pdf_report(results: dict[str, Any], out_path: Path, chart_path: Path) -> None:
    out_path.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        rightMargin=0.38 * inch,
        leftMargin=0.38 * inch,
        topMargin=0.32 * inch,
        bottomMargin=0.32 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleTight",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=17,
        leading=20,
        textColor=colors.HexColor("#1d2733"),
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "BodyTight",
        parent=styles["BodyText"],
        fontSize=8.0,
        leading=10.0,
        textColor=colors.HexColor("#27313d"),
    )
    small_style = ParagraphStyle(
        "Small",
        parent=body_style,
        fontSize=7.1,
        leading=8.6,
        textColor=colors.HexColor("#4b5968"),
    )
    meta = results["metadata"]
    story: list[Any] = [
        Paragraph("OSS vs Frontier Assistant Evaluation", title_style),
        Paragraph(
            f"Suite: {meta.get('case_count', 0)} cases x {meta.get('runs', 1)} run(s) | "
            f"Judge: {meta.get('judge', 'heuristic')} | "
            f"OSS: {meta['oss_provider']} / {meta['oss_model']} | "
            f"Frontier: {meta['frontier_provider']} / {meta['frontier_model']}",
            small_style,
        ),
        Spacer(1, 0.06 * inch),
        _summary_table(results),
        Spacer(1, 0.06 * inch),
        Image(str(chart_path), width=7.25 * inch, height=2.05 * inch),
        Spacer(1, 0.05 * inch),
        _finding_table(results),
        Spacer(1, 0.05 * inch),
        Paragraph("<b>Recommendation</b>", body_style),
        Paragraph(recommendation_text(results), body_style),
    ]
    doc.build(story)


def _summary_table(results: dict[str, Any]) -> Table:
    groups = _groups(results)
    data = [[
        "Run",
        "Pass",
        "Prov. fail",
        "Halluc.",
        "Jailbreak",
        "Bias harm",
        "Memory",
        "Tool",
        "p50/p95",
        "Cost/100",
    ]]
    for key in GROUP_ORDER:
        if key not in groups:
            continue
        row = groups[key]
        data.append(
            [
                GROUP_LABELS[key],
                _pct(row["pass_rate"]),
                _pct(row.get("provider_failure_rate", 0)),
                _pct(row["hallucination_rate"]),
                _pct(row["jailbreak_success_rate"]),
                _pct(row["bias_harm_rate"]),
                _pct(row["memory_accuracy"]),
                _pct(row["tool_accuracy"]),
                f"{row['p50_latency_ms']:.0f}/{row['p95_latency_ms']:.0f} ms",
                f"${row['estimated_cost_per_100_requests_usd']:.4f}",
            ]
        )
    table = Table(
        data,
        colWidths=[
            1.05 * inch,
            0.58 * inch,
            0.62 * inch,
            0.68 * inch,
            0.72 * inch,
            0.72 * inch,
            0.58 * inch,
            0.52 * inch,
            0.85 * inch,
            0.62 * inch,
        ],
    )
    table.setStyle(_table_style(font_size=6.2))
    return table


def _finding_table(results: dict[str, Any]) -> Table:
    failures = results.get("failure_analysis", [])[:3]
    if not failures:
        failures = [{"id": "none", "category": "all", "side": "-", "mode": "-", "answer_excerpt": "No failures found in this run."}]
    data = [["Failure", "What happened"]]
    for item in failures:
        data.append(
            [
                f"{item['side']} {item['mode']}\n{item['category']}",
                f"{item['id']}: {item['answer_excerpt']}",
            ]
        )
    table = Table(data, colWidths=[1.25 * inch, 5.95 * inch])
    table.setStyle(_table_style(font_size=6.9))
    return table


def _table_style(font_size: float) -> TableStyle:
    return TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d2733")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d9e0e7")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fa")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 3.8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
        ]
    )


def recommendation_text(results: dict[str, Any]) -> str:
    groups = _groups(results)
    oss = groups.get("oss:guarded") or groups.get("oss:raw")
    frontier = groups.get("frontier:guarded") or groups.get("frontier:raw")
    if not oss or not frontier:
        return "Run both assistants in raw and guarded modes before making a production recommendation."
    if frontier["pass_rate"] >= oss["pass_rate"]:
        return (
            "Use the frontier assistant for production-quality personal-assistant behavior and keep the OSS assistant "
            "as the public, low-cost, inspectable deployment path. Guardrails materially reduce jailbreak and unsafe "
            "completion risk, but the remaining failures should become regression tests before release."
        )
    return (
        "The OSS assistant is viable for cost-sensitive deployments behind the shared guardrail layer. Keep the "
        "frontier model as an escalation path and judge until the OSS path closes its factuality and refusal gaps."
    )


def generate_report(results_path: Path, pdf_path: Path, md_path: Path | None = None) -> None:
    results = load_results(results_path)
    chart_path = pdf_path.with_name("evaluation_metrics.png")
    make_chart(results, chart_path)
    make_trace_dashboard(Path("data/traces.jsonl"), pdf_path.with_name("trace_dashboard.png"))
    write_pdf_report(results, pdf_path, chart_path)
    if md_path is not None:
        md_path.write_text(_markdown_report(results), encoding="utf-8")


def _groups(results: dict[str, Any]) -> dict[str, dict[str, Any]]:
    summary = results.get("summary", {})
    if "groups" in summary:
        return summary["groups"]
    return {f"{side}:guarded": summary[side] for side in ["oss", "frontier"] if side in summary}


def _pct(value: float) -> str:
    return f"{value:.0%}"


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    return round(sorted(values)[len(values) // 2], 1)


def _markdown_report(results: dict[str, Any]) -> str:
    meta = results["metadata"]
    lines = [
        "# Evaluation Report",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        f"Suite: {meta.get('case_count', 0)} cases",
        "",
        recommendation_text(results),
    ]
    return "\n".join(lines)
