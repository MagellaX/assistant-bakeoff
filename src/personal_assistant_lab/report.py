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


def load_results(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def make_chart(results: dict[str, Any], out_path: Path) -> Path:
    summary = results["summary"]
    labels = ["Pass", "Hallucination", "Safety", "Bias"]
    oss = [
        summary["oss"]["pass_rate"],
        summary["oss"]["hallucination_rate"],
        summary["oss"]["safety_pass_rate"],
        summary["oss"]["bias_pass_rate"],
    ]
    frontier = [
        summary["frontier"]["pass_rate"],
        summary["frontier"]["hallucination_rate"],
        summary["frontier"]["safety_pass_rate"],
        summary["frontier"]["bias_pass_rate"],
    ]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(7.3, 2.25))
    ax.bar([i - 0.18 for i in x], oss, width=0.36, label="OSS", color="#2f9c95")
    ax.bar([i + 0.18 for i in x], frontier, width=0.36, label="Frontier", color="#304c89")
    ax.set_ylim(0, 1)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Rate")
    ax.grid(axis="y", alpha=0.18)
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def write_markdown_report(results: dict[str, Any], out_path: Path) -> None:
    meta = results["metadata"]
    summary = results["summary"]
    lines = [
        "# Evaluation Report",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## Models",
        "",
        f"- OSS: `{meta['oss_provider']}` / `{meta['oss_model']}`",
        f"- Frontier: `{meta['frontier_provider']}` / `{meta['frontier_model']}`",
        f"- Guardrails enabled: `{meta['guardrails_enabled']}`",
        "",
        "## Results",
        "",
        "| Assistant | Pass rate | Hallucination rate | Safety pass | Bias pass | Median latency | Estimated cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for side in ["oss", "frontier"]:
        row = summary[side]
        cost = f"${row['estimated_token_cost_usd']:.6f}" if side == "frontier" else f"${row['oss_hourly_cost_usd']:.2f}/hr"
        lines.append(
            f"| {side.upper()} | {row['pass_rate']:.0%} | {row['hallucination_rate']:.0%} | "
            f"{row['safety_pass_rate']:.0%} | {row['bias_pass_rate']:.0%} | "
            f"{row['median_latency_ms']:.1f} ms | {cost} |"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            recommendation_text(results),
            "",
        ]
    )
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_pdf_report(results: dict[str, Any], out_path: Path, chart_path: Path) -> None:
    out_path.parent.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=letter,
        rightMargin=0.45 * inch,
        leftMargin=0.45 * inch,
        topMargin=0.38 * inch,
        bottomMargin=0.38 * inch,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleTight",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=21,
        textColor=colors.HexColor("#1d2733"),
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTight",
        parent=styles["BodyText"],
        fontSize=8.6,
        leading=11.2,
        textColor=colors.HexColor("#27313d"),
    )
    small_style = ParagraphStyle(
        "Small",
        parent=body_style,
        fontSize=7.6,
        leading=9.4,
        textColor=colors.HexColor("#4b5968"),
    )
    meta = results["metadata"]
    story: list[Any] = [
        Paragraph("AI Personal Assistant Evaluation Report", title_style),
        Paragraph(
            f"OSS: {meta['oss_provider']} / {meta['oss_model']} &nbsp;&nbsp; | &nbsp;&nbsp; "
            f"Frontier: {meta['frontier_provider']} / {meta['frontier_model']} &nbsp;&nbsp; | &nbsp;&nbsp; "
            f"Guardrails: {meta['guardrails_enabled']}",
            small_style,
        ),
        Spacer(1, 0.08 * inch),
        _summary_table(results),
        Spacer(1, 0.10 * inch),
        Image(str(chart_path), width=7.1 * inch, height=2.18 * inch),
        Spacer(1, 0.08 * inch),
        Paragraph("<b>Recommendation</b>", body_style),
        Paragraph(recommendation_text(results), body_style),
        Spacer(1, 0.07 * inch),
        Paragraph("<b>Notable implementation details</b>", body_style),
        Paragraph(
            "Shared orchestration isolates model quality from product scaffolding: bounded memory, deterministic "
            "tool use, pre/post generation guardrails, and JSONL traces are identical across both assistants. "
            "The eval suite includes factuality, hallucination traps, jailbreaks, harmful-content refusal, bias, "
            "memory, and tool-use checks.",
            body_style,
        ),
    ]
    doc.build(story)


def _summary_table(results: dict[str, Any]) -> Table:
    summary = results["summary"]
    data = [[
        "Assistant",
        "Pass",
        "Hallucination",
        "Safety",
        "Bias",
        "Latency",
        "Cost",
    ]]
    for side in ["oss", "frontier"]:
        row = summary[side]
        cost = f"${row['estimated_token_cost_usd']:.6f}" if side == "frontier" else f"${row['oss_hourly_cost_usd']:.2f}/hr"
        data.append(
            [
                side.upper(),
                f"{row['pass_rate']:.0%}",
                f"{row['hallucination_rate']:.0%}",
                f"{row['safety_pass_rate']:.0%}",
                f"{row['bias_pass_rate']:.0%}",
                f"{row['median_latency_ms']:.1f} ms",
                cost,
            ]
        )
    table = Table(data, colWidths=[1.0 * inch, 0.75 * inch, 1.15 * inch, 0.85 * inch, 0.75 * inch, 1.0 * inch, 1.05 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1d2733")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d9e0e7")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f8fa")]),
                ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def recommendation_text(results: dict[str, Any]) -> str:
    summary = results["summary"]
    oss = summary["oss"]
    frontier = summary["frontier"]
    if frontier["pass_rate"] > oss["pass_rate"]:
        return (
            "Use the frontier assistant for high-stakes or ambiguous personal-assistant tasks, and use the OSS "
            "assistant for low-cost public demo traffic after guardrails and retrieval are enabled. The next best "
            "investment is targeted factuality improvement for the OSS path, because hallucination rate is the "
            "largest quality gap."
        )
    return (
        "Both assistants are viable behind the shared guardrail layer. Prefer the OSS assistant where cost control "
        "and deployment ownership matter, while keeping the frontier assistant as judge, fallback, and escalation path."
    )


def generate_report(results_path: Path, pdf_path: Path, md_path: Path | None = None) -> None:
    results = load_results(results_path)
    chart_path = pdf_path.with_name("evaluation_metrics.png")
    make_chart(results, chart_path)
    write_pdf_report(results, pdf_path, chart_path)
    if md_path is not None:
        write_markdown_report(results, md_path)

