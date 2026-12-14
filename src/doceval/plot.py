"""Generate publication-grade 2-panel comparison chart from committed real-inference metrics."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_overview_plot(metrics_path: Path, output_path: Path) -> Path:
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    pipes = m["pipelines"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "xtick.color": "#334155",
        "ytick.color": "#1E293B",
        "text.color": "#0F172A",
    })

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 6.6), gridspec_kw={"width_ratios": [1.12, 1.0]}
    )
    fig.patch.set_facecolor("#FFFFFF")

    labels = [
        "1.5B · Free JSON",
        "1.5B · GBNF Schema",
        "1.5B · GBNF + Gate",
        "3B · Free JSON",
        "3B · GBNF Schema",
        "3B · GBNF + Gate",
    ]
    y = np.arange(len(pipes))

    # ---- Panel A: Exact doc accuracy (28 clean docs) vs Unsafe trap auto-post rate (12 traps) ----
    clean_exact = [p["clean_doc_exact_rate"] * 100.0 for p in pipes]
    unsafe_traps = [p["unsafe_trap_autopost_rate"] * 100.0 for p in pipes]

    h = 0.36
    b1 = ax1.barh(y + h / 2, clean_exact, height=h, color="#0F766E", label="Clean docs: all 15/15 fields exact (%)", zorder=3)
    b2 = ax1.barh(y - h / 2, unsafe_traps, height=h, color="#DC2626", label="Cross-field traps auto-posted to ERP (% — lower is safer)", zorder=3)

    ax1.grid(axis="x", linestyle="--", alpha=0.4, color="#CBD5E1", zorder=0)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 130)
    ax1.set_xlabel("Percentage (%)", fontsize=9.8)
    ax1.set_title("A. Clean exactness (28 docs) vs unsafe trap auto-posts (12 traps)", fontsize=11.0, fontweight="bold", pad=28)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, 1.09),
        ncol=2,
        fontsize=8.1,
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#E2E8F0",
    )

    for bar, val, p in zip(b1, clean_exact, pipes):
        ax1.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}% ({p['clean_doc_exact_count']}/{p['clean_docs_count']})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#0F766E",
        )
    for bar, val, p in zip(b2, unsafe_traps, pipes):
        ax1.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}% ({p['unsafe_trap_autopost_count']}/{p['trap_total']})",
            va="center",
            ha="left",
            fontsize=8.6,
            fontweight="bold",
            color="#991B1B" if val > 0 else "#065F46",
        )

    # ---- Panel B: Auto-post precision vs median CPU latency (s/doc) ----
    lat_p50 = [p["p50_latency_s"] for p in pipes]
    prec = [p["autopost_safe_and_exact_precision"] * 100.0 for p in pipes]
    colors = ["#94A3B8", "#F59E0B", "#0F766E", "#64748B", "#D97706", "#1D4ED8"]
    markers = ["s", "D", "o", "s", "D", "o"]
    sizes = [85, 95, 135, 85, 95, 135]

    # Explicit non-overlapping label positions (dx, dy, ha)
    label_offsets = [
        (-0.25, -11.5, "center"),   # 0: 1.5B Free JSON
        (0.35, -3.0, "left"),       # 1: 1.5B GBNF Schema
        (-0.20, 8.5, "center"),     # 2: 1.5B GBNF + Gate
        (0.35, -8.0, "left"),       # 3: 3B Free JSON
        (0.35, -3.0, "left"),       # 4: 3B GBNF Schema
        (0.35, 6.0, "left"),        # 5: 3B GBNF + Gate
    ]

    for i, (lx, py, col, mk, sz, p) in enumerate(zip(lat_p50, prec, colors, markers, sizes, pipes)):
        ax2.scatter(lx, py, s=sz, color=col, marker=mk, edgecolor="#FFFFFF", linewidth=1.2, zorder=5)
        dx, dy, ha = label_offsets[i]
        ax2.annotate(
            f"{labels[i]}\n({lx:.2f}s · {py:.1f}%)",
            xy=(lx, py),
            xytext=(lx + dx, py + dy),
            ha=ha,
            va="center",
            fontsize=8.3,
            fontweight="bold" if p["cross_field_gate"] else "normal",
            color="#0F172A",
            arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.9),
            zorder=6,
        )

    ax2.grid(True, linestyle="--", alpha=0.38, color="#CBD5E1", zorder=0)
    ax2.set_ylim(25, 108)
    ax2.set_xlim(1.2, max(lat_p50) * 1.58)
    ax2.set_xlabel("Median CPU latency per document (seconds, llama.cpp Q4_K_M)", fontsize=9.8)
    ax2.set_ylabel("ERP auto-post precision (% safe & 15/15 exact)", fontsize=9.8)
    ax2.set_title("B. ERP auto-post safety & precision vs CPU latency", fontsize=11.0, fontweight="bold", pad=28)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    p1g = next(p for p in pipes if p["id"] == "qwen1.5b_gbnf_gated")
    p3g = next(p for p in pipes if p["id"] == "qwen3b_gbnf_gated")
    fig.suptitle(
        "Spanish business document extraction on CPU: Qwen2.5 1.5B vs 3B, GBNF schema & cross-field gate",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    footer = (
        f"40 synthetic Spanish SME documents (28 clean incl. 8 missing-field tests + 12 cross-field traps: math, dates, NIF/CIF/IBAN checksums, FX)\n"
        f"1.5B GGUF {p1g['gguf_size_mb']:.0f} MB (p50 {p1g['p50_latency_s']:.2f}s) vs 3B GGUF {p3g['gguf_size_mb']:.0f} MB (p50 {p3g['p50_latency_s']:.2f}s) · "
        f"100% local CPU, zero external APIs · Alejandro Montejo de Luna"
    )
    fig.text(
        0.5,
        0.014,
        footer,
        ha="center",
        va="bottom",
        fontsize=8.4,
        linespacing=1.4,
        color="#334155",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )

    plt.tight_layout(rect=[0.0, 0.088, 1.0, 0.935])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return output_path
