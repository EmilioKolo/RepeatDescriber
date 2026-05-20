#!/usr/bin/env python3

"""
repeatmasker_plots.py
---------------------
Parse RepeatMasker output files and produce publication-quality descriptive plots.

Supported input files:
  *.out          - main RepeatMasker tabular output
  *.tbl          - summary table (optional; used for genome-level stats)
  *.align        - alignment file (optional; parsed if present)

Usage:
  python repeatmasker_plots.py --input genome.fa.out [--tbl genome.fa.tbl] \
      [--outdir plots/] [--prefix ChrC] [--dpi 300]

Dependencies:
  pip install pandas matplotlib seaborn numpy
"""

import argparse
import math
import os
import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Aesthetic palette ────────────────────────────────────────────────────────
PALETTE = {
    "DNA":            "#E63946",
    "LINE":           "#457B9D",
    "SINE":           "#2A9D8F",
    "LTR":            "#E9C46A",
    "Satellite":      "#F4A261",
    "Simple_repeat":  "#A8DADC",
    "Low_complexity": "#6D6875",
    "RC":             "#B5838D",
    "rRNA":           "#81B29A",
    "snRNA":          "#F2CC8F",
    "Unknown":        "#BDBDBD",
    "Other":          "#9E9E9E",
}

FONT = {"family": "DejaVu Sans", "size": 11}
matplotlib.rc("font", **FONT)
matplotlib.rc("axes", titlesize=13, labelsize=11, linewidth=0.8)
matplotlib.rc("xtick", labelsize=9)
matplotlib.rc("ytick", labelsize=9)
matplotlib.rc("legend", fontsize=9, framealpha=0.85)
matplotlib.rc("figure", dpi=150)

# ── Repeat class hierarchy ───────────────────────────────────────────────────
BROAD_CLASS_MAP = {
    r"^DNA":            "DNA",
    r"^LINE":           "LINE",
    r"^SINE":           "SINE",
    r"^LTR":            "LTR",
    r"^Satellite":      "Satellite",
    r"^Simple_repeat":  "Simple_repeat",
    r"^Low_complexity": "Low_complexity",
    r"^RC":             "RC",
    r"^rRNA":           "rRNA",
    r"^snRNA":          "snRNA",
    r"^Unknown":        "Unknown",
}


def broad_class(repclass: str) -> str:
    for pattern, broad in BROAD_CLASS_MAP.items():
        if re.match(pattern, repclass, re.IGNORECASE):
            return broad
    return "Other"


# ═══════════════════════════════════════════════════════════════════════════
# 1. PARSERS
# ═══════════════════════════════════════════════════════════════════════════

def parse_out(path: str) -> pd.DataFrame:
    """Parse RepeatMasker *.out file into a tidy DataFrame."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip()
            # Skip header/blank lines
            if not line or line.startswith("   SW") or line.startswith("score"):
                continue
            parts = line.split()
            if len(parts) < 15:
                continue
            try:
                sw_score    = int(parts[0])
                pct_div     = float(parts[1])
                pct_del     = float(parts[2])
                pct_ins     = float(parts[3])
                query_seq   = parts[4]
                q_begin     = int(parts[5])
                q_end       = int(parts[6])
                # parts[7] = q_left  (in parentheses)
                strand      = "-" if parts[8] == "C" else "+"
                rep_name    = parts[9]
                rep_class   = parts[10]   # class/family
                # parts[11-13] = repeat coords
                rep_id      = int(parts[14]) if parts[14].isdigit() else 0
            except (ValueError, IndexError):
                continue

            if "/" in rep_class:
                rep_class_broad, rep_family = rep_class.split("/", 1)
            else:
                rep_class_broad = rep_class
                rep_family = rep_class

            length = q_end - q_begin + 1
            rows.append({
                "sw_score":    sw_score,
                "pct_div":     pct_div,
                "pct_del":     pct_del,
                "pct_ins":     pct_ins,
                "query_seq":   query_seq,
                "q_begin":     q_begin,
                "q_end":       q_end,
                "strand":      strand,
                "rep_name":    rep_name,
                "rep_class":   rep_class_broad,
                "rep_family":  rep_family,
                "rep_id":      rep_id,
                "length":      length,
                "broad_class": broad_class(rep_class_broad),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("[ERROR] No repeats parsed. Check that the .out file is valid.")
    print(f"[INFO] Parsed {len(df):,} repeat annotations from {path}")
    return df


def parse_tbl(path: str) -> dict:
    """Extract genome-level stats from RepeatMasker *.tbl file."""
    stats = {}
    if not path or not os.path.exists(path):
        return stats
    with open(path) as fh:
        for line in fh:
            m = re.match(r"total length:\s+([\d,]+)", line, re.I)
            if m:
                stats["genome_length"] = int(m.group(1).replace(",", ""))
            m = re.match(r"sequences:\s+(\d+)", line, re.I)
            if m:
                stats["sequences"] = int(m.group(1))
            m = re.match(r"total masked:\s+([\d,]+)\s+bp\s+\(([\d.]+)%\)", line, re.I)
            if m:
                stats["masked_bp"]  = int(m.group(1).replace(",", ""))
                stats["masked_pct"] = float(m.group(2))
    return stats


# ═══════════════════════════════════════════════════════════════════════════
# 2. PLOT FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def color_for(cls: str) -> str:
    return PALETTE.get(cls, "#9E9E9E")


def save(fig, outdir: Path, name: str, dpi: int):
    p = outdir / name
    fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"  → saved {p}")
    plt.close(fig)


# ── Plot 1: Pie / donut – composition by broad class ────────────────────────
def plot_composition_donut(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    counts = df.groupby("broad_class")["length"].sum().sort_values(ascending=False)
    colors = [color_for(c) for c in counts.index]

    fig, ax = plt.subplots(figsize=(7, 7), facecolor="#FAFAFA")
    wedges, texts, autotexts = ax.pie(
        counts.values,
        labels=None,
        colors=colors,
        autopct=lambda p: f"{p:.1f}%" if p > 2 else "",
        pctdistance=0.78,
        startangle=90,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=1.5),
    )
    for at in autotexts:
        at.set_fontsize(8)
        at.set_color("black")

    ax.legend(
        wedges,
        [f"{c}  ({v:,.0f} bp)" for c, v in zip(counts.index, counts.values)],
        title="Repeat class",
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=True,
    )
    ax.set_title(f"{prefix} – Repeat composition by class (total bp)", pad=14)
    save(fig, outdir, f"{prefix}_01_composition_donut.png", dpi)


# ── Plot 2: Horizontal bar – element counts & bp per class ──────────────────
def plot_class_bar(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    grp = (df.groupby("broad_class")
             .agg(count=("rep_id", "count"), total_bp=("length", "sum"))
             .sort_values("total_bp", ascending=True))

    fig, axes = plt.subplots(1, 2, figsize=(12, max(4, len(grp) * 0.55 + 1)),
                             facecolor="#FAFAFA")
    colors = [color_for(c) for c in grp.index]

    for ax, col, label in zip(
            axes,
            ["count", "total_bp"],
            ["Number of elements", "Total length (bp)"]):
        bars = ax.barh(grp.index, grp[col], color=colors, edgecolor="white",
                       linewidth=0.6, height=0.7)
        ax.set_xlabel(label)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{int(x):,}"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(label, fontsize=11)
        for bar, val in zip(bars, grp[col]):
            ax.text(val * 1.01, bar.get_y() + bar.get_height() / 2,
                    f"{int(val):,}", va="center", fontsize=8)

    fig.suptitle(f"{prefix} – Repeat elements per class", y=1.01, fontsize=13)
    fig.tight_layout()
    save(fig, outdir, f"{prefix}_02_class_bar.png", dpi)


# ── Plot 3: Genome-wide density karyoplot ───────────────────────────────────
def plot_genomic_density(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int,
                         bin_size: int = 10_000):
    seqs = df["query_seq"].unique()
    fig, axes = plt.subplots(len(seqs), 1,
                             figsize=(14, 2.5 * len(seqs) + 1),
                             facecolor="#FAFAFA", squeeze=False)

    for ax, seq in zip(axes[:, 0], sorted(seqs)):
        sub = df[df["query_seq"] == seq].copy()
        chrom_len = sub["q_end"].max()
        bins = np.arange(0, chrom_len + bin_size, bin_size)
        bottom = np.zeros(len(bins) - 1)

        for cls in df["broad_class"].unique():
            s = sub[sub["broad_class"] == cls]
            if s.empty:
                continue
            counts, _ = np.histogram(s["q_begin"], bins=bins)
            ax.bar(bins[:-1] / 1e6, counts, width=bin_size / 1e6,
                   bottom=bottom, color=color_for(cls), label=cls,
                   align="edge", linewidth=0)
            bottom += counts

        ax.set_ylabel("Elements / bin", fontsize=8)
        ax.set_title(seq, fontsize=9, loc="left", pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, chrom_len / 1e6)

    axes[-1, 0].set_xlabel("Genomic position (Mbp)")

    # Shared legend
    handles = [mpatches.Patch(color=color_for(c), label=c)
               for c in df["broad_class"].unique()]
    fig.legend(handles=handles, title="Class", loc="center right",
               bbox_to_anchor=(1.12, 0.5), frameon=True, fontsize=8)
    fig.suptitle(f"{prefix} – Repeat density along the genome "
                 f"(bin = {bin_size//1000} kb)", fontsize=13)
    fig.tight_layout()
    save(fig, outdir, f"{prefix}_03_genomic_density.png", dpi)


# ── Plot 4: Divergence distribution (Kimura 2-parameter proxy) ──────────────
def plot_divergence(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    top_classes = (df.groupby("broad_class")["length"].sum()
                    .sort_values(ascending=False).index.tolist())[:8]
    sub = df[df["broad_class"].isin(top_classes)].copy()

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#FAFAFA")
    bins = np.arange(0, 55, 1)

    for cls in top_classes:
        s = sub[sub["broad_class"] == cls]["pct_div"].dropna()
        if len(s) < 5:
            continue
        counts, edges = np.histogram(s, bins=bins)
        centers = (edges[:-1] + edges[1:]) / 2
        ax.fill_between(centers, counts, alpha=0.35, color=color_for(cls))
        ax.plot(centers, counts, lw=1.5, color=color_for(cls), label=cls)

    ax.set_xlabel("Divergence from consensus (% substitutions)")
    ax.set_ylabel("Number of elements")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Class", frameon=True)
    ax.set_title(f"{prefix} – Repeat age landscape (divergence distribution)", pad=10)
    save(fig, outdir, f"{prefix}_04_divergence_landscape.png", dpi)


# ── Plot 5: Length distribution violin / box ─────────────────────────────────
def plot_length_violin(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    top = (df.groupby("broad_class")["length"].sum()
             .sort_values(ascending=False).index.tolist())[:8]
    sub = df[df["broad_class"].isin(top)].copy()
    sub["log10_len"] = np.log10(sub["length"].clip(lower=1))

    order = (sub.groupby("broad_class")["log10_len"].median()
               .sort_values(ascending=False).index.tolist())

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#FAFAFA")
    palette = {c: color_for(c) for c in order}
    sns.violinplot(data=sub, x="broad_class", y="log10_len",
                   order=order, palette=palette,
                   inner="quartile", linewidth=0.8,
                   cut=0, ax=ax)
    ax.set_xlabel("Repeat class")
    ax.set_ylabel("log₁₀(element length, bp)")
    ax.set_title(f"{prefix} – Element length distribution by class", pad=10)
    ax.spines[["top", "right"]].set_visible(False)

    # Add n labels
    for i, cls in enumerate(order):
        n = (sub["broad_class"] == cls).sum()
        ax.text(i, ax.get_ylim()[0] - 0.07, f"n={n:,}",
                ha="center", fontsize=7.5, color="grey")

    save(fig, outdir, f"{prefix}_05_length_violin.png", dpi)


# ── Plot 6: Top-N repeat families (bubble chart) ─────────────────────────────
def plot_top_families(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int,
                      top_n: int = 25):
    grp = (df.groupby(["rep_name", "broad_class"])
             .agg(count=("length", "count"), total_bp=("length", "sum"),
                  mean_div=("pct_div", "mean"))
             .reset_index()
             .sort_values("total_bp", ascending=False)
             .head(top_n))

    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#FAFAFA")
    scatter = ax.scatter(
        grp["count"], grp["total_bp"] / 1e3,
        c=[color_for(c) for c in grp["broad_class"]],
        s=grp["mean_div"] * 18 + 30,
        alpha=0.8, edgecolors="white", linewidths=0.7,
    )

    for _, row in grp.iterrows():
        ax.annotate(row["rep_name"],
                    (row["count"], row["total_bp"] / 1e3),
                    fontsize=7, ha="left", va="bottom",
                    xytext=(3, 3), textcoords="offset points")

    ax.set_xlabel("Number of elements")
    ax.set_ylabel("Total length (kb)")
    ax.set_title(f"{prefix} – Top {top_n} repeat families\n"
                 "(bubble size ∝ mean divergence)", pad=10)
    ax.spines[["top", "right"]].set_visible(False)

    # Class legend
    seen = {}
    for _, row in grp.iterrows():
        if row["broad_class"] not in seen:
            seen[row["broad_class"]] = mpatches.Patch(
                color=color_for(row["broad_class"]), label=row["broad_class"])
    ax.legend(handles=list(seen.values()), title="Class",
              loc="upper left", frameon=True, fontsize=8)

    save(fig, outdir, f"{prefix}_06_top_families_bubble.png", dpi)


# ── Plot 7: Strand bias per class ────────────────────────────────────────────
def plot_strand_bias(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    grp = (df.groupby(["broad_class", "strand"])["length"]
             .count().unstack(fill_value=0).reset_index())
    if "+" not in grp.columns:
        grp["+"] = 0
    if "-" not in grp.columns:
        grp["-"] = 0
    grp["total"] = grp["+"] + grp["-"]
    grp = grp[grp["total"] > 0].copy()
    grp["plus_pct"]  = grp["+"] / grp["total"] * 100
    grp["minus_pct"] = grp["-"] / grp["total"] * 100
    grp = grp.sort_values("total", ascending=False)

    fig, ax = plt.subplots(figsize=(9, max(3, len(grp) * 0.6 + 1)),
                           facecolor="#FAFAFA")
    y = np.arange(len(grp))
    ax.barh(y, grp["plus_pct"],  color="#4CC9F0", label="+ strand", height=0.6)
    ax.barh(y, -grp["minus_pct"], color="#F72585", label="− strand", height=0.6)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(grp["broad_class"])
    ax.set_xlabel("← (−) strand  |  (+) strand →")
    ax.set_title(f"{prefix} – Strand bias by repeat class", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    # Format x ticks as absolute %
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{abs(x):.0f}%"))

    fig.tight_layout()
    save(fig, outdir, f"{prefix}_07_strand_bias.png", dpi)


# ── Plot 8: SW score vs divergence scatter (density) ─────────────────────────
def plot_score_vs_divergence(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    sub = df.sample(min(len(df), 5000), random_state=42).copy()

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#FAFAFA")

    top_cls = (sub.groupby("broad_class")["length"].sum()
               .sort_values(ascending=False).index[:6])

    for cls in top_cls:
        s = sub[sub["broad_class"] == cls]
        ax.scatter(s["pct_div"], s["sw_score"],
                   c=color_for(cls), label=cls,
                   alpha=0.45, s=18, edgecolors="none")

    ax.set_xlabel("Divergence from consensus (%)")
    ax.set_ylabel("Smith-Waterman score")
    ax.set_title(f"{prefix} – SW score vs. divergence\n"
                 f"(random sample of ≤5,000 elements)", pad=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Class", frameon=True, fontsize=8, markerscale=1.5)
    save(fig, outdir, f"{prefix}_08_score_vs_divergence.png", dpi)


# ── Plot 9: Heatmap – families × divergence bins ─────────────────────────────
def plot_family_divergence_heatmap(df: pd.DataFrame, outdir: Path, prefix: str,
                                   dpi: int, top_n: int = 20):
    top_fam = (df.groupby("rep_name")["length"].sum()
               .sort_values(ascending=False).head(top_n).index)
    sub = df[df["rep_name"].isin(top_fam)].copy()
    sub["div_bin"] = pd.cut(sub["pct_div"], bins=range(0, 55, 5),
                            labels=[f"{i}-{i+5}" for i in range(0, 50, 5)])
    pivot = (sub.groupby(["rep_name", "div_bin"], observed=True)["length"]
               .count().unstack(fill_value=0))
    pivot = pivot.loc[top_fam]

    fig, ax = plt.subplots(figsize=(12, max(5, len(top_fam) * 0.45 + 1)),
                           facecolor="#FAFAFA")
    cmap = LinearSegmentedColormap.from_list(
        "rm", ["#FFFFFF", "#FFC8A2", "#E63946"], N=256)
    sns.heatmap(pivot, ax=ax, cmap=cmap, linewidths=0.3,
                linecolor="#EEEEEE",
                cbar_kws={"label": "Element count", "shrink": 0.6})
    ax.set_xlabel("Divergence bin (%)")
    ax.set_ylabel("Repeat family")
    ax.set_title(f"{prefix} – Family × divergence heatmap (top {top_n} families)",
                 pad=10)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
    fig.tight_layout()
    save(fig, outdir, f"{prefix}_09_family_divergence_heatmap.png", dpi)


# ── Plot 10: Summary stats table (text figure) ──────────────────────────────
def plot_summary_table(df: pd.DataFrame, tbl_stats: dict,
                       outdir: Path, prefix: str, dpi: int):
    grp = (df.groupby("broad_class")
             .agg(
                 elements=("length", "count"),
                 total_bp=("length", "sum"),
                 mean_len=("length", "mean"),
                 median_div=("pct_div", "median"),
             )
             .sort_values("total_bp", ascending=False)
             .reset_index())
    grp["mean_len"]  = grp["mean_len"].round(0).astype(int)
    grp["median_div"] = grp["median_div"].round(1)

    col_labels = ["Class", "Elements", "Total bp", "Mean len (bp)", "Median div (%)"]
    cell_data = [
        [row["broad_class"],
         f"{row['elements']:,}",
         f"{row['total_bp']:,}",
         f"{row['mean_len']:,}",
         f"{row['median_div']}"]
        for _, row in grp.iterrows()
    ]

    fig_h = max(3, len(grp) * 0.4 + 2.5)
    fig, ax = plt.subplots(figsize=(11, fig_h), facecolor="#FAFAFA")
    ax.axis("off")

    tbl = ax.table(
        cellText=cell_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Header styling
    for j in range(len(col_labels)):
        tbl[(0, j)].set_facecolor("#2C3E50")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")

    # Row shading
    for i in range(1, len(cell_data) + 1):
        cls_name = cell_data[i - 1][0]
        c = color_for(cls_name)
        for j in range(len(col_labels)):
            tbl[(i, j)].set_facecolor(c + "40")  # 25% alpha hex

    title = f"{prefix} – RepeatMasker Summary Table"
    if tbl_stats.get("genome_length"):
        title += (f"\nGenome: {tbl_stats['genome_length']:,} bp  |  "
                  f"Masked: {tbl_stats.get('masked_pct', '?')}%")
    ax.set_title(title, fontsize=12, pad=16)
    save(fig, outdir, f"{prefix}_00_summary_table.png", dpi)


# ── Plot 10b: Linear sequence map – repetitive & low-complexity regions ──────
def plot_sequence_map(df: pd.DataFrame, outdir: Path, prefix: str, dpi: int):
    """
    Classic RepeatMasker linear map: one horizontal track per sequence,
    coloured spans drawn for every annotated repeat element at its exact
    genomic coordinates.  Low-complexity and Simple_repeat elements are
    rendered on a separate sub-track so they remain visible beneath the
    other classes.
    """
    seqs = sorted(df["query_seq"].unique())
    n_seqs = len(seqs)

    # Two sub-tracks per sequence: [0] repeats, [1] low-complexity/simple
    TRACK_H   = 0.30   # height of each sub-track (axes fraction-like units)
    GAP       = 0.12   # gap between sequences
    SEQ_BLOCK = TRACK_H * 2 + 0.06  # total height per sequence

    fig_h = max(2.5, n_seqs * (SEQ_BLOCK + GAP) + 1.2)
    fig, ax = plt.subplots(figsize=(16, fig_h), facecolor="#F7F7F7")
    ax.set_facecolor("#F7F7F7")
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_yticks([])

    LOW_CLASSES = {"Simple_repeat", "Low_complexity"}

    y_cursor = fig_h - 1.0  # start near top, step downward

    ytick_pos, ytick_lab = [], []

    for seq in seqs:
        sub = df[df["query_seq"] == seq]
        chrom_len = sub["q_end"].max()

        y_repeat  = y_cursor
        y_lowcomp = y_cursor - TRACK_H - 0.04

        # Grey backbone for both tracks
        for y in (y_repeat, y_lowcomp):
            ax.barh(y, chrom_len, left=0, height=TRACK_H * 0.35,
                    color="#CCCCCC", align="center", zorder=1)

        # Draw each element as a coloured rectangle
        for _, row in sub.iterrows():
            cls  = row["broad_class"]
            col  = color_for(cls)
            y    = y_lowcomp if cls in LOW_CLASSES else y_repeat
            ax.barh(y, row["length"], left=row["q_begin"],
                    height=TRACK_H * 0.90,
                    color=col, align="center",
                    linewidth=0, zorder=2, alpha=0.85)

        # Sub-track labels (right side)
        ax.text(chrom_len * 1.005, y_repeat,   "repeats",      va="center",
                fontsize=7, color="#555555")
        ax.text(chrom_len * 1.005, y_lowcomp,  "low-complex",  va="center",
                fontsize=7, color="#555555")

        # Sequence name (left side)
        ytick_pos.append((y_repeat + y_lowcomp) / 2)
        ytick_lab.append(seq)

        # Scale bar (bottom of each sequence block)
        scale_unit = 10 ** int(math.log10(chrom_len / 5))
        ax.annotate("", xy=(scale_unit, y_lowcomp - TRACK_H * 0.65),
                    xytext=(0, y_lowcomp - TRACK_H * 0.65),
                    arrowprops=dict(arrowstyle="|-|", color="#333333", lw=1.0))
        ax.text(scale_unit / 2, y_lowcomp - TRACK_H * 0.8,
                f"{scale_unit:,} bp", ha="center", fontsize=7, color="#333333")

        y_cursor -= SEQ_BLOCK + GAP

    # x-axis
    x_max = df["q_end"].max()
    ax.set_xlim(0, x_max * 1.12)
    ax.set_ylim(y_cursor, fig_h - 0.5)
    ax.xaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.set_xlabel("Position (bp)", labelpad=6)
    ax.tick_params(axis="x", labelsize=8)

    # Sequence name labels on left y-axis
    ax.set_yticks(ytick_pos)
    ax.set_yticklabels(ytick_lab, fontsize=9, fontweight="bold")
    ax.yaxis.set_tick_params(length=0)

    # Legend
    all_classes = df["broad_class"].unique()
    handles = [mpatches.Patch(color=color_for(c), label=c) for c in
               sorted(all_classes, key=lambda c: df.groupby("broad_class")["length"]
                      .sum().get(c, 0), reverse=True)]
    ax.legend(handles=handles, title="Class", loc="upper right",
              bbox_to_anchor=(1.0, 1.01), frameon=True, fontsize=8,
              ncol=max(1, len(handles) // 7 + 1))

    ax.set_title(f"{prefix} – Linear repeat map (full sequence length)",
                 fontsize=13, pad=12)
    fig.tight_layout()
    save(fig, outdir, f"{prefix}_10_linear_sequence_map.png", dpi)


# ═══════════════════════════════════════════════════════════════════════════
# 3. MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Parse RepeatMasker output and generate descriptive plots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", "-i", required=True,
                        help="RepeatMasker *.out file")
    parser.add_argument("--tbl", "-t", default=None,
                        help="RepeatMasker *.tbl file (optional)")
    parser.add_argument("--outdir", "-o", default="rm_plots",
                        help="Output directory for plots")
    parser.add_argument("--prefix", "-p", default="ChrC",
                        help="Prefix for output filenames & plot titles")
    parser.add_argument("--dpi", "-d", type=int, default=300,
                        help="Figure DPI")
    parser.add_argument("--binsize", "-b", type=int, default=10_000,
                        help="Bin size (bp) for genomic density plot")
    parser.add_argument("--top-n", "-n", type=int, default=25,
                        help="Top-N families for bubble & heatmap plots")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Parsing {args.input} ...")
    df = parse_out(args.input)

    tbl_stats = parse_tbl(args.tbl) if args.tbl else {}

    print("[INFO] Generating plots ...")
    plot_summary_table(df, tbl_stats, outdir, args.prefix, args.dpi)
    plot_composition_donut(df, outdir, args.prefix, args.dpi)
    plot_class_bar(df, outdir, args.prefix, args.dpi)
    plot_genomic_density(df, outdir, args.prefix, args.dpi, bin_size=args.binsize)
    plot_divergence(df, outdir, args.prefix, args.dpi)
    plot_length_violin(df, outdir, args.prefix, args.dpi)
    plot_top_families(df, outdir, args.prefix, args.dpi, top_n=args.top_n)
    plot_strand_bias(df, outdir, args.prefix, args.dpi)
    plot_score_vs_divergence(df, outdir, args.prefix, args.dpi)
    plot_family_divergence_heatmap(df, outdir, args.prefix, args.dpi, top_n=args.top_n)
    plot_sequence_map(df, outdir, args.prefix, args.dpi)

    print(f"\n[DONE] All plots saved to: {outdir}/")
    print("       Files prefixed with numbers reflect recommended viewing order.")


if __name__ == "__main__":
    main()