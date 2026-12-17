
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--table", required=True)
    parser.add_argument("--scaling", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument(
        "--out",
        default="reviewer_runtime_improved"
    )

    args = parser.parse_args()

    table = pd.read_csv(args.table)

    scaling = pd.read_csv(
        args.scaling
    ).sort_values(
        "num_nodes_per_source_N"
    ).reset_index(drop=True)

    with open(args.metadata, "r") as f:
        metadata = json.load(f)

    # Figure layout
    fig = plt.figure(
        figsize=(17.5, 7.2),
        constrained_layout=False
    )

    gs = fig.add_gridspec(
        1, 3,
        width_ratios=[1.25, 0.82, 1.75],
        left=0.065,
        right=0.985,
        top=0.85,
        bottom=0.30,
        wspace=0.42
    )

    ax_major = fig.add_subplot(gs[0, 0])
    ax_minor = fig.add_subplot(gs[0, 1])
    ax_scale = fig.add_subplot(gs[0, 2])

    fig.suptitle(
        "Inference-time analysis of the proposed method",
        fontsize=17,
        y=0.96
    )

    # ==================================
    # (a) Dominant computation stages
    # ==================================

    major_keys = [
        "Graph construction + tile encoding",
        "Graph traversal",
        "Other neural-network inference"
    ]

    major_labels = [
        "Graph construction\n+ tile encoding",
        "Graph traversal",
        "Other neural-network\ninference"
    ]

    major = table.set_index("Stage").loc[major_keys]

    means = major["Mean_ms"].to_numpy()
    stds = major["Std_ms"].to_numpy()
    shares = major["Share_pct"].to_numpy()

    yy = np.arange(len(major_keys))

    ax_major.barh(
        yy,
        means,
        xerr=stds,
        height=0.58,
        capsize=3
    )

    ax_major.set_yticks(
        yy,
        major_labels,
        fontsize=9.5
    )

    ax_major.invert_yaxis()

    ax_major.set_xlim(
        0,
        (means + stds).max() * 1.32
    )

    ax_major.set_xlabel(
        "Mean latency (ms)",
        fontsize=10
    )

    ax_major.set_title(
        "(a) Dominant computation stages",
        fontsize=12,
        pad=12
    )

    ax_major.grid(
        axis="x",
        alpha=0.25
    )

    ax_major.set_axisbelow(True)

    for y, mean, share in zip(
        yy, means, shares
    ):
        ax_major.text(
            mean + means.max() * 0.035,
            y,
            f"{mean:,.2f} ms ({share:.2f}%)",
            va="center",
            ha="left",
            fontsize=9
        )

    total = float(
        table.loc[
            table["Stage"] == "Full computation",
            "Mean_ms"
        ].iloc[0]
    )

    ax_major.text(
        0.98,
        0.04,
        f"End-to-end compute: {total/1000:.3f} s",
        transform=ax_major.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5
    )

    # ==================================
    # (b) Transfer and reconstruction
    # ==================================

    minor_keys = [
        "Input transfer",
        "Reconstruction (including output D2H)"
    ]

    minor_labels = [
        "Input transfer\n(CPU to GPU)",
        "Reconstruction\n(incl. output D2H)"
    ]

    minor = table.set_index("Stage").loc[minor_keys]

    means = minor["Mean_ms"].to_numpy()
    stds = minor["Std_ms"].to_numpy()
    shares = minor["Share_pct"].to_numpy()

    yy = np.arange(len(minor_keys))

    ax_minor.barh(
        yy,
        means,
        xerr=stds,
        height=0.52,
        capsize=3
    )

    ax_minor.set_yticks(
        yy,
        minor_labels,
        fontsize=9
    )

    ax_minor.invert_yaxis()

    ax_minor.set_xlim(
        0,
        (means + stds).max() * 1.85
    )

    ax_minor.set_xlabel(
        "Mean latency (ms)",
        fontsize=10
    )

    ax_minor.set_title(
        "(b) Transfer and reconstruction",
        fontsize=12,
        pad=12
    )

    ax_minor.grid(
        axis="x",
        alpha=0.25
    )

    ax_minor.set_axisbelow(True)

    for y, mean, share in zip(
        yy, means, shares
    ):
        ax_minor.text(
            mean + means.max() * 0.05,
            y,
            f"{mean:.2f} ms\n({share:.2f}%)",
            va="center",
            ha="left",
            fontsize=9
        )

    # ==================================
    # (c) Runtime versus graph size
    # ==================================

    x = scaling[
        "num_nodes_per_source_N"
    ].to_numpy(dtype=float)

    series = [
        ("input_h2d_ms_mean", "Input transfer"),
        (
            "graph_build_ms_mean",
            "Graph construction + tile encoding"
        ),
        (
            "graph_traversal_ms_mean",
            "Graph traversal"
        ),
        (
            "neural_ms_mean",
            "Other neural-network inference"
        ),
        (
            "reconstruction_ms_mean",
            "Reconstruction (incl. output D2H)"
        ),
        (
            "full_ms_mean",
            "Full computation"
        )
    ]

    for col, label in series:

        y = scaling[col].to_numpy(dtype=float)

        if label == "Full computation":

            ax_scale.plot(
                x, y,
                marker="o",
                linewidth=2.2,
                linestyle="--",
                markersize=6,
                label=label
            )

        else:

            ax_scale.plot(
                x, y,
                marker="o",
                linewidth=1.7,
                markersize=5,
                label=label
            )

    # Linear X, logarithmic Y
    ax_scale.set_yscale("log")

    ax_scale.set_xlim(
        x.min() - 90,
        x.max() + 90
    )

    ax_scale.set_xticks(x)

    ax_scale.set_xticklabels([
        f"{int(v):,}" for v in x
    ])

    ax_scale.set_xlabel(
        "Hypergraph nodes per source image, N",
        fontsize=10
    )

    ax_scale.set_ylabel(
        "Mean runtime (ms, logarithmic scale)",
        fontsize=10
    )

    ax_scale.set_title(
        "(c) Runtime versus graph size (single pair)",
        fontsize=12,
        pad=12
    )

    ax_scale.grid(
        which="major",
        alpha=0.28
    )

    ax_scale.grid(
        which="minor",
        alpha=0.12
    )

    ax_scale.set_axisbelow(True)

    ax_scale.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        fontsize=7.7,
        frameon=True,
        columnspacing=1.0,
        handlelength=2.0
    )

    # ==================================
    # Footer and export
    # ==================================

    footer = (
        f"Stage bars: mean ± SD across "
        f"{metadata['pairs']} Lytro pairs "
        f"({metadata['repeats']} repeats/pair); "
        f"GPU: {metadata['gpu']}. "
        "Scaling: one representative image pair resized "
        "to four input sizes (10 repeats/size). "
        "File decoding and disk writing are excluded."
    )

    fig.text(
        0.065,
        0.055,
        footer,
        ha="left",
        va="center",
        fontsize=8.5,
        wrap=True
    )

    out = Path(args.out)

    fig.savefig(
        out.with_suffix(".png"),
        dpi=400,
        bbox_inches="tight"
    )

    fig.savefig(
        out.with_suffix(".pdf"),
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", out.with_suffix(".png"))
    print("Saved:", out.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
