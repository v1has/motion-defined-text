"""Generate reader-facing evaluation visualizations in results/ from published artifacts."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch

from classical import classical
from evaluate import load_models
from stimulus import sample

PAPER = "#FAF9F5"
INK = "#181714"
MUTED = "#625E57"
RULE = "#DEDAD0"
FRAME_BORDER = "#C8C3B8"

MODEL_COLORS = {
    "static": "#7A766E",
    "cnn3d": "#0F766E",
    "convlstm": "#A85C10",
    "classical": "#2B4C7E",
    "ground_truth": "#3D3A35",
}

MODEL_LABELS = {
    "static": "Static CNN",
    "cnn3d": "3D CNN",
    "convlstm": "ConvLSTM",
    "classical": "Classical shift-subtract",
    "ground_truth": "Ground truth",
}


def setup_style():
    mpl.rcParams.update({
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
    })


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=RULE, linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def plot_generalization_and_prefixes(metrics_data, out_dir):
    summaries = {
        (r["condition"], r["input"], r["model"]): r["iou"]["mean"]
        for r in metrics_data["summaries"]
    }

    conditions = [
        ("New\nstrings", "standard", "ordered8"),
        ("New\ndots", "reseed", "ordered8"),
        ("DejaVu\nSerif", "font", "ordered8"),
        ("STIX\nGeneral", "stix", "ordered8"),
        ("3 px/fr\nspeed", "speed", "ordered8"),
        ("4 px/fr\nspeed", "speed4", "ordered8"),
        ("Shuffled\nframes", "standard", "shuffled"),
    ]
    models = ["static", "cnn3d", "convlstm", "classical"]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(13.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )
    fig.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.14, wspace=0.22)

    x = np.arange(len(conditions))
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(models))

    for off, m in zip(offsets, models):
        vals = [summaries[(cond, inp, m)] for _, cond, inp in conditions]
        bars = ax_l.bar(
            x + off, vals, width=bar_w, color=MODEL_COLORS[m], label=MODEL_LABELS[m], edgecolor="none"
        )
        for bar, val in zip(bars, vals):
            ax_l.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.015,
                f"{val:.2f}" if val < 0.1 else f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                rotation=90,
                color=INK,
            )

    prior_std = summaries[("standard", "ordered8", "prior")]
    ax_l.axhline(
        prior_std,
        color=MUTED,
        linestyle="--",
        linewidth=1.2,
        zorder=2,
        label=f"Location prior ({prior_std:.3f})",
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([c[0] for c in conditions], fontsize=8.8)
    ax_l.set_ylim(0, 0.94)
    ax_l.set_ylabel("Mean foreground IoU (n = 160)")
    ax_l.set_title("Generalization across fonts, speeds, and frame order", loc="left", pad=10)
    style_axes(ax_l)

    frames = np.arange(1, 9)
    inputs = [f"prefix{k}" for k in range(1, 8)] + ["ordered8"]
    for m in models:
        vals = [summaries[("standard", inp, m)] for inp in inputs]
        ax_r.plot(
            frames,
            vals,
            marker="o",
            markersize=5.2,
            linewidth=2.1,
            color=MODEL_COLORS[m],
            label=MODEL_LABELS[m],
        )

    ax_r.axhline(0.60, color=RULE, linestyle=":", linewidth=1.3)
    ax_r.text(8.05, 0.605, "0.60 IoU", ha="right", va="bottom", fontsize=8, color=MUTED)

    callouts = [
        ("Classical: 0.635\n(2 frames)", (2, summaries[("standard", "prefix2", "classical")]), (1.6, 0.77)),
        ("3D CNN: 0.620\n(3 frames)", (3, summaries[("standard", "prefix3", "cnn3d")]), (3.3, 0.50)),
        ("ConvLSTM: 0.661\n(5 frames)", (5, summaries[("standard", "prefix5", "convlstm")]), (5.3, 0.41)),
    ]
    for text, xy, xytext in callouts:
        ax_r.annotate(
            text,
            xy=xy,
            xytext=xytext,
            fontsize=8.0,
            color=INK,
            ha="left",
            va="center",
            arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.9, "shrinkA": 2, "shrinkB": 4},
        )

    ax_r.set_xticks(frames)
    ax_r.set_xlim(0.75, 8.25)
    ax_r.set_ylim(-0.02, 0.88)
    ax_r.set_xlabel("Prefix length (frames out of 8)")
    ax_r.set_ylabel("Mean foreground IoU")
    ax_r.set_title("Temporal evidence accumulation", loc="left", pad=10)
    style_axes(ax_r)

    handles, labels = ax_l.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.955),
        ncol=5,
        frameon=False,
        fontsize=8.9,
    )
    fig.suptitle(
        "Mask Reconstruction: Temporal Models Learn Appearance Over Motion Speed",
        x=0.06,
        y=0.995,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
    )

    out_path = out_dir / "generalization_and_prefixes.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def lookup_summary(rows, **filters):
    for row in rows:
        if all(row.get(k) == v for k, v in filters.items()):
            return row
    raise KeyError(f"Missing summary matching {filters}")


def plot_recognition_benchmark(metrics_data, ocr_data, str_data, tmpl_data, ctc_data, out_dir):
    sel_pri = ocr_data["selected_primary"]
    sel_sec = ocr_data["selected_secondary"]
    sel_p = str_data["selected_parseq"]
    sel_s = str_data["selected_svtrv2"]

    recognisers = [
        ("Tesseract\n(psm 7)", ocr_data["summaries"], {"role": "secondary", "engine": sel_sec["engine"], "pipeline": sel_sec["pipeline"], "condition": "standard", "input": "ordered8"}),
        ("EasyOCR\n(recognize)", ocr_data["summaries"], {"role": "primary", "engine": sel_pri["engine"], "pipeline": sel_pri["pipeline"], "condition": "standard", "input": "ordered8"}),
        ("SVTRv2\n(CTC)", str_data["summaries"], {"role": "svtrv2_ctc", "engine": sel_s["engine"], "pipeline": sel_s["pipeline"], "condition": "standard", "input": "ordered8"}),
        ("PARSeq\n(NAR)", str_data["summaries"], {"role": "parseq_nar", "engine": sel_p["engine"], "pipeline": sel_p["pipeline"], "condition": "standard", "input": "ordered8"}),
        ("Domain CTC\n(394k)", ctc_data["summaries"], {"split_tag": "orig_test", "condition": "standard", "input": "ordered8"}),
        ("Template DP\n(known fonts)", tmpl_data["summaries"], {"split_tag": "orig_test", "condition": "standard", "input": "ordered8"}),
    ]
    sources = ["cnn3d", "convlstm", "classical", "ground_truth"]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(14.0, 5.6), gridspec_kw={"width_ratios": [1.32, 1.0]}
    )
    fig.subplots_adjust(left=0.055, right=0.975, top=0.81, bottom=0.14, wspace=0.25)

    x = np.arange(len(recognisers))
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(sources))

    for off, src in zip(offsets, sources):
        vals = [
            100.0 * lookup_summary(rows, source=src, **flt)["exact_accuracy"]
            for _, rows, flt in recognisers
        ]
        bars = ax_l.bar(
            x + off, vals, width=bar_w, color=MODEL_COLORS[src], label=MODEL_LABELS[src]
        )
        for bar, val in zip(bars, vals):
            ax_l.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.4,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                fontsize=6.7,
                rotation=90,
                color=INK,
            )

    ax_l.axvline(3.5, color=RULE, linestyle="--", linewidth=1.1)
    ax_l.text(1.5, 108.5, "General-purpose OCR / STR", ha="center", va="bottom", fontsize=8.4, color=MUTED)
    ax_l.text(4.5, 108.5, "Domain / Template", ha="center", va="bottom", fontsize=8.4, color=MUTED)

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([r[0] for r in recognisers], fontsize=8.6)
    ax_l.set_ylim(0, 114)
    ax_l.set_ylabel("Exact-string accuracy (%, n = 160)")
    ax_l.set_title("Exact-string accuracy by recogniser (orig_test)", loc="left", pad=12)
    style_axes(ax_l)

    iou_map = {
        r["model"]: r["iou"]["mean"] * 100.0
        for r in metrics_data["summaries"]
        if r["condition"] == "standard" and r["input"] == "ordered8"
    }
    iou_map["ground_truth"] = 100.0

    rows_r = ["static", "convlstm", "cnn3d", "classical", "ground_truth"]
    row_labels = ["Static CNN", "ConvLSTM", "3D CNN", "Classical", "Ground truth"]
    y_pos = np.arange(len(rows_r))
    h = 0.23

    ious = [iou_map[s] for s in rows_r]
    p_exact = [
        100.0 * lookup_summary(str_data["summaries"], role="parseq_nar", engine=sel_p["engine"], pipeline=sel_p["pipeline"], condition="standard", input="ordered8", source=s)["exact_accuracy"]
        for s in rows_r
    ]
    t_exact = [
        100.0 * lookup_summary(tmpl_data["summaries"], split_tag="orig_test", condition="standard", input="ordered8", source=s)["exact_accuracy"]
        for s in rows_r
    ]
    t_char = [
        100.0 * lookup_summary(tmpl_data["summaries"], split_tag="orig_test", condition="standard", input="ordered8", source=s)["char_accuracy"]
        for s in rows_r
    ]

    b_iou = ax_r.barh(y_pos + h, ious, height=h, color="#C8C3B8", label="Mean mask IoU (%)")
    b_par = ax_r.barh(y_pos, p_exact, height=h, color="#0F766E", label="PARSeq NAR exact (%)")
    b_tmp = ax_r.barh(y_pos - h, t_exact, height=h, color="#2B4C7E", label="Template DP exact (%)")

    d_chr = None
    for i, (iou_v, p_v, te_v, tc_v) in enumerate(zip(ious, p_exact, t_exact, t_char)):
        pt = ax_r.plot(tc_v, i - h, marker="D", markersize=5.2, color="#A85C10", zorder=5, linestyle="None")
        if i == 0:
            d_chr = pt[0]
            ax_r.text(iou_v + 1.8, i + h, f"{iou_v:.1f}%", va="center", fontsize=7.6, color=MUTED)
            ax_r.text(te_v + 2.2, i - h, "0.0% exact / char", va="center", fontsize=7.6, color=MUTED)
        else:
            ax_r.text(iou_v + 1.8, i + h, f"{iou_v:.1f}%", va="center", fontsize=7.6, color=MUTED)
            ax_r.text(p_v + 1.8, i, f"{p_v:.1f}%", va="center", fontsize=7.6, color="#0F766E")
            ax_r.text(max(te_v, tc_v) + 2.2, i - h, f"{te_v:.1f}% · {tc_v:.1f}% char", va="center", fontsize=7.5, color=INK)

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(row_labels, fontsize=9.0)
    ax_r.set_xlim(-3, 138)
    ax_r.set_xlabel("Score (%, n = 160 orig_test)")
    ax_r.set_title("Mask IoU vs exact & character accuracy", loc="left", pad=12)
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["right"].set_visible(False)
    ax_r.grid(axis="x", color=RULE, linewidth=0.7, alpha=0.8)
    ax_r.set_axisbelow(True)
    ax_r.legend(
        [b_iou, b_par, b_tmp, d_chr],
        ["Mean mask IoU (%)", "PARSeq NAR exact (%)", "Template DP exact (%)", "Template DP char acc (%)"],
        loc="lower right",
        frameon=True,
        facecolor=PAPER,
        edgecolor=RULE,
        fontsize=7.6,
    )

    handles, labels = ax_l.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.35, 0.955),
        ncol=4,
        frameon=False,
        fontsize=9.0,
    )
    fig.suptitle(
        "Recognition Benchmark: Classical Masks Beat CNNs Despite Slightly Lower IoU",
        x=0.055,
        y=0.995,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
    )

    out_path = out_dir / "recognition_benchmark.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


@torch.inference_mode()
def plot_qualitative_gallery(metrics_data, str_data, out_dir):
    seed = metrics_data["seed"]
    models = load_models(out_dir)
    sel_p = str_data["selected_parseq"]

    parseq_preds = {}
    with (out_dir / "str_predictions.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["engine"] == sel_p["engine"] and r["pipeline"] == sel_p["pipeline"]:
                parseq_preds[(r["condition"], r["input"], int(r["index"]), r["source"])] = r["pred_text"]

    tmpl_preds = {}
    with (out_dir / "template_predictions.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split_tag"] == "orig_test":
                tmpl_preds[(r["condition"], r["input"], int(r["index"]), r["source"])] = r["pred_text"]

    ious = {}
    with (out_dir / "clips.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ious[(r["condition"], r["input"], int(r["index"]), r["model"])] = float(r["iou"])

    row2_idx = None
    row3_idx = None
    for idx in range(metrics_data["n"]):
        _, _, meta = sample(idx, "test", seed)
        lbl = meta["label"]
        p_cls = parseq_preds.get(("standard", "ordered8", idx, "classical"), "")
        t_cls = tmpl_preds.get(("standard", "ordered8", idx, "classical"), "")
        p_3d = parseq_preds.get(("standard", "ordered8", idx, "cnn3d"), "")
        p_lstm = parseq_preds.get(("standard", "ordered8", idx, "convlstm"), "")
        t_3d = tmpl_preds.get(("standard", "ordered8", idx, "cnn3d"), "")
        p_gt = parseq_preds.get(("standard", "ordered8", idx, "ground_truth"), "")
        t_gt = tmpl_preds.get(("standard", "ordered8", idx, "ground_truth"), "")
        if row2_idx is None and p_cls == lbl and t_cls == lbl and p_3d != lbl and p_lstm != lbl and t_3d != lbl:
            row2_idx = idx
        if row3_idx is None and ("0" in lbl or "O" in lbl) and "Mono" in meta["face"] and p_gt != lbl and t_gt == lbl and t_cls == lbl:
            row3_idx = idx

    if row2_idx is None or row3_idx is None:
        raise RuntimeError(f"Could not find gallery clips (row2={row2_idx}, row3={row3_idx})")

    row_specs = [
        ("Clip 48 · HJY\nStandard (ordered)", 48, "standard", "ordered8"),
        (f"Clip {row2_idx} · {{lbl}}\nFused CNN vs Classical", row2_idx, "standard", "ordered8"),
        (f"Clip {row3_idx} · {{lbl}}\nMono 0/O ambiguity", row3_idx, "standard", "ordered8"),
        ("Clip 48 · HJY\nSpeed 4 px/frame", 48, "speed4", "ordered8"),
        ("Clip 48 · HJY\nShuffled frames", 48, "standard", "shuffled"),
    ]

    cols = ["Input frame 8", "Static CNN", "3D CNN", "ConvLSTM", "Classical", "Ground truth"]
    src_keys = [None, "static", "cnn3d", "convlstm", "classical", "ground_truth"]

    fig, axes = plt.subplots(len(row_specs), len(cols), figsize=(13.6, 8.2))
    fig.subplots_adjust(left=0.145, right=0.985, top=0.88, bottom=0.04, hspace=0.46, wspace=0.10)

    for r_idx, (title_tmpl, idx, cond, inp) in enumerate(row_specs):
        clip, gt_mask, meta = sample(idx, "test", seed, condition=cond)
        lbl = meta["label"]
        if inp == "shuffled":
            start = idx // 8 * 8
            rng = np.random.default_rng([seed, start, 42])
            order = [rng.permutation(8) for _ in range(idx - start + 1)][-1]
            video = clip[order]
        else:
            video = clip

        x = torch.from_numpy(video).float()[None]
        preds = {k: (model(x).sigmoid()[0] >= t).numpy() for k, (model, t) in models.items()}
        preds["classical"] = classical(video)
        preds["ground_truth"] = gt_mask.astype(bool)

        row_title = title_tmpl.format(lbl=lbl)
        for c_idx, (col_name, src) in enumerate(zip(cols, src_keys)):
            ax = axes[r_idx, c_idx]
            if src is None:
                arr = (video[-1] > 0.5).astype(np.float32)
                caption = f"dot={meta['dot']} · sz={meta['size']}"
            else:
                arr = 1.0 - preds[src].astype(np.float32)
                if src == "ground_truth":
                    p_str = parseq_preds.get((cond, inp, idx, "ground_truth"), "?")
                    t_str = tmpl_preds.get((cond, inp, idx, "ground_truth"), "?")
                    caption = f"P:{p_str} · T:{t_str}"
                else:
                    iou_v = ious[(cond, inp, idx, src)]
                    p_str = parseq_preds.get((cond, inp, idx, src), "—")
                    t_str = tmpl_preds.get((cond, inp, idx, src), "—")
                    if src == "static":
                        caption = f"IoU {iou_v:.3f}"
                    else:
                        caption = f"IoU {iou_v:.2f} · P:{p_str} T:{t_str}"

            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor(FRAME_BORDER)
                spine.set_linewidth(0.8)

            if r_idx == 0:
                ax.set_title(col_name, fontsize=9.8, fontweight="bold", pad=6)
            ax.set_xlabel(caption, fontsize=7.4, color=MUTED, labelpad=3)
            if c_idx == 0:
                ax.set_ylabel(
                    row_title,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                    fontsize=8.6,
                    fontweight="bold",
                    color=INK,
                )

    fig.suptitle(
        "Qualitative Mask & Recognition Diagnostics (P = PARSeq NAR, T = Template DP)",
        x=0.145,
        y=0.965,
        ha="left",
        va="top",
        fontsize=12.8,
        fontweight="bold",
    )

    out_path = out_dir / "qualitative_gallery.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


@torch.inference_mode()
def plot_walkthrough_internals(metrics_data, out_dir):
    seed = metrics_data["seed"]
    clip, gt_mask, _ = sample(48, "test", seed)
    models = load_models(out_dir)

    # 1. Classical intermediates (matching classical.py)
    t_len, h, w = clip.shape
    a_seq, b_seq = clip[:-1], clip[1:]
    now = b_seq[:, 1:h - 1, 4:w - 4]
    cands = [(dy, dx) for dy in range(-1, 2) for dx in range(-4, 5)]
    bg = min(cands, key=lambda v: float(np.mean(now != a_seq[:, 1 - v[0]:h - 1 - v[0], 4 - v[1]:w - 4 - v[1]])))

    def residual(dy, dx):
        y0, y1 = max(0, dy), min(h, h + dy)
        x0, x1 = max(0, dx), min(w, w + dx)
        dest, src = np.s_[y0:y1, x0:x1], np.s_[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        diff = (b_seq[:, dest[0], dest[1]] != a_seq[:, src[0], src[1]]).mean(0)
        total, count = np.zeros((2, h, w), np.float32)
        for area in (dest, src):
            total[area] += diff
            count[area] += 1
        return total / np.maximum(1, count)

    res_bg = residual(*bg)
    res_neg = residual(-bg[0], -bg[1])
    ev = np.clip(res_bg - res_neg, 0.0, None)
    cls_mask = classical(clip).astype(np.float32)

    def norm01(arr):
        lo, hi = float(arr.min()), float(arr.max())
        if hi - lo < 1e-6:
            return np.zeros_like(arr, dtype=np.float32)
        return ((arr - lo) / (hi - lo)).astype(np.float32)

    # 2. 3D CNN intermediates
    x = torch.from_numpy(clip).float()[None]
    m_3d, th_3d = models["cnn3d"]
    v = x.unsqueeze(1) * 2.0 - 1.0
    f1 = m_3d.features[1](m_3d.features[0](v))
    f2 = m_3d.features[3](m_3d.features[2](f1)).mean(dim=2)
    prob_3d = m_3d.decode(f2).squeeze(1)[0].sigmoid().numpy()
    mask_3d = (prob_3d >= th_3d).astype(np.float32)
    act_3d_l1 = norm01(f1.abs().mean(dim=(1, 2))[0].numpy())
    act_3d_l2 = norm01(f2.abs().mean(dim=1)[0].numpy())

    # 3. ConvLSTM intermediates
    m_lstm, th_lstm = models["convlstm"]
    enc = m_lstm.encode(x.reshape(-1, 1, h, w) * 2.0 - 1.0).unflatten(0, (1, t_len))
    hid = enc.new_zeros(1, m_lstm.channels, h // 2, w // 2)
    cell = torch.zeros_like(hid)
    h_snaps = []
    for frame in enc.unbind(1):
        i_g, f_g, o_g, cand_g = m_lstm.gates(torch.cat((frame, hid), 1)).chunk(4, 1)
        cell = f_g.sigmoid() * cell + i_g.sigmoid() * cand_g.tanh()
        hid = o_g.sigmoid() * cell.tanh()
        h_snaps.append(hid.abs().mean(dim=1)[0].numpy())
    mask_lstm = (m_lstm.decode(hid).squeeze(1)[0].sigmoid().numpy() >= th_lstm).astype(np.float32)

    def iou_score(mask):
        m_b, g_b = mask > 0.5, gt_mask > 0.5
        return float((m_b & g_b).sum() / max(1, (m_b | g_b).sum()))

    rows = [
        (
            "Classical\nshift-subtract\n(0 params)",
            [
                ("Frame 8 input", (clip[-1] > 0.5).astype(np.float32), "Raw still (zero cues)"),
                (f"residual(+bg)", norm01(res_bg), f"bg = ({bg[0]:+d}, {bg[1]:+d}) px/fr"),
                ("residual(-bg)", norm01(res_neg), "Opposite-shift baseline"),
                ("evidence map", norm01(ev), "r(+bg) - r(-bg)"),
                ("Output mask", cls_mask, f">0.03 · IoU {iou_score(cls_mask):.3f}"),
            ],
        ),
        (
            "3D CNN\nVideoCNN\n(11,144 params)",
            [
                ("8-frame volume", (clip[-1] > 0.5).astype(np.float32), "Shape (8, 32, 80)"),
                ("Conv3d (2x5x5)", act_3d_l1, "20 ch mean |act|"),
                ("Conv3d (2x3x3)", act_3d_l2, "Pooled 16x40 map"),
                ("Decoder prob", prob_3d.astype(np.float32), "PixelShuffle sigmoid"),
                ("Output mask", mask_3d, f">= {th_3d:.2f} · IoU {iou_score(mask_3d):.3f}"),
            ],
        ),
        (
            "CNN + ConvLSTM\nRecurrentCNN\n(11,324 params)",
            [
                ("Encode t=1..8", (clip[-1] > 0.5).astype(np.float32), "Conv2d 12 ch/frame"),
                ("Hidden state h2", norm01(h_snaps[1]), "After 2 frames (16x40)"),
                ("Hidden state h5", norm01(h_snaps[4]), "After 5 frames (16x40)"),
                ("Final hidden h8", norm01(h_snaps[7]), "After 8 frames (16x40)"),
                ("Output mask", mask_lstm, f">= {th_lstm:.2f} · IoU {iou_score(mask_lstm):.3f}"),
            ],
        ),
    ]

    fig, axes = plt.subplots(len(rows), 5, figsize=(13.2, 5.8))
    fig.subplots_adjust(left=0.14, right=0.985, top=0.84, bottom=0.06, hspace=0.52, wspace=0.12)

    for r_idx, (row_label, tiles) in enumerate(rows):
        for c_idx, (title, arr, cap) in enumerate(tiles):
            ax = axes[r_idx, c_idx]
            img = arr if (r_idx >= 0 and c_idx == 0) else 1.0 - arr
            ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest", aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#A85C10" if c_idx == 3 and r_idx == 0 else FRAME_BORDER)
                spine.set_linewidth(1.2 if c_idx == 3 and r_idx == 0 else 0.8)
            ax.set_title(title, fontsize=9.0, fontweight="bold", pad=5, color=INK)
            ax.set_xlabel(cap, fontsize=7.6, color=MUTED, labelpad=3)
            if c_idx == 0:
                ax.set_ylabel(
                    row_label,
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                    fontsize=8.8,
                    fontweight="bold",
                    color=INK,
                )

    fig.suptitle(
        "Inside Each Temporal Decoder on Held-Out Clip 48 (HJY)",
        x=0.14,
        y=0.955,
        ha="left",
        va="top",
        fontsize=13.0,
        fontweight="bold",
    )

    out_path = out_dir / "walkthrough_internals.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


@torch.inference_mode()
def plot_readme_strips(metrics_data, str_data, out_dir):
    from matplotlib.patches import FancyBboxPatch, Rectangle

    seed = metrics_data["seed"]
    models = load_models(out_dir)
    sel_p = str_data["selected_parseq"]

    parseq_preds = {}
    with (out_dir / "str_predictions.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["engine"] == sel_p["engine"] and r["pipeline"] == sel_p["pipeline"]:
                parseq_preds[(r["condition"], r["input"], int(r["index"]), r["source"])] = r["pred_text"]

    ious = {}
    with (out_dir / "clips.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ious[(r["condition"], r["input"], int(r["index"]), r["model"])] = float(r["iou"])

    clip48, gt48, _ = sample(48, "test", seed)
    x48 = torch.from_numpy(clip48).float()[None]
    preds48 = {k: (m(x48).sigmoid()[0] >= th).numpy() for k, (m, th) in models.items()}
    preds48["classical"] = classical(clip48)

    # Shuffled Clip 48
    start48 = 48 // 8 * 8
    rng48 = np.random.default_rng([seed, start48, 42])
    order48 = [rng48.permutation(8) for _ in range(48 - start48 + 1)][-1]
    clip48_shuf = clip48[order48]
    x48_shuf = torch.from_numpy(clip48_shuf).float()[None]
    shuf48 = {k: (m(x48_shuf).sigmoid()[0] >= th).numpy() for k, (m, th) in models.items()}
    shuf48["classical"] = classical(clip48_shuf)

    # Speed4 Clip 48
    clip48_spd, _, _ = sample(48, "test", seed, condition="speed4")
    x48_spd = torch.from_numpy(clip48_spd).float()[None]
    spd48 = {k: (m(x48_spd).sigmoid()[0] >= th).numpy() for k, (m, th) in models.items()}
    spd48["classical"] = classical(clip48_spd)

    # Classical intermediates on Clip 48
    t_len, h_img, w_img = clip48.shape
    a_s, b_s = clip48[:-1], clip48[1:]
    now = b_s[:, 1:h_img - 1, 4:w_img - 4]
    cands = [(dy, dx) for dy in range(-1, 2) for dx in range(-4, 5)]
    bg = min(cands, key=lambda v: float(np.mean(now != a_s[:, 1 - v[0]:h_img - 1 - v[0], 4 - v[1]:w_img - 4 - v[1]])))

    def residual(dy, dx):
        y0, y1 = max(0, dy), min(h_img, h_img + dy)
        x0, x1 = max(0, dx), min(w_img, w_img + dx)
        dest, src = np.s_[y0:y1, x0:x1], np.s_[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        diff = (b_s[:, dest[0], dest[1]] != a_s[:, src[0], src[1]]).mean(0)
        total, count = np.zeros((2, h_img, w_img), np.float32)
        for area in (dest, src):
            total[area] += diff
            count[area] += 1
        return total / np.maximum(1, count)

    res_bg = residual(*bg)
    res_neg = residual(-bg[0], -bg[1])
    ev = np.clip(res_bg - res_neg, 0.0, None)
    norm_r = max(1e-6, float(max(res_bg.max(), res_neg.max())))
    res_bg_n = np.clip(res_bg / norm_r, 0.0, 1.0)
    res_neg_n = np.clip(res_neg / norm_r, 0.0, 1.0)
    ev_n = np.clip(ev / max(1e-6, float(ev.max())), 0.0, 1.0)

    def new_canvas(w_px, h_px):
        fig = plt.figure(figsize=(w_px / 100.0, h_px / 100.0), facecolor=PAPER)
        ax = fig.add_axes([0, 0, 1, 1], facecolor=PAPER)
        ax.set_xlim(0, w_px)
        ax.set_ylim(h_px, 0)
        ax.axis("off")
        return fig, ax

    def draw_tile(ax, arr, x, y, w, h, invert=True, border_col=FRAME_BORDER, lw=0.9, ink_col=INK):
        data = (1.0 - arr) if invert else arr
        # Colorize [0, 1] float from PAPER to ink_col
        p_rgb = np.array([250 / 255, 249 / 255, 245 / 255], dtype=np.float32)
        if ink_col == INK:
            i_rgb = np.array([24 / 255, 23 / 255, 20 / 255], dtype=np.float32)
        elif ink_col == "#A85C10":
            i_rgb = np.array([168 / 255, 92 / 255, 16 / 255], dtype=np.float32)
        else:
            i_rgb = np.array([98 / 255, 93 / 255, 83 / 255], dtype=np.float32)
        rgb = i_rgb + (p_rgb - i_rgb) * np.clip(data[..., None], 0.0, 1.0)
        ax.imshow(rgb, extent=[x, x + w, y + h, y], interpolation="nearest", aspect="auto", zorder=2)
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=border_col, linewidth=lw, zorder=3))

    def draw_arrow(ax, x0, y0, x1, y1, color=MUTED, lw=1.5):
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "-|>,head_length=0.45,head_width=0.28", "color": color, "lw": lw},
            zorder=4,
        )

    out_paths = []

    # 1. fig_static_control.png
    fig, ax = new_canvas(960, 150)
    draw_tile(ax, (clip48[-1] > 0.5).astype(np.float32), 20, 42, 200, 80, invert=False)
    ax.text(20, 26, "Frame 8", fontsize=9.5, fontweight="bold", color=INK)
    draw_arrow(ax, 230, 82, 282, 82, MUTED)
    ax.add_patch(FancyBboxPatch((290, 46), 116, 72, boxstyle="round,pad=0,rounding_size=4",
                                facecolor=PAPER, edgecolor=FRAME_BORDER, linewidth=1.1, zorder=2))
    ax.text(348, 82, "Static\n2D CNN", ha="center", va="center", fontsize=9.5, fontweight="bold", color=INK)
    draw_arrow(ax, 414, 82, 466, 82, "#A85C10")
    draw_tile(ax, preds48["static"].astype(np.float32), 474, 42, 200, 80)
    ax.text(474, 26, f"Predicted mask (IoU {ious[('standard','ordered8',48,'static')]:.2f})",
            fontsize=9.5, fontweight="bold", color="#A85C10")
    ax.plot([698, 698], [22, 130], color=RULE, linewidth=1.0)
    draw_tile(ax, gt48.astype(np.float32), 722, 42, 200, 80, ink_col=MUTED)
    ax.text(722, 26, "Ground truth (HJY)", fontsize=9.5, fontweight="bold", color=MUTED)
    p = out_dir / "fig_static_control.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 2. fig_convlstm.png
    fig, ax = new_canvas(960, 210)
    xs_f = [20 + i * 72 for i in range(8)]
    for i, xf in enumerate(xs_f):
        draw_tile(ax, (clip48[i] > 0.5).astype(np.float32), xf, 24, 60, 24, invert=False, lw=0.7)
        ax.text(xf + 30, 15, f"{i + 1:02}", ha="center", va="center", fontsize=7.8, color=MUTED)
        xc = xf + 30
        ax.plot([xc, xc], [48, 68], color="#A85C10", linewidth=1.0, zorder=1)
        ax.plot([xc, xc], [98, 126], color="#A85C10", linewidth=1.0, zorder=1)
        ax.add_patch(Rectangle((xc - 22, 126), 44, 28, facecolor=PAPER, edgecolor="#A85C10", linewidth=1.1, zorder=2))
        ax.text(xc, 140, f"h{i + 1}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#A85C10")
        if i < 7:
            draw_arrow(ax, xc + 22, 140, xs_f[i + 1] + 30 - 22, 140, "#A85C10", lw=1.2)
    ax.add_patch(Rectangle((20, 68), 564, 30, facecolor=PAPER, edgecolor=FRAME_BORDER, linewidth=1.1, zorder=3))
    ax.text(302, 83, "Shared Conv2d spatial encoder", ha="center", va="center", fontsize=9.2, color=INK)
    draw_arrow(ax, 576, 140, 718, 110, "#A85C10", lw=1.5)
    ax.text(648, 108, "Decode h8", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#A85C10")
    draw_tile(ax, preds48["convlstm"].astype(np.float32), 728, 66, 210, 84)
    ax.text(728, 52, f"ConvLSTM output (IoU {ious[('standard','ordered8',48,'convlstm')]:.2f})",
            fontsize=9.5, fontweight="bold", color="#A85C10")
    p = out_dir / "fig_convlstm.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 3. fig_cnn3d.png
    fig, ax = new_canvas(960, 210)
    tw, th = 210, 84
    bx, by, dx_s, dy_s = 22, 26, 24, 9
    for i in range(8):
        fx, fy = bx + i * dx_s, by + i * dy_s
        act = 4 <= i <= 6
        draw_tile(ax, (clip48[i] > 0.5).astype(np.float32), fx, fy, tw, th, invert=False,
                  border_col="#A85C10" if act else FRAME_BORDER, lw=1.3 if act else 0.7)
    # 3D convolution prism spanning frames 4..6
    kx0, ky0 = bx + 4 * dx_s + 78, by + 4 * dy_s + 22
    kx1, ky1 = bx + 6 * dx_s + 78, by + 6 * dy_s + 22
    kw, kh = 60, 28
    ax.add_patch(Rectangle((kx0, ky0), kw, kh, fill=False, edgecolor="#A85C10", linewidth=1.4, zorder=4))
    for cx, cy in ((kx0, ky0), (kx0 + kw, ky0), (kx0, ky0 + kh), (kx0 + kw, ky0 + kh)):
        ax.plot([cx, cx + (kx1 - kx0)], [cy, cy + (ky1 - ky0)], color="#A85C10", linewidth=1.2, zorder=4)
    ax.add_patch(Rectangle((kx1, ky1), kw, kh, fill=False, edgecolor="#A85C10", linewidth=2.0, zorder=5))
    ax.text(22, 194, "Frames 01–08 stacked (8×32×80 volume)", fontsize=8.6, color=MUTED)
    draw_arrow(ax, 412, 108, 464, 108, MUTED)
    ax.add_patch(FancyBboxPatch((472, 68), 182, 80, boxstyle="round,pad=0,rounding_size=4",
                                facecolor=PAPER, edgecolor=FRAME_BORDER, linewidth=1.1, zorder=2))
    ax.text(563, 108, "Conv3d (2×5×5)\n→ Conv3d (2×3×3)\n→ Mean pool",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
    draw_arrow(ax, 662, 108, 718, 108, "#A85C10")
    draw_tile(ax, preds48["cnn3d"].astype(np.float32), 728, 66, 210, 84)
    ax.text(728, 52, f"3D CNN output (IoU {ious[('standard','ordered8',48,'cnn3d')]:.2f})",
            fontsize=9.5, fontweight="bold", color="#0F766E")
    p = out_dir / "fig_cnn3d.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 4. fig_classical.png
    fig, ax = new_canvas(960, 155)
    draw_tile(ax, res_bg_n, 20, 44, 190, 76)
    ax.text(20, 28, f"residual(+bg) · bg=({bg[0]:+d},{bg[1]:+d})", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(229, 82, "−", ha="center", va="center", fontsize=16, fontweight="bold", color=INK)
    draw_tile(ax, res_neg_n, 248, 44, 190, 76)
    ax.text(248, 28, "residual(−bg)", fontsize=9.0, fontweight="bold", color=INK)
    ax.text(457, 82, "=", ha="center", va="center", fontsize=16, fontweight="bold", color="#A85C10")
    draw_tile(ax, ev_n, 476, 44, 190, 76, border_col="#A85C10", lw=1.2, ink_col="#A85C10")
    ax.text(476, 28, "evidence = r(+bg) − r(−bg)", fontsize=9.0, fontweight="bold", color="#A85C10")
    draw_arrow(ax, 676, 82, 740, 82, "#A85C10")
    ax.text(708, 68, "> 0.03", ha="center", va="center", fontsize=8.0, color=MUTED)
    draw_tile(ax, preds48["classical"].astype(np.float32), 748, 44, 190, 76)
    ax.text(748, 28, f"Classical (IoU {ious[('standard','ordered8',48,'classical')]:.2f})",
            fontsize=9.0, fontweight="bold", color="#2B4C7E")
    p = out_dir / "fig_classical.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 5. fig_four_way.png
    fig, ax = new_canvas(960, 138)
    cards = [
        ("Static CNN", "static", preds48["static"], MUTED, INK),
        ("ConvLSTM", "convlstm", preds48["convlstm"], "#A85C10", INK),
        ("3D CNN", "cnn3d", preds48["cnn3d"], "#0F766E", INK),
        ("Classical", "classical", preds48["classical"], "#2B4C7E", INK),
        ("Ground truth", "ground_truth", gt48, MUTED, MUTED),
    ]
    for i, (title, key, arr, col, ink_c) in enumerate(cards):
        x0 = 20 + i * 188
        draw_tile(ax, arr.astype(np.float32), x0, 52, 168, 67, ink_col=ink_c)
        ax.text(x0, 22, title, fontsize=9.5, fontweight="bold", color=INK)
        sub = "Truth (HJY)" if key == "ground_truth" else f"IoU {ious[('standard','ordered8',48,key)]:.2f}"
        ax.text(x0, 40, sub, fontsize=8.8, fontweight="bold", color=col)
    p = out_dir / "fig_four_way.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 6. fig_shuffled.png
    fig, ax = new_canvas(960, 275)
    ax.text(20, 20, "Decoder (Clip 48)", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(360, 20, "Ordered 8 frames", fontsize=9.5, fontweight="bold", color=INK)
    ax.text(650, 20, "Shuffled 8 frames", fontsize=9.5, fontweight="bold", color="#A85C10")
    rows_shuf = [("3D CNN", "cnn3d", "#0F766E"), ("ConvLSTM", "convlstm", "#A85C10"), ("Classical", "classical", "#2B4C7E")]
    for i, (name, k, col) in enumerate(rows_shuf):
        ry = 40 + i * 76
        ax.plot([20, 938], [ry - 6, ry - 6], color=RULE, linewidth=0.8)
        ax.text(20, ry + 26, name, fontsize=10.0, fontweight="bold", color=INK)
        o_v = ious[("standard", "ordered8", 48, k)]
        s_v = ious[("standard", "shuffled", 48, k)]
        ax.text(20, ry + 50, f"IoU {o_v:.2f} → {s_v:.2f}", fontsize=9.0, fontweight="bold", color=col)
        draw_tile(ax, preds48[k].astype(np.float32), 360, ry + 2, 165, 66)
        draw_tile(ax, shuf48[k].astype(np.float32), 650, ry + 2, 165, 66)
    p = out_dir / "fig_shuffled.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 7. fig_speed4.png
    fig, ax = new_canvas(960, 140)
    spd_cards = [
        ("3D CNN", "cnn3d", spd48["cnn3d"], MUTED, INK),
        ("ConvLSTM", "convlstm", spd48["convlstm"], MUTED, INK),
        ("Classical", "classical", spd48["classical"], "#A85C10", INK),
        ("Ground truth", "ground_truth", gt48, MUTED, MUTED),
    ]
    for i, (title, key, arr, col, ink_c) in enumerate(spd_cards):
        x0 = 20 + i * 234
        draw_tile(ax, arr.astype(np.float32), x0, 52, 210, 84, ink_col=ink_c)
        ax.text(x0, 22, title, fontsize=9.5, fontweight="bold", color=INK)
        sub = "Truth (HJY)" if key == "ground_truth" else f"IoU {ious[('speed4','ordered8',48,key)]:.2f}"
        ax.text(x0, 40, sub, fontsize=8.8, fontweight="bold", color=col)
    p = out_dir / "fig_speed4.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    # 8. fig_ocr_contrast.png
    fig, ax = new_canvas(960, 170)
    # Left: Clip 48 clean match
    ax.text(20, 22, "Clip 48 (truth: HJY)", fontsize=9.5, fontweight="bold", color=INK)
    draw_tile(ax, preds48["cnn3d"].astype(np.float32), 20, 54, 185, 74)
    ax.text(20, 146, f"3D CNN · IoU {ious[('standard','ordered8',48,'cnn3d')]:.2f}", fontsize=8.4, color=MUTED)
    draw_arrow(ax, 215, 91, 272, 91, "#0F766E")
    ax.text(244, 77, "PARSeq", ha="center", fontsize=8.0, color=MUTED)
    p48 = parseq_preds.get(("standard", "ordered8", 48, "cnn3d"), "HJY")
    ax.text(286, 94, f"\"{p48}\"", fontsize=20, fontweight="bold", color="#0F766E", va="center")

    ax.plot([446, 446], [18, 152], color=RULE, linewidth=1.1)

    # Right: Clip 12 IoU vs readability reversal (3D CNN higher IoU fails -> Classical lower IoU succeeds)
    clip12, _, meta12 = sample(12, "test", seed)
    x12 = torch.from_numpy(clip12).float()[None]
    m12_3d = (models["cnn3d"][0](x12).sigmoid()[0] >= models["cnn3d"][1]).numpy()
    m12_cls = classical(clip12)
    lbl12 = meta12["label"]
    ax.text(476, 22, f"Clip 12 (truth: {lbl12}) — higher IoU ≠ readable", fontsize=9.5, fontweight="bold", color=INK)
    draw_tile(ax, m12_3d.astype(np.float32), 476, 42, 130, 52)
    ax.text(618, 68, f"3D CNN ({ious[('standard','ordered8',12,'cnn3d')]:.3f}) →", fontsize=8.6, color=MUTED, va="center")
    p12_3d = parseq_preds.get(("standard", "ordered8", 12, "cnn3d"), "?")
    ax.text(786, 68, f"\"{p12_3d}\" (mismatch)", fontsize=10.5, fontweight="bold", color="#A85C10", va="center")

    draw_tile(ax, m12_cls.astype(np.float32), 476, 104, 130, 52)
    ax.text(618, 130, f"Classical ({ious[('standard','ordered8',12,'classical')]:.3f}) →", fontsize=8.6, color=MUTED, va="center")
    p12_cls = parseq_preds.get(("standard", "ordered8", 12, "classical"), "?")
    ax.text(786, 130, f"\"{p12_cls}\" (exact)", fontsize=10.5, fontweight="bold", color="#0F766E", va="center")
    p = out_dir / "fig_ocr_contrast.png"
    fig.savefig(p, dpi=200); plt.close(fig); out_paths.append(p)

    return out_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    out_dir = args.out
    setup_style()

    metrics_data = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    ocr_data = json.loads((out_dir / "ocr_metrics.json").read_text(encoding="utf-8"))
    str_data = json.loads((out_dir / "str_metrics.json").read_text(encoding="utf-8"))
    tmpl_data = json.loads((out_dir / "template_metrics.json").read_text(encoding="utf-8"))
    ctc_data = json.loads((out_dir / "ctc_metrics.json").read_text(encoding="utf-8"))

    p1 = plot_generalization_and_prefixes(metrics_data, out_dir)
    p2 = plot_recognition_benchmark(metrics_data, ocr_data, str_data, tmpl_data, ctc_data, out_dir)
    p3 = plot_qualitative_gallery(metrics_data, str_data, out_dir)
    p4 = plot_walkthrough_internals(metrics_data, out_dir)
    strips = plot_readme_strips(metrics_data, str_data, out_dir)
    print(f"Generated: {p1}, {p2}, {p3}, {p4}, plus {len(strips)} strips")


if __name__ == "__main__":
    main()
