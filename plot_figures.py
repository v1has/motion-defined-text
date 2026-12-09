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
    print(f"Generated: {p1}, {p2}, {p3}, {p4}")


if __name__ == "__main__":
    main()
