from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

parser = argparse.ArgumentParser(description="Draw the few-shot qualitative comparison from verified paired slices.")
parser.add_argument("slices", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(exist_ok=True, parents=True)
navy, muted, teal, copper = "#18283C", "#4E6174", "#087F82", "#A94E31"
expert_color, pred_color = "#25CDF7", "#FF951F"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": navy, "pdf.fonttype": 42})
cases = ("MCA_0012", "AHN_0001", "NWU_0004")

def render(data, compact):
    width, height = (3.375, 2.60) if compact else (8.4, 5.4)
    fig = plt.figure(figsize=(width, height), facecolor="white")
    left = .163 if compact else .155
    pitch = (1 - left - .016) / 4
    column_width = pitch - .012
    title_size = 6.2 if compact else 10.5
    detail_size = 5.8 if compact else 11
    for c, title in enumerate(("T1 MRI", "Expert outline", "Six-model ensemble", "Few-shot adaptation")):
        if compact:
            title = {"Six-model ensemble":"Ensemble", "Few-shot adaptation":"Few-shot"}.get(title, title)
        fig.text(left + c * pitch + column_width / 2, .979, title, ha="center", va="top",
                 fontsize=title_size, weight="bold")
    metadata = json.loads(str(data["metadata"]))
    for row, case in enumerate(cases):
        info = metadata[case]
        delta = info["fewshot"] - info["ensemble"]
        accent = teal if delta > 0 else copper
        bottom = .705 - row*.288
        fig.text(.023, bottom+.143, case.replace("_", " "), fontsize=detail_size, weight="bold")
        fig.text(.023, bottom+.078, f"{100*delta:+.1f} pts", color=accent,
                 fontsize=detail_size, weight="bold")
        scan = data[f"{case}_mri"]
        gt = data[f"{case}_expert"]
        lo, hi = info["window"]
        for c, key in enumerate(("mri", "expert", "ensemble", "fewshot")):
            x = left + c * pitch
            ax = fig.add_axes([x, bottom, column_width, .22], facecolor="black")
            ax.imshow(scan, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", aspect="equal")
            ax.axis("off")
            if c > 0:
                ax.contour(gt, levels=[.5], colors=[expert_color], linewidths=.68 if compact else 1.15)
            if c > 1:
                ax.contour(data[f"{case}_{key}"], levels=[.5], colors=[pred_color], linewidths=.8 if compact else 1.35)
                fig.text(x+column_width/2, bottom-.008, f"{'Dice' if compact else '3D Dice'} {info[key]:.3f}",
                         fontsize=detail_size, color=accent if c == 3 else muted, weight="bold",
                         ha="center", va="top")
    fig.legend([Line2D([],[],color=expert_color,lw=2),Line2D([],[],color=pred_color,lw=2)],
               ["Expert outline","Prediction"], ncol=2, frameon=False, loc="lower center",
               bbox_to_anchor=(.5,.005), fontsize=detail_size)
    base = args.output / ("fewshot-qualitative-column" if compact else "fewshot-qualitative")
    fig.savefig(base.with_suffix(".pdf"), dpi=400)
    if not compact:
        fig.savefig(base.with_suffix(".png"), dpi=400, facecolor="white")
    plt.close(fig)

with np.load(args.slices) as data:
    for compact in (False, True):
        render(data, compact)
    records = json.loads(str(data["metadata"]))
    for info in records.values():
        info.pop("window")
    (args.output/"fewshot-qualitative.json").write_text(json.dumps(records, indent=2)+"\n", encoding="utf-8")
