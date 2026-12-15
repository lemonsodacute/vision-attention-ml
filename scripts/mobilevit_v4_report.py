"""Offline MobileViT-S V4 report. Never train or select checkpoints from test scores."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
from html import escape
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.mobilevit_handoff import check_history, verify_model
from src.datasets.steel_dataset import SteelDefectDataset
from src.evaluation.gradcam import GradCAM
from src.models.factory import build_model

SEEDS = (42, 123, 2026)
MODEL = "mobilevit_s_ms_se"
SPLITS = dict(val="Validation", test_neu_clean="NEU Clean", test_enriched="Enriched",
              test_blur_7px="Nhòe 7 px", test_blur_11px="Nhòe 11 px",
              test_blur="Nhòe gộp", test_glare="Chói")
COLORS = ["#00796f", "#be502f", "#3869bd", "#9460ab", "#b48113", "#45576f"]
INK = "#18334a"
SHORT = ["CR", "IN", "PA", "PS", "RS", "SC"]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": "#d9e2e4", "xtick.color": INK, "ytick.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False})


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(fig, path):
    fig.savefig(path, dpi=145, bbox_inches="tight", pad_inches=.12, facecolor="white")
    plt.close(fig)


def validate(handoff):
    env = read(handoff / "environment.json")
    assert env["model_name"] == MODEL and env["seeds"] == list(SEEDS)
    assert env["batch_size"] == 32 and env["epochs"] == 80 and not env["pretrained"]
    for line in (handoff / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = (handoff / name).resolve()
        if not path.is_relative_to(handoff.resolve()) or sha(path) != expected:
            raise ValueError(f"Sai SHA-256 của {name}")
    histories, reports = {}, {}
    for seed in SEEDS:
        name = f"{MODEL}_seed{seed}"
        p = handoff / f"{name}.pth"
        best = torch.load(p, weights_only=True, map_location="cpu")
        verify_model(p, seed, MODEL)
        h = histories[seed] = read(handoff / f"{name}_history.json")
        r = reports[seed] = read(handoff / f"{name}_evaluation.json")
        check_history(h, best)
        assert r["seed"] == seed == h["seed"] and r["model_name"] == MODEL
        assert h["epoch"] == 80 and h["best_epoch"] == best["best_epoch"] == r["best_epoch"]
        assert h["best_val_macro_f1"] == best["val_macro_f1"] == r["val_macro_f1_ckpt"]
        assert set(r["splits"]) == set(SPLITS)
        for m in r["splits"].values():
            c = np.asarray(m["confusion_matrix"])
            assert c.shape == (6, 6) and c.sum() == m["num_samples"]
            f = (200*c.diagonal() / (c.sum(axis=0)+c.sum(axis=1))).mean()
            assert abs(f - m["macro_f1"]) < 1e-5
        print("Verified history, model and seven splits", seed, flush=True)
    return env, histories, reports


def learning(histories, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), layout="constrained")
    for (seed, h), color in zip(histories.items(), COLORS):
        x = np.arange(1, len(h["lrs"])+1)
        for ax, key in zip(axes, ("train_loss", "val_loss", "val_f1")):
            y = np.array(h[key]) * (100 if key=="val_f1" else 1)
            ax.plot(x, y, color=color, lw=1.4, label=str(seed))
            if key == "val_f1":
                b = h["best_epoch"]
                ax.scatter(b, y[b-1], s=52, color=color, edgecolors="white", zorder=5)
    for ax, title in zip(axes, ("Train loss", "Validation loss", "Macro-F1 validation (%)")):
        ax.set_title(title, loc="left", weight="bold")
        ax.set(xlabel="Epoch", xlim=(0,81))
        ax.grid(axis="y", color="#e4edef")
        ax.legend(frameon=False, fontsize=8)
    save(fig, out/"learning.png")


def matrices(report, out):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4), layout="constrained")
    for ax, split in zip(axes, ("test_neu_clean", "test_enriched", "test_blur")):
        c = np.asarray(report["splits"][split]["confusion_matrix"])
        pct = c*100/c.sum(1)[:,None]
        ax.imshow(pct, cmap="GnBu", vmin=0, vmax=100)
        for i, j in np.ndindex(pct.shape):
            ax.text(j, i, f"{pct[i,j]:.0f}" if c[i,j] else "·", ha="center", va="center",
                    color="white" if pct[i,j]>68 else INK, fontsize=10)
        ax.set(xticks=range(6), yticks=range(6), xticklabels=SHORT, yticklabels=SHORT,
               xlabel="Dự đoán", ylabel="Nhãn thật")
        ax.set_title(SPLITS[split], weight="bold", loc="left")
    save(fig, out/f"matrix_{report['seed']}.png")


def explain(handoff, report, out, device="cpu"):
    """A fresh inference pass on NEU clean and blur, separate from official scores."""
    seed, classes = report["seed"], report["class_names"]
    ckpt = torch.load(handoff/f"{MODEL}_seed{seed}.pth", map_location="cpu", weights_only=True)
    model = build_model(MODEL, **ckpt["model_kwargs"]).eval().to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    tables = {"test_neu_clean":"data/processed/manifests/test_neu_clean.csv",
              "test_blur_11px":"data/stress_test/test_blur_11px.csv"}
    fig_cam, cam_axes = plt.subplots(4, 6, figsize=(13, 9), layout="constrained")
    fig_ts, ts_axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    fig_pr, pr_axes = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    summaries, ids = [], None
    for j, (split, csv) in enumerate(tables.items()):
        frame = pd.read_csv(ROOT/csv)
        ds = SteelDefectDataset(frame, "fusion_3ch", ckpt["norm_mean"], ckpt["norm_std"],
                                cache_in_ram=False, root_dir=ROOT)
        assert len(ds)==360
        if ids is None:
            ids = [frame.loc[frame.label==k, "origin_id"].iloc[0] for k in range(6)]
        reps, scores = [], []
        with torch.inference_mode():
            for x, _ in torch.utils.data.DataLoader(ds, batch_size=16, shuffle=False):
                features = model.backbone.forward_features(x.to(device))
                reps.append(model.backbone.forward_head(features, pre_logits=True).cpu())
                scores.append(model.backbone.forward_head(features).softmax(1).cpu())
        y = np.array(ds.labels)
        probs, features = torch.cat(scores).numpy(), torch.cat(reps).numpy()
        assert features.shape==(360,640) and np.isfinite(features).all()
        pred = probs.argmax(1)
        matched = np.array_equal(confusion_matrix(y, pred), report["splits"][split]["confusion_matrix"])
        print("Visualization pass", seed, split, "matches official matrix", matched, flush=True)
        np.savez_compressed(out/f"predictions_{seed}_{split}.npz", labels=y, probabilities=probs,
                            features=features, ids=frame.origin_id.to_numpy(dtype=str))
        with GradCAM(model) as cam:
            for k, origin in enumerate(ids):
                idx = frame.index[frame.origin_id==origin].item()
                x, label = ds[idx]
                assert label == k
                mask, guess, _ = cam.generate(x)
                img = cv2.imread(str(ds.filepaths[idx]), cv2.IMREAD_GRAYSCALE)
                for a in cam_axes[j*2:j*2+2,k]:
                    a.imshow(img, cmap="gray", vmin=0, vmax=255)
                    a.set_xticks([])
                    a.set_yticks([])
                cam_axes[2*j,k].set_title(classes[k], fontsize=10, weight="bold")
                ax = cam_axes[2*j+1,k]
                ax.imshow(mask, cmap="inferno", alpha=.57, vmin=0, vmax=1)
                ax.set_xlabel(classes[guess], color=COLORS[0 if guess==k else 1], weight="bold")
        cam_axes[2*j,0].set_ylabel(SPLITS[split])
        cam_axes[2*j+1,0].set_ylabel("Grad-CAM")
        coords = TSNE(n_components=2, perplexity=30, random_state=42, init="pca",
                      learning_rate="auto", n_jobs=1).fit_transform(features)
        ax = ts_axes[j]
        ax.set_title(SPLITS[split], loc="left", weight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        for k, color in enumerate(COLORS):
            binary = (y == k).astype(int)
            ax.scatter(*coords[y==k].T, c=color, s=15, alpha=.83, label=classes[k])
            fpr, tpr, _ = roc_curve(binary, probs[:,k])
            precision, recall, _ = precision_recall_curve(binary, probs[:,k])
            auc = roc_auc_score(binary, probs[:,k])
            ap = average_precision_score(binary, probs[:,k])
            summaries.append(dict(seed=seed, split=split, label=classes[k], auc=auc, ap=ap,
                                  matrix_matches=matched, example_id=ids[k]))
            pr_axes[j,0].plot(fpr,tpr,color=color,lw=1.6,label=f"{SHORT[k]}  {auc:.4f}")
            pr_axes[j,1].step(recall,precision,color=color,lw=1.6,where="post",label=f"{SHORT[k]}  {ap:.4f}")
        ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5,-.03), frameon=False)
        for a, title, xlab, ylab in zip(pr_axes[j], ["ROC · AUC", "Precision–Recall · AP"],
                                       ["False positive rate","Recall"], ["True positive rate","Precision"]):
            a.set(xlabel=xlab, ylabel=ylab, xlim=(-.02,1.02), ylim=(-.02,1.03))
            a.set_title(SPLITS[split]+"    /    "+title, loc="left", weight="bold")
            a.legend(loc="lower right", fontsize=8, ncol=2)
            a.grid(color="#e3eaec", alpha=.7)
        pr_axes[j,0].plot([0,1],[0,1],"--",color="#9cacba",lw=1)
        pr_axes[j,1].axhline(1/6,ls="--",color="#9cacba",lw=1)
    for name, fig in (("gradcam",fig_cam),("tsne",fig_ts),("roc_pr",fig_pr)):
        save(fig, out/f"{name}_{seed}.png")
    pd.DataFrame(summaries).to_csv(out/f"diagnostics_{seed}.csv",index=False)


def pm(series):
    x = np.asarray(series, dtype=float)
    assert x.shape==(3,) and np.isfinite(x).all()
    return f"{x.mean():.2f} ± {x.std(ddof=1):.2f}"


def compare_data(reports, baseline):
    """Reference values transcribed from the user's supplied team report, all in percent."""
    cols = ["val", "test_neu_clean", "test_enriched", "test_blur", "test_glare"]
    values = []
    for label, params, cost, scores in [
        ("MobileNetV2",2.232,.326,["97.27 ± 0.61","98.44 ± 1.50","87.50 ± 2.23","58.44 ± 8.29","97.60 ± 1.27"]),
        ("CBAM-MobileNetV2",2.261,.327,["96.00 ± 0.17","98.79 ± 0.65","84.57 ± 1.38","62.16 ± 10.68","95.58 ± 2.71"]),
        ("CA-MS-MobileNetV2",2.612,.338,["96.88 ± 0.17","99.45 ± 0.28","87.75 ± 2.96","62.01 ± 1.18","98.52 ± 0.70"]),
        ("EfficientNet-B0",4.015,.414,["97.47 ± 0.45","99.07 ± 0.42","89.93 ± 1.44","54.10 ± 7.51","97.12 ± 1.15"]),
    ]:
        values.append([label,f"{params:.3f}",f"{cost:.3f}",*scores])
    for label, source, key in [("MobileViT-S V1",baseline,"flops_g"),("MobileViT-S V4",reports,"macs_g")]:
        values.append([label,f"{source[42]['params_m']:.3f}",f"{source[42][key]:.3f}",
                       *[pm([source[s]["splits"][splt]["macro_f1"] for s in SEEDS]) for splt in cols]])
    return pd.DataFrame(values,columns=["Mô hình","Params (M)","MACs (G)"]+[SPLITS[k] for k in cols])


def make_tables(histories, reports, baseline):
    milestones, split_rows, per_class, changes = [], [], [], []
    for seed,h in histories.items():
        hits = np.where(np.array(h["val_f1"]) >= .95)[0]
        milestones.append([seed, h["best_epoch"], f"{100*h['best_val_macro_f1']:.2f}",
                          f"{100*max(h['val_f1']):.2f}", int(hits[0]+1) if hits.size else "Chưa đạt",
                          f"{h['train_loss'][-1]:.4f}"])
    for split, label in SPLITS.items():
        metrics=[reports[s]["splits"][split] for s in SEEDS]
        n=metrics[0]["num_samples"]
        assert all(m["num_samples"]==n for m in metrics)
        split_rows.append([label,n,*[pm([m[k] for m in metrics]) for k in
                          ("accuracy","macro_precision","macro_recall","macro_f1")]])
        diffs=[m["macro_f1"]-baseline[s]["splits"][split]["macro_f1"] for m,s in zip(metrics,SEEDS)]
        changes.append([label,*[f"{x:+.2f}" for x in diffs],f"{np.mean(diffs):+.2f}"])
        for i,cls in enumerate(reports[42]["class_names"]):
            per_class.append([label,cls,sum(metrics[0]["confusion_matrix"][i]),
                              *[pm([m["per_class_"+key][cls] for m in metrics])
                                for key in ("precision","recall","f1")]])
    return {
        "milestones":pd.DataFrame(milestones,columns=["Seed","Epoch chọn","F1 chọn (%)","F1 cao nhất (%)",
                                                     "Epoch đầu ≥ 95%","Train loss cuối"]),
        "metrics":pd.DataFrame(split_rows,columns=["Tập","Ảnh/seed","Accuracy","Macro precision","Macro recall","Macro-F1"]),
        "per_class":pd.DataFrame(per_class,columns=["Tập","Lớp","Ảnh/seed","Precision","Recall","F1"]),
        "paired":pd.DataFrame(changes,columns=["Tập","Seed 42","Seed 123","Seed 2026","Trung bình"]),
        "comparison":compare_data(reports,baseline),
    }


def class_scores(reports, out):
    """Use the unrounded seed-wise F1 scores, including the two blur strengths."""
    classes = reports[42]["class_names"]
    grid = np.array([[np.mean([r["splits"][split]["per_class_f1"][label]
                               for r in reports.values()]) for label in classes] for split in SPLITS])
    fig, ax = plt.subplots(figsize=(11.4,4.1), layout="constrained")
    ax.imshow(grid, vmin=0, vmax=100, cmap="GnBu", aspect="auto")
    ax.set(xticks=range(6), xticklabels=classes, yticks=range(7), yticklabels=list(SPLITS.values()))
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=9)
    for i,j in np.ndindex(grid.shape):
        ax.text(j,i,f"{grid[i,j]:.2f}",ha="center",va="center",
                color="white" if grid[i,j]>68 else INK, weight="bold")
    save(fig,out/"classes.png")


def plot_paired(reports, baseline, out):
    fig, ax = plt.subplots(figsize=(11,3.7), layout="constrained")
    for i,(split,label) in enumerate(SPLITS.items()):
        diffs = [reports[s]["splits"][split]["macro_f1"]-baseline[s]["splits"][split]["macro_f1"] for s in SEEDS]
        ax.plot([min(diffs),max(diffs)],[i,i],lw=2,color="#cedbde",zorder=1)
        for j,(diff,seed) in enumerate(zip(diffs,SEEDS)):
            ax.scatter(diff,i+.13*(j-1),color=COLORS[j],label=str(seed) if not i else None,s=42,zorder=3)
    ax.axvline(0,color=INK,lw=1,ls="--")
    ax.set(yticks=range(7),yticklabels=list(SPLITS.values()),xlabel="Chênh lệch Macro-F1 giữa V4 và V1 (điểm phần trăm)")
    ax.invert_yaxis()
    ax.grid(axis="x",alpha=.2)
    ax.legend(bbox_to_anchor=(1,.6),loc="center left",frameon=False,title="Seed")
    save(fig,out/"differences.png")


STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f2f5f6;color:#163047;font:16px/1.58 system-ui,sans-serif}
main{max-width:1190px;margin:auto;padding:30px 4% 90px}header{background:#102f42;color:#fff;padding:34px 38px;border-radius:16px}
header p{color:#c9e1e1;margin-bottom:0}h1,h2,h3{line-height:1.22;letter-spacing:-.025em}
h1{font-size:clamp(28px,4vw,46px);margin:12px 0}h2{margin:0 0 20px;font-size:26px}h3{margin:30px 0 10px}
small,.sub{font-size:14px;color:#456075}header small{color:#8ae2cd;font-weight:700;letter-spacing:.1em}
section{padding:28px;background:white;border-top:4px solid #13796d;margin-top:24px;border-radius:8px;min-width:0}
nav{display:flex;gap:10px;flex-wrap:wrap;margin:20px 0}a{color:#076c65;text-underline-offset:3px}
nav a,button{border:1px solid #bed3d2;padding:7px 13px;border-radius:30px;text-decoration:none;font-size:14px;background:white;color:#075f58;cursor:pointer}
nav a:hover,button:hover,button[aria-pressed=true]{color:white;background:#106d65}button{margin:0 6px 6px 0}
.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.card{background:#e3f0ef;border-radius:10px;padding:15px}
.card b{display:block;font-size:25px;color:#115550}.card span{font-size:13px;color:#426573}
.scroll{overflow:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:9px 12px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#153e50;color:white}
tr:nth-child(even){background:#edf5f5}tbody tr:hover{background:#e1eeee}figure{margin:20px 0 26px}img{display:block;width:100%;height:auto}
figcaption{font-size:14px;color:#426071}summary{cursor:pointer;font-weight:650;margin:18px 0}
pre,code{white-space:pre-wrap;overflow-wrap:anywhere}p{max-width:92ch}li{margin-bottom:10px}
@media(max-width:735px){.cards{grid-template-columns:1fr 1fr}section,header{padding:16px}main{padding:14px}h2{font-size:22px}}
@media print{body,main,section{background:white;padding:0}header{background:white;color:#14374d;padding:0}header p,header small{color:#163047}
nav,button{display:none}section{padding-top:16px}figure,tr,.card{break-inside:avoid}h2,h3{break-after:avoid}
[hidden],details>*{display:block!important}table{font-size:9px}td,th{padding:4px}.scroll{overflow:visible}img{max-height:78vh;object-fit:contain}}
"""


def render(out, env, histories, reports, baseline, tables, rows):
    def fig(name, caption):
        bits = base64.b64encode((out/f"{name}.png").read_bytes()).decode()
        return (f'<figure><img loading="lazy" alt="{escape(caption)}" src="data:image/png;base64,{bits}">'
                f'<figcaption>{escape(caption)}</figcaption></figure>')

    def table(frame):
        return '<div class="scroll">'+frame.to_html(index=False, border=0, escape=True)+'</div>'

    def score(key, source=reports):
        return np.mean([r["splits"][key]["macro_f1"] for r in source.values()])

    def delta(key):
        return score(key) - score(key,baseline)

    classes = reports[42]["class_names"]

    def class_change(split, select):
        pairs = []
        for label in classes:
            left, right = [np.mean([source[s]["splits"][split]["per_class_f1"][label]
                                    for s in SEEDS]) for source in (baseline, reports)]
            pairs.append((right-left, label, left, right))
        gap, label, left, right = select(pairs)
        return f"<b>{escape(label)}</b> từ {left:.2f}% lên {right:.2f}% ({gap:+.2f} điểm)" if gap > 0 else (
            f"<b>{escape(label)}</b> từ {left:.2f}% xuống {right:.2f}% ({gap:+.2f} điểm)")

    tags = " · ".join(f"{code} = {name}" for code,name in zip(SHORT,classes))
    cm = sum(np.array(r["splits"]["test_blur"]["confusion_matrix"]) for r in reports.values())
    f1 = np.mean([[r["splits"]["test_blur"]["per_class_f1"][c] for c in classes]
                  for r in reports.values()],axis=0)
    weak = int(f1.argmin())
    high = int(f1.argmax())
    errors = cm[weak].copy()
    errors[weak] = 0
    direction = int(errors.argmax())
    checkpoint = ", ".join(f"{s} → {h['best_epoch']}" for s,h in histories.items())
    up = max(list(SPLITS)[1:],key=delta)
    down = min(list(SPLITS)[1:],key=delta)
    seed_buttons = "".join(f'<button onclick="seed({s})" data-seed="{s}">{s}</button>' for s in SEEDS)
    controls = ('<div class="buttons">Chọn seed &nbsp; '+seed_buttons+
                '<button onclick="seed(0)" data-seed="0" aria-pressed="true">Tất cả</button></div>')
    matrix = "".join(f'<div data-group="{s}"><h3>Seed {s}</h3>'+
                     fig(f"matrix_{s}",f"Seed {s} · Tỷ lệ theo hàng (%). Dấu chấm biểu thị 0 ảnh.")+"</div>" for s in SEEDS)
    diagnostics = pd.concat([pd.read_csv(out/f"diagnostics_{s}.csv") for s in SEEDS])
    extras = "".join(f'<div data-group="{s}"><h3>Seed {s}</h3>'+
        fig(f"gradcam_{s}", "Grad-CAM tại conv_head cho lớp dự đoán. Nhãn trên là lớp thật, nhãn dưới là dự đoán. Màu cam ở tên lớp đánh dấu dự đoán sai.")+
        fig(f"tsne_{s}", "t-SNE trên vector 640 chiều, 360 ảnh mỗi tập. Perplexity 30, random_state 42. Hai phép chiếu độc lập.")+
        fig(f"roc_pr_{s}", "ROC và Precision–Recall theo cách một lớp so với phần còn lại. Chú giải ghi AUC hoặc Average Precision. Đường đứt là mức tham chiếu ngẫu nhiên.")+
        "</div>" for s in SEEDS)
    matching = ("Các ma trận của lần suy luận trực quan hóa đều khớp với đánh giá chính."
                if diagnostics.matrix_matches.all() else
                "Một số dự đoán khi dựng hình khác lần đánh giá chính. Bảng số liệu dùng kết quả gốc, xem cột matrix_matches trong diagnostics.")
    cards = "".join(f'<div class="card">{SPLITS[key]}<b>{score(key):.2f}%</b><span>{delta(key):+.2f} điểm so với V1</span></div>'
                    for key in ("test_neu_clean","test_enriched","test_blur","test_glare"))
    changes = "".join(f"<li><b>{SPLITS[k]}</b> đạt {score(k):.2f}% so với {score(k,baseline):.2f}% của V1 ({delta(k):+.2f} điểm phần trăm).</li>"
                      for k in ("test_neu_clean","test_enriched","test_blur","test_glare"))
    config_keys = ["seeds","epochs","batch_size","pretrained","input_mode","image_size","optimizer",
                   "learning_rate","weight_decay","scheduler","warmup_epochs","eta_min","label_smoothing",
                   "early_stopping_patience","grad_clip_norm","dropout","amp","torch","timm","opencv"]
    config = pd.DataFrame([[k,str(env[k])] for k in config_keys],columns=["Tham số","Giá trị"])
    platforms = pd.DataFrame(rows).groupby(["seed","platform"],sort=False).epoch.agg(["min","max","size"]).reset_index()
    platforms.columns = ["Seed","Nền tảng","Epoch đầu","Epoch cuối","Số epoch"]
    nav = "".join(f'<a href="#s{i}">{i}. {txt}</a>' for i,txt in enumerate(
        ["Cấu hình","Huấn luyện","Nhầm lẫn","Kết quả","Trực quan","Nhận xét"],1))
    multiple = [str(r["seed"]) for r in env["runs"] if r.get("oom_fallback")]
    batch = "Batch vật lý 32" if not multiple else "Batch hiệu dụng 32, có tích lũy gradient ở seed "+", ".join(multiple)
    data_uri=base64.b64encode(json.dumps(rows,ensure_ascii=False,indent=2).encode()).decode()
    report = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MobileViT-S V4 · Phân loại khuyết tật bề mặt thép</title><style>{STYLE}</style></head><body><main>
<header><small>THỰC NGHIỆM THỊ GIÁC MÁY TÍNH &nbsp; / &nbsp; 06 LỚP</small>
<h1>MobileViT-S V4<br>Phân loại khuyết tật bề mặt thép</h1>
<p>Đặc trưng đa tỉ lệ và Squeeze-and-Excitation · 3 seed × 80 epoch · Tesla T4</p></header>
<nav>{nav}</nav><p><b>Macro-F1 trung bình trên các tập test</b></p><div class="cards">{cards}</div>
<section id="s1"><h2>1. Cấu hình huấn luyện</h2>
<p>MobileViT-S khởi tạo từ đầu trên 6.600 ảnh huấn luyện. Ba kênh đầu vào gồm ảnh xám, CLAHE và độ lớn gradient Sobel.
Thống kê chuẩn hóa được tính trên tập huấn luyện. {batch}, AMP FP16. Bộ ROI dùng phiên bản roi224-v1.0.0.</p>
<p>Các khối MV2 trích xuất kết cấu cục bộ qua tích chập theo kênh. Trong khối MobileViT, Unfold gom vị trí tương ứng giữa các mảnh ảnh, Transformer liên hệ các vùng xa nhau rồi Fold đưa đặc trưng về lưới ảnh. V4 thêm hai nhánh depthwise 3 × 3 và 5 × 5 sau khối hợp nhất ở ba tầng cuối. Kết quả qua phép chiếu 1 × 1, cộng đường tắt rồi SE dùng trung bình toàn cục để điều chỉnh trọng số từng kênh.</p>
{table(platforms)}<details><summary>Xem toàn bộ siêu tham số và phiên bản thư viện</summary>{table(config)}
<p class="sub">Mã huấn luyện <code>{escape(env["commit"])}</code><br>SHA-256 manifest <code>{escape(env["manifest_lock_sha256"])}</code></p></details>
</section><section id="s2"><h2>2. Mốc học và checkpoint theo validation</h2>
{table(tables['milestones'])}<p>Chọn checkpoint theo Macro-F1 trên 342 ảnh validation. Khi sai khác không quá 0,00001 trên thang 0–1, ưu tiên loss thấp hơn. Mốc 95% chỉ mô tả tốc độ hội tụ.</p>
{fig("learning","Các chấm đánh dấu epoch được chọn theo validation. Học đủ 80 epoch cho cả ba seed.")}
<a download="mobilevit_v4_all_epochs.json" href="data:application/json;base64,{data_uri}">Tải dữ liệu 240 epoch dạng JSON</a>
<details><summary>Xem số liệu từng epoch</summary>{controls}
{"".join(f'<div data-group="{s}"><h3>Seed {s}</h3>'+table(pd.DataFrame([r for r in rows if r["seed"]==s])[["epoch","platform","train_loss","val_loss","train_acc","val_acc","val_f1","lr","best_epoch"]].round(8))+'</div>' for s in SEEDS)}
</details></section>
<section id="s3"><h2>3. Ma trận nhầm lẫn theo seed</h2><p>Hàng biểu thị nhãn thật, cột biểu thị dự đoán. Mỗi hàng được chuẩn hóa thành 100% trước khi làm tròn.</p>
<p class="sub">{tags}</p>{controls}{matrix}</section>
<section id="s4"><h2>4. Kết quả phân loại</h2>
<p>Đơn vị phần trăm. Mỗi ô ghi trung bình ± độ lệch chuẩn mẫu của ba seed. Tập nhòe gộp có 720 dự đoán từ hai phiên bản của cùng 360 ảnh NEU.</p>
{table(tables["metrics"])}
<h3>Khả năng nhận diện theo lớp</h3>
{fig("classes","F1 trung bình của từng lớp (%). Màu đậm tương ứng với F1 cao hơn.")}
<details><summary>Kết quả từng lớp trên 7 tập · 42 dòng</summary>{table(tables["per_class"])}</details>
<h3>So sánh Macro-F1 với các mô hình trong dự án</h3>{table(tables["comparison"])}
<p class="sub">Bốn dòng đầu trích từ bảng so sánh trong Bao_cao_EfficientNetB0.html do nhóm cung cấp. V1 và V4 dùng báo cáo đánh giá theo từng seed. MACs (G) là số phép nhân–cộng do THOP đo trên ảnh 224 × 224. Không xếp hạng độ trễ giữa các thiết bị.</p>
<h3>Chênh lệch V4 trừ V1 theo cùng seed</h3>{table(tables["paired"])}
{fig("differences","Mỗi chấm là một cặp seed trên cùng tập ảnh. Giá trị dương nghĩa là V4 đạt Macro-F1 cao hơn.")}
</section><section id="s5"><h2>5. Trực quan hóa</h2>
<p>Dùng cùng sáu ảnh đầu tiên theo từng lớp trong manifest NEU Clean và bản nhòe 11 px tương ứng cho Grad-CAM. t-SNE và đường cong dùng toàn bộ 360 ảnh của mỗi tập. {matching}</p>
<p class="sub">{tags}</p>{controls}{extras}</section>
<section id="s6"><h2>6. Nhận xét và giới hạn</h2>
<p>Ba checkpoint theo seed và epoch lần lượt là {checkpoint}. Chênh lệch Macro-F1 cao nhất giữa V4 và V1 xuất hiện ở {SPLITS[up]} ({delta(up):+.2f} điểm), chênh lệch thấp nhất ở {SPLITS[down]} ({delta(down):+.2f} điểm).</p>
<ul>{changes}</ul>
<p>Trên Enriched, thay đổi F1 lớn nhất theo hướng tăng thuộc về lớp {class_change("test_enriched",max)}.
Trên tập nhòe 11 px, mức giảm F1 lớn nhất thuộc về lớp {class_change("test_blur_11px",min)}.
Các số này so sánh cùng một lớp qua hai kiến trúc, lấy trung bình trên ba seed.</p>
<p>Macro-F1 khi nhòe chuyển từ {score('test_blur_7px'):.2f}% ở 7 px sang {score('test_blur_11px'):.2f}% ở 11 px. Trên tập nhòe gộp, lớp có F1 thấp nhất là <b>{classes[weak]}</b> ({f1[weak]:.2f}%), cao nhất là <b>{classes[high]}</b> ({f1[high]:.2f}%). Trong {int(cm[weak].sum())} lượt dự đoán cho {classes[weak]}, có {int(errors[direction])} lượt bị gán thành {classes[direction]}.</p>
<p>Độ nhòe có thể làm suy giảm biên nhỏ trên kênh Sobel. Hai nhánh tích chập và SE cùng thay đổi trong V4 nên so sánh với V1 chỉ đo tác động kết hợp. Muốn xác định tác động riêng của mỗi thành phần cần thêm thí nghiệm tách biệt.</p>
<p>Enriched gồm 140 ROI Severstal và 70 ảnh X-SDD. Cả hai nguồn cũng có mặt trong tập train. Ba seed dùng chung cách chia ảnh. Độ lệch chuẩn phản ánh biến thiên do huấn luyện trên cách chia này. Grad-CAM và t-SNE hỗ trợ diễn giải định tính.</p>
</section></main><script>function seed(s){{document.querySelectorAll('[data-group]').forEach(e=>e.hidden=!!s&&Number(e.dataset.group)!==s);
document.querySelectorAll('[data-seed]').forEach(e=>e.setAttribute('aria-pressed',Number(e.dataset.seed)===s?'true':'false'))}}</script></body></html>"""
    return report


def build(handoff, log, out, device):
    os.chdir(ROOT)
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    env, histories, reports = validate(handoff)
    rows = read(log)
    assert len(rows)==len({(r["seed"],r["epoch"]) for r in rows})==240
    for row in rows:
        h = histories[row["seed"]]
        i = row["epoch"]-1
        assert 0 <= i < 80 and row["lr"]==h["lrs"][i]
        assert all(row[k]==h[k][i] for k in ("train_acc","train_loss","val_acc","val_loss","val_f1"))
    base = ROOT/"reports/mobilevit_s/full_bs32_3seeds_v1"
    baseline = {s:read(base/f"mobilevit_s_seed{s}_evaluation.json") for s in SEEDS}
    assert read(base/"environment.json")["manifest_lock_sha256"]==env["manifest_lock_sha256"]
    tables = make_tables(histories, reports, baseline)
    for name, frame in tables.items():
        frame.to_csv(out/f"{name}.csv",index=False,encoding="utf-8-sig")
    learning(histories, out)
    class_scores(reports, out)
    plot_paired(reports, baseline, out)
    for report in reports.values():
        matrices(report, out)
        explain(handoff, report, out, device)
    html = render(out,env,histories,reports,baseline,tables,rows)
    path = out/"Bao_cao_MobileViT_S_V4.html"
    path.write_text(html, encoding="utf-8")
    print("HTML", path, flush=True)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--handoff",type=Path,required=True)
    parser.add_argument("--log",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    args=parser.parse_args()
    build(args.handoff.resolve(),args.log.resolve(),args.out.resolve(),args.device)
