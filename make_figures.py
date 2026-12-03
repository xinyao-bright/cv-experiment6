"""Render measured FashionMNIST transfer-learning results as report figures."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


MODELS = ("finetune", "frozen_pretrained", "frozen_random")
NAMES = {
    "finetune": "A 预训练全参数微调",
    "frozen_pretrained": "B 预训练冻结特征",
    "frozen_random": "C 随机冻结特征",
}
COLORS = {"finetune": "#21786d", "frozen_pretrained": "#3262a8", "frozen_random": "#c57a2c"}
CLASS_NAMES = ["T恤/上衣", "长裤", "套头衫", "连衣裙", "外套", "凉鞋", "衬衫", "运动鞋", "包", "短靴"]


def save_figure(figure, destination):
    figure.savefig(destination, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(figure)


def histories_from_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [{k: v if k == "model" else float(v) for k, v in row.items()}
                for row in csv.DictReader(stream)]


def draw_learning_curves(histories, summary, output):
    figure, axes = plt.subplots(2, 2, figsize=(12, 7.8), layout="constrained")
    panels = [("train_loss", "训练交叉熵", "损失"), ("val_loss", "验证交叉熵", "损失"),
              ("train_accuracy", "训练准确率", "准确率 / %"), ("val_accuracy", "验证准确率", "准确率 / %")]
    for axis, (key, title, ylabel) in zip(axes.flat, panels):
        for name in MODELS:
            rows = [r for r in histories if r["model"] == name]
            factor = 100 if "accuracy" in key else 1
            axis.plot([r["epoch"] for r in rows], [r[key]*factor for r in rows],
                      label=NAMES[name], color=COLORS[name], linewidth=1.8, marker="o", markersize=3)
            if key == "val_loss":
                selected = summary["models"][name]["best_epoch"]
                record = next(r for r in rows if r["epoch"] == selected)
                axis.scatter(selected, record[key], s=85, marker="*", color=COLORS[name], zorder=4)
        axis.set(title=title, xlabel="训练轮次", ylabel=ylabel)
        axis.grid(alpha=.22)
        axis.set_xticks(sorted({int(row["epoch"]) for row in histories}))
        if "accuracy" in key:
            axis.set_ylim(0, 102)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    figure.suptitle("三组共享数据划分的训练与验证记录  ·  星号标出验证损失选中轮次", fontsize=15)
    save_figure(figure, output / "learning_curves.png")


def draw_metrics(summary, output):
    figure, axis = plt.subplots(figsize=(10.2, 5.1), layout="constrained")
    x = np.arange(3)
    for offset, key, label, color in [(-.18, "accuracy", "测试准确率", "#3262a8"),
                                    (.18, "macro_f1", "测试宏平均 F1", "#21786d")]:
        values = [summary["models"][name]["clean"][key]*100 for name in MODELS]
        bars = axis.bar(x+offset, values, .34, label=label, color=color)
        axis.bar_label(bars, labels=[f"{v:.2f}" for v in values], padding=3, fontsize=11)
    axis.set(title="最终测试结果  ·  每类 100 张，共 1,000 张", ylabel="百分比 / %", ylim=(0, 107),
             xticks=x, xticklabels=[NAMES[name] for name in MODELS])
    axis.grid(axis="y", alpha=.2)
    axis.set_axisbelow(True)
    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False)
    save_figure(figure, output / "metrics_comparison.png")


def draw_confusions(summary, output):
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.6), layout="constrained")
    for axis, name in zip(axes, MODELS):
        matrix = np.asarray(summary["models"][name]["clean"]["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
        for (row, col), count in np.ndenumerate(matrix):
            if count:
                axis.text(col, row, str(count), ha="center", va="center", fontsize=8,
                          color="white" if count > 50 else "#20344d")
        axis.set(title=NAMES[name], xlabel="预测类别编号", ylabel="真实类别编号", xticks=range(10), yticks=range(10))
    figure.suptitle("测试集混淆矩阵  ·  各组共用 0–100 色标", fontsize=15)
    save_figure(figure, output / "confusion_matrices.png")

    figure, axis = plt.subplots(figsize=(8.6, 7.4), layout="constrained")
    matrix = np.asarray(summary["models"]["finetune"]["clean"]["confusion_matrix"])
    image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    for (row, col), count in np.ndenumerate(matrix):
        if count:
            axis.text(col, row, str(count), ha="center", va="center", fontsize=10,
                      color="white" if count > 50 else "#20344d")
    labels = [f"{i} {name}" for i, name in enumerate(CLASS_NAMES)]
    axis.set(title="A 组全参数微调的逐类混淆", xlabel="预测类别", ylabel="真实类别",
             xticks=range(10), yticks=range(10), xticklabels=labels, yticklabels=labels)
    axis.tick_params(axis="x", labelrotation=45)
    plt.setp(axis.get_xticklabels(), ha="right", rotation_mode="anchor")
    figure.colorbar(image, ax=axis, shrink=.8, label="样本数")
    save_figure(figure, output / "confusion_finetune.png")


def draw_class_f1(summary, output):
    figure, axis = plt.subplots(figsize=(12.4, 5.3), layout="constrained")
    for name in MODELS:
        values = [item["f1"]*100 for item in summary["models"][name]["clean"]["per_class"]]
        axis.plot(range(10), values, marker="o", markersize=5, color=COLORS[name], label=NAMES[name])
    axis.set(title="逐类 F1  ·  固定每类测试样本数为 100", xlabel="服装类别", ylabel="F1 / %",
             xticks=range(10), xticklabels=CLASS_NAMES, ylim=(0,102))
    axis.tick_params(axis="x", labelrotation=20)
    axis.grid(alpha=.22)
    figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", frameon=False, ncol=3)
    save_figure(figure, output / "class_f1.png")


def top_errors(probabilities, truth, limit=5):
    pred = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    wrong = np.flatnonzero(pred != truth)
    return wrong[np.argsort(-confidence[wrong], kind="stable")][:limit], pred, confidence


def draw_errors(arrays, output):
    figure, axes = plt.subplots(3, 5, figsize=(11.7, 8.3), layout="constrained")
    truth = arrays["test_labels"]
    for row, name in enumerate(MODELS):
        indices, pred, confidence = top_errors(arrays[f"{name}_probabilities"], truth)
        for col, axis in enumerate(axes[row]):
            axis.axis("off")
            if col >= len(indices):
                continue
            index = int(indices[col])
            axis.imshow(arrays["test_images"][index], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            source_index = int(arrays["test_indices"][index])
            axis.set_title(f"真值 {CLASS_NAMES[truth[index]]}\n预测 {CLASS_NAMES[pred[index]]}  {confidence[index]*100:.1f}%\n官方测试索引 {source_index}", fontsize=9)
        axes[row, 0].text(-.17, .5, NAMES[name], rotation=90, va="center", ha="right", transform=axes[row,0].transAxes, fontsize=11)
    figure.suptitle("高置信度误判  ·  每组固定按错误预测置信度降序取前 5 张", fontsize=15)
    save_figure(figure, output / "high_confidence_errors.png")


def reliability_bins(probabilities, truth, n_bins=10):
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == truth
    assignment = np.minimum((confidence*n_bins).astype(int), n_bins-1)
    means, accuracies, counts = [], [], []
    ece = 0.
    for i in range(n_bins):
        mask = assignment == i
        count = int(mask.sum())
        if count:
            mean_conf = float(confidence[mask].mean())
            acc = float(correct[mask].mean())
            means.append(mean_conf)
            accuracies.append(acc)
            counts.append(count)
            ece += count / len(truth) * abs(acc-mean_conf)
    return np.asarray(means), np.asarray(accuracies), np.asarray(counts), ece


def draw_reliability(arrays, output):
    figure, axes = plt.subplots(1, 3, figsize=(13.9, 5.0), layout="constrained")
    eces = {}
    for axis, name in zip(axes, MODELS):
        conf, acc, count, ece = reliability_bins(arrays[f"{name}_probabilities"], arrays["test_labels"])
        axis.plot([0,1], [0,1], linestyle="--", linewidth=1, color="#8f979f", label="置信度等于准确率")
        axis.plot(conf, acc, color=COLORS[name], linewidth=1.5)
        axis.scatter(conf, acc, s=28+count*.22, color=COLORS[name], alpha=.9)
        for x,y,n in zip(conf,acc,count):
            axis.annotate(str(n), (x,y), textcoords="offset points", xytext=(0,7), ha="center", fontsize=8)
        axis.set(title=f"{NAMES[name]}\n10 等宽分箱 ECE {ece*100:.2f}%", xlabel="分箱平均预测置信度",
                 ylabel="分箱实际准确率", xlim=(0,1.02), ylim=(0,1.07))
        axis.grid(alpha=.2)
        eces[name] = ece
    figure.suptitle("可靠性诊断  ·  圆点大小及数字表示分箱样本数", fontsize=15)
    save_figure(figure, output / "reliability.png")
    return eces


def draw_examples(arrays, output):
    labels = arrays["test_labels"]
    examples = [int(np.flatnonzero(labels == digit)[0]) for digit in range(10)]
    figure, axes = plt.subplots(2, 5, figsize=(12, 6.2), layout="constrained")
    for axis,index in zip(axes.flat,examples):
        axis.imshow(arrays["test_images"][index], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        source_index = int(arrays["test_indices"][index])
        axis.set_title(f"{labels[index]} {CLASS_NAMES[labels[index]]}  ·  #{source_index}", fontsize=10)
        lines = []
        for letter,name in zip("ABC",MODELS):
            pred = int(arrays[f"{name}_probabilities"][index].argmax())
            lines.append(f"{letter}→{pred}")
        axis.set_xlabel("   ".join(lines), fontsize=10)
        axis.set_xticks([])
        axis.set_yticks([])
    figure.suptitle("每类取测试子集首张并标注官方索引  ·  A/B/C 为三组实际预测", fontsize=14)
    save_figure(figure, output / "prediction_examples.png")


def draw_architecture(output):
    figure, axis = plt.subplots(figsize=(12,6.8), layout="constrained")
    axis.set_xlim(0,12)
    axis.set_ylim(0,7)
    axis.axis("off")
    def block(x,y,w,h,label,color="#eaf0f6"):
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.06,rounding_size=0.08",linewidth=1.2,edgecolor="#6b7c8e",facecolor=color)
        axis.add_patch(patch)
        axis.text(x+w/2,y+h/2,label,ha="center",va="center",fontsize=12)
    def arrow(x0,y0,x1,y1):
        axis.annotate("",(x1,y1),(x0,y0),arrowprops={"arrowstyle":"->","linewidth":1.3,"color":"#5f6c77"})
    block(4.8,5.75,2.4,.65,"输入特征图")
    centers=[1.4,4.4,7.4,10.4]
    arrow(6,5.7,6,5.5)
    axis.plot([centers[0],centers[-1]],[5.45,5.45],color="#5f6c77",linewidth=1.3)
    for x in centers:
        arrow(x,5.45,x,4.6 if x==centers[0] else 5.3)
    block(.35,3.75,2.1,.8,"1×1 卷积")
    block(3.35,4.6,2.1,.65,"1×1 卷积")
    block(3.35,3.1,2.1,.65,"5×5 卷积")
    arrow(4.4,4.55,4.4,3.8)
    block(6.35,4.6,2.1,.65,"1×1 卷积")
    block(6.35,3.25,2.1,.65,"3×3 卷积")
    block(6.35,1.9,2.1,.65,"3×3 卷积")
    arrow(7.4,4.55,7.4,3.95)
    arrow(7.4,3.2,7.4,2.6)
    block(9.35,4.6,2.1,.65,"3×3 平均池化")
    block(9.35,3.1,2.1,.65,"1×1 卷积")
    arrow(10.4,4.55,10.4,3.8)
    block(4.35,.3,3.3,.7,"按通道拼接",color="#e5f1ec")
    for x,y in [(1.4,3.7),(4.4,3.05),(7.4,1.85),(10.4,3.05)]:
        arrow(x,y,x,1.4)
    axis.plot([centers[0],centers[-1]],[1.35,1.35],color="#5f6c77",linewidth=1.3)
    arrow(6,1.35,6,1.05)
    axis.set_title("Inception-A 型四分支结构示意",fontsize=16,pad=15)
    save_figure(figure, output / "inception_branches.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=Path(__file__).resolve().parent/"results")
    args=parser.parse_args()
    output=args.results/"figures"
    output.mkdir(exist_ok=True,parents=True)
    summary=json.loads((args.results/"summary.json").read_text(encoding="utf-8"))
    arrays=np.load(args.results/"analysis.npz")
    plt.rcParams.update({"font.family":"sans-serif","font.sans-serif":["SimSun","Songti SC","DejaVu Sans"],
                         "axes.unicode_minus":False,"font.size":11,"axes.titlepad":10,
                         "axes.spines.top":False,"axes.spines.right":False})
    draw_learning_curves(histories_from_csv(args.results/"histories.csv"),summary,output)
    draw_metrics(summary,output)
    draw_confusions(summary,output)
    draw_class_f1(summary,output)
    draw_errors(arrays,output)
    eces=draw_reliability(arrays,output)
    draw_examples(arrays,output)
    draw_architecture(output)
    (args.results/"figure_diagnostics.json").write_text(json.dumps({"ece_10_equal_width_bins":eces},indent=2),encoding="utf-8")
    print(f"Saved {len(list(output.glob('*.png')))} measured-result figures to {output}")


if __name__=="__main__":
    main()
