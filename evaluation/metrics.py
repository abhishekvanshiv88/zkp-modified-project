"""
metrics.py
----------
Saves all round results to CSV and generates publication-quality plots.

Plots produced (saved to results/):
  1. loss_curve.png            — training loss per round (ZKP-secured run)
  2. accuracy_curve.png        — accuracy / F1 / precision / recall per round
  3. proof_overhead.png        — ZKP time vs gradient size (Objective 3)
  4. device_feasibility.png    — IoT device feasibility bar chart (Objective 3)
  5. confusion_matrix.png      — per-class confusion matrix heatmap
  6. per_class_f1.png          — F1 score per traffic class (TON_IoT class label)
  7. loss_comparison.png       — plain FedAvg vs ZKP-secured FedAvg loss
  8. accuracy_comparison.png   — plain FedAvg vs ZKP-secured FedAvg accuracy
  9. overhead_comparison.png   — per-round server time, plain vs ZKP-secured
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from typing import List, Optional

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.dpi":        150,
    "font.family":       "DejaVu Sans",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "lines.linewidth":   2,
    "legend.framealpha": 0.9,
})
PALETTE = ["#2196F3", "#4CAF50", "#F44336", "#FF9800", "#9C27B0"]


# ── CSV Export ────────────────────────────────────────────────────────────────

def save_results_csv(round_history, benchmark_results):
    # Round metrics
    path = os.path.join(RESULTS_DIR, "round_metrics.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "round", "accepted", "rejected", "global_loss",
            "accuracy", "f1_weighted", "f1_macro",
            "precision_macro", "recall_macro", "avg_train_acc",
            "avg_verify_ms", "agg_time_ms",
        ])
        for r in round_history:
            w.writerow([
                r.round_num, len(r.accepted_clients), len(r.rejected_clients),
                f"{r.global_loss_estimate:.6f}", f"{r.accuracy:.6f}",
                f"{r.f1_weighted:.6f}", f"{r.f1_macro:.6f}",
                f"{r.precision_macro:.6f}", f"{r.recall_macro:.6f}",
                f"{r.avg_train_acc:.6f}",
                f"{np.mean(list(r.verification_times_ms.values())):.2f}",
                f"{r.aggregation_time_ms:.2f}",
            ])
    print(f"  Saved: {path}")

    # Benchmark metrics
    bpath = os.path.join(RESULTS_DIR, "benchmark_metrics.csv")
    with open(bpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "gradient_params", "proof_gen_ms", "verify_ms",
            "proof_gen_std_ms", "verify_std_ms", "proof_size_bytes",
            "peak_memory_mb", "communication_bytes", "training_time_ms",
            "overhead_ratio"
        ])
        for b in benchmark_results:
            w.writerow([
                b.gradient_size, f"{b.proof_gen_time_ms:.2f}",
                f"{b.verify_time_ms:.2f}", f"{b.proof_gen_std_ms:.2f}",
                f"{b.verify_std_ms:.2f}", b.proof_size_bytes,
                f"{b.peak_memory_mb:.4f}", b.communication_bytes,
                f"{b.training_time_ms:.2f}", f"{b.overhead_ratio:.3f}",
            ])
    print(f"  Saved: {bpath}")


def save_comparison_csv(baseline_history, zkp_history):
    """Per-round plain-FedAvg vs ZKP-secured metrics, side by side."""
    path = os.path.join(RESULTS_DIR, "comparison_metrics.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "round",
            "baseline_loss", "zkp_loss",
            "baseline_accuracy", "zkp_accuracy",
            "baseline_agg_time_ms", "zkp_agg_time_ms",
        ])
        for rb, rz in zip(baseline_history, zkp_history):
            w.writerow([
                rb.round_num,
                f"{rb.global_loss_estimate:.6f}", f"{rz.global_loss_estimate:.6f}",
                f"{rb.accuracy:.6f}", f"{rz.accuracy:.6f}",
                f"{rb.aggregation_time_ms:.2f}", f"{rz.aggregation_time_ms:.2f}",
            ])
    print(f"  Saved: {path}")


# ── Plot 1: Loss Curve ────────────────────────────────────────────────────────

def plot_loss_curve(round_history, client_updates_per_round):
    fig, ax = plt.subplots(figsize=(8, 5))
    rounds = [r.round_num for r in round_history]

    ax.plot(rounds, [r.global_loss_estimate for r in round_history],
            "o-", color=PALETTE[0], linewidth=2.5, label="Global Avg Loss")

    if client_updates_per_round:
        all_ids = sorted(set(u.client_id
                             for updates in client_updates_per_round
                             for u in updates))
        for cid in all_ids:
            losses = []
            for updates in client_updates_per_round:
                match = [u for u in updates if u.client_id == cid]
                losses.append(match[0].train_loss if match else None)
            valid = [(r, l) for r, l in zip(rounds, losses) if l is not None]
            if valid:
                rs, ls = zip(*valid)
                ax.plot(rs, ls, "-", color=PALETTE[cid % len(PALETTE)],
                        alpha=0.65, label=f"Client {cid}")

    ax.set_xlabel("Federated Learning Round")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss per FL Round\n(TON_IoT — ZKP-Secured FedAvg)")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    plt.tight_layout()
    _save("loss_curve.png")


# ── Plot 2: Accuracy & Metrics Curve ─────────────────────────────────────────

def plot_accuracy_curve(round_history):
    fig, ax = plt.subplots(figsize=(8, 5))
    rounds = [r.round_num for r in round_history]

    ax.plot(rounds, [r.accuracy        for r in round_history], "o-", color=PALETTE[0], label="Accuracy")
    ax.plot(rounds, [r.f1_weighted     for r in round_history], "s-", color=PALETTE[1], label="F1 (weighted)")
    ax.plot(rounds, [r.f1_macro        for r in round_history], "^-", color=PALETTE[2], label="F1 (macro)")
    ax.plot(rounds, [r.precision_macro for r in round_history], "D-", color=PALETTE[3], label="Precision (macro)")
    ax.plot(rounds, [r.recall_macro    for r in round_history], "v-", color=PALETTE[4], label="Recall (macro)")

    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Federated Learning Round")
    ax.set_ylabel("Score")
    ax.set_title("Global Model Evaluation Metrics per Round\n(TON_IoT — ZKP-Secured FedAvg)")
    ax.legend(loc="lower right")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    plt.tight_layout()
    _save("accuracy_curve.png")


# ── Plot 3: ZKP Overhead ──────────────────────────────────────────────────────

def plot_proof_overhead(benchmark_results):
    measurements = sorted(benchmark_results, key=lambda b: b.gradient_size)
    sizes = [b.gradient_size for b in measurements]
    proof_ms = [b.proof_gen_time_ms for b in measurements]
    verify_ms = [b.verify_time_ms for b in measurements]
    overhead = [b.overhead_ratio for b in measurements]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    positions = np.arange(len(sizes))
    ax1.plot(positions, proof_ms, "o-", color=PALETTE[0],
             linewidth=2, markersize=6, label="Proof Generation")
    ax1.plot(positions, verify_ms, "s-", color=PALETTE[1],
             linewidth=2, markersize=6, label="Verification")
    ax1.set_xticks(positions, [str(size) for size in sizes])
    ax1.set_xlabel("Number of Model-Update Parameters")
    ax1.set_ylabel("Time (ms)")
    ax1.set_title("ZKP Proof Generation and Verification Time Across Model-Update Sizes",
                  fontsize=11)
    ax1.set_ylim(bottom=0)
    ax1.legend()

    ax2.bar([str(size) for size in sizes], overhead,
            color=PALETTE[2], alpha=0.8, edgecolor="white")
    ax2.axhline(1.0, color="red", linestyle="--", alpha=0.7, label="1× baseline")
    ax2.set_xlabel("Number of Model-Update Parameters")
    ax2.set_ylabel("Overhead Ratio")
    ax2.set_title("ZKP Overhead Ratio vs Model-Update Size", fontsize=11)
    ax2.legend()

    plt.suptitle("ZKP Computational Overhead — IoT Benchmark",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=(0, 0, 1, 0.94))
    _save("proof_overhead.png")


# ── Plot 4: Device Feasibility ────────────────────────────────────────────────

def plot_device_feasibility(benchmark_results):
    devices   = {"RPi Zero\n(256MB)": 10, "ESP32-S3\n(512KB)": 100,
                 "RPi 4\n(4GB)": 2, "Edge Server\n(16GB)": 1}
    median_ms = float(np.median([b.proof_gen_time_ms for b in benchmark_results]))
    estimated = {d: median_ms * f for d, f in devices.items()}
    threshold = 5000

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [PALETTE[1] if v < threshold else PALETTE[2]
              for v in estimated.values()]
    bars = ax.bar(estimated.keys(), estimated.values(),
                  color=colors, alpha=0.85, edgecolor="white", width=0.5)

    ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5,
               label=f"Feasibility threshold ({threshold}ms)")
    ax.set_ylabel("Estimated Proof Generation Time (ms)")
    ax.set_title("ZKP Feasibility Across IoT Device Tiers")
    ax.set_yscale("log")
    ax.legend()

    for bar, val in zip(bars, estimated.values()):
        label = "FEASIBLE" if val < threshold else "TOO HEAVY"
        color = PALETTE[1] if val < threshold else PALETTE[2]
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.1, label,
                ha="center", va="bottom", fontsize=9,
                color=color, fontweight="bold")

    plt.tight_layout()
    _save("device_feasibility.png")


# ── Plot 5: Confusion Matrix ──────────────────────────────────────────────────

def plot_confusion_matrix(cm: np.ndarray, class_names: List[str]):
    if cm.size == 0:
        return
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                ax=ax, linewidths=0.5,
                cbar_kws={"label": "Normalised Count"})
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title("Confusion Matrix — Global Model (Normalised)\nTON_IoT Network Traffic Classification")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    _save("confusion_matrix.png")


# ── Plot 6: Per-class F1 ──────────────────────────────────────────────────────

def plot_per_class_metrics(classification_rep: str, class_names: List[str]):
    f1_scores = {}
    for line in classification_rep.strip().split("\n"):
        parts = line.split()
        if len(parts) >= 5 and parts[0] in class_names:
            try:
                f1_scores[parts[0]] = float(parts[3])
            except ValueError:
                pass
    if not f1_scores:
        return

    names  = list(f1_scores.keys())
    scores = list(f1_scores.values())
    colors = [PALETTE[1] if s >= 0.7 else PALETTE[3] if s >= 0.4 else PALETTE[2]
              for s in scores]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, scores, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(0.7, color="green",  linestyle="--", alpha=0.6, label="Good (≥0.70)")
    ax.axhline(0.4, color="orange", linestyle="--", alpha=0.6, label="Moderate (≥0.40)")
    ax.set_ylim(0, 1.1)
    ax.set_xlabel("Traffic Class")
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score — TON_IoT Traffic Classification\nZKP-Secured Federated Learning")
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02, f"{score:.2f}",
                ha="center", fontsize=9)
    plt.tight_layout()
    _save("per_class_f1.png")


# ── Plot 7: Loss Comparison — Plain FedAvg vs ZKP-Secured ────────────────────

def plot_loss_comparison(baseline_history, zkp_history):
    rounds = [r.round_num for r in zkp_history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds, [r.global_loss_estimate for r in baseline_history],
            "o-", color=PALETTE[3], linewidth=4, markersize=8, alpha=0.5, label="Plain FedAvg (no ZKP)")
    ax.plot(rounds, [r.global_loss_estimate for r in zkp_history],
            "x--", color=PALETTE[0], linewidth=2, markersize=6, label="ZKP-Secured FedAvg")
    ax.set_xlabel("Federated Learning Round")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss — Plain FedAvg vs ZKP-Secured FedAvg\n"
                 "(near-identical curves ⇒ ZKP verification doesn't cost accuracy)")
    ax.legend()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    plt.tight_layout()
    _save("loss_comparison.png")


# ── Plot 8: Accuracy Comparison — Plain FedAvg vs ZKP-Secured ────────────────

def plot_accuracy_comparison(baseline_history, zkp_history):
    rounds = [r.round_num for r in zkp_history]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(rounds, [r.accuracy for r in baseline_history],
            "s-", color=PALETTE[3], linewidth=4, markersize=8, alpha=0.5, label="Plain FedAvg (no ZKP)")
    ax.plot(rounds, [r.accuracy for r in zkp_history],
            "x--", color=PALETTE[1], linewidth=2, markersize=6, label="ZKP-Secured FedAvg")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Federated Learning Round")
    ax.set_ylabel("Global Model Accuracy")
    ax.set_title("Accuracy — Plain FedAvg vs ZKP-Secured FedAvg")
    ax.legend(loc="lower right")
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    plt.tight_layout()
    _save("accuracy_comparison.png")


# ── Plot 9: Server-Side Overhead — Plain FedAvg vs ZKP-Secured ───────────────

def plot_overhead_comparison(baseline_history, zkp_history):
    rounds        = [r.round_num for r in zkp_history]
    baseline_ms   = [r.aggregation_time_ms for r in baseline_history]
    zkp_ms        = [r.aggregation_time_ms for r in zkp_history]

    x     = np.arange(len(rounds))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width/2, baseline_ms, width, label="Plain FedAvg (no ZKP)",
           color=PALETTE[3], alpha=0.85, edgecolor="white")
    ax.bar(x + width/2, zkp_ms, width, label="ZKP-Secured FedAvg",
           color=PALETTE[0], alpha=0.85, edgecolor="white")
    ax.set_xlabel("Federated Learning Round")
    ax.set_ylabel("Server-Side Round Time (ms)")
    ax.set_title("Per round server-side processing time : plain fedavg vs zkp secured fedavg")
    ax.set_xticks(x)
    ax.set_xticklabels([f"R{r}" for r in rounds], rotation=45, ha="right")
    ax.legend()
    plt.tight_layout()
    _save("overhead_comparison.png")


# ── Master Function ───────────────────────────────────────────────────────────

def generate_all_plots(round_history, benchmark_results,
                       client_updates_per_round,
                       confusion_mat, classification_rep, class_names,
                       baseline_round_history: Optional[list] = None):
    print("\n  Generating plots & CSVs...")
    save_results_csv(round_history, benchmark_results)
    plot_loss_curve(round_history, client_updates_per_round)
    plot_accuracy_curve(round_history)
    plot_proof_overhead(benchmark_results)
    plot_device_feasibility(benchmark_results)
    plot_confusion_matrix(confusion_mat, class_names)
    plot_per_class_metrics(classification_rep, class_names)

    if baseline_round_history:
        save_comparison_csv(baseline_round_history, round_history)
        plot_loss_comparison(baseline_round_history, round_history)
        plot_accuracy_comparison(baseline_round_history, round_history)
        plot_overhead_comparison(baseline_round_history, round_history)

    print(f"\n  All outputs saved to ./{RESULTS_DIR}/")


def _save(filename: str):
    path = os.path.join(RESULTS_DIR, filename)
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")