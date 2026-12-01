"""Evaluation harness (Stage 6).

Generates a 300-frame labeled synthetic dataset (5 ambients x 3 scenes x
20 replicates), classifies each frame with 4 configurations, computes
precision/recall/F1 and per-frame time, and writes results/evaluation_report.md.

Seeds are deterministic per cell so the exact dataset is reproducible:
for ambient a, scene index s, replicate r, seed = int(a*10)*1000 + s*100 + r.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
from thermoshield import (
    classify_frame,
    DetectionConfig,
    seed_rng,
    generate_clear,
    generate_person,
    generate_anomaly,
)

REPLICATES = 20
AMBIENTS = [18.0, 20.0, 22.0, 24.0, 26.0]
SCENES = [
    ("CLEAR", 0, generate_clear),
    ("PERSON", 1, generate_person),
    ("THERMAL ANOMALY", 2, generate_anomaly),
]
CONFIGS = [
    ("baseline", DetectionConfig()),
    ("filter", DetectionConfig(median_filter=True)),
    ("bg-aware", DetectionConfig(background_aware=True)),
    ("filter+bg", DetectionConfig(median_filter=True, background_aware=True)),
]
CLASSES = ["CLEAR", "PERSON", "THERMAL ANOMALY"]


def _stable_seed(ambient, scene_idx, replicate):
    """Deterministic per-cell seed (not Python's hash, which is salted)."""
    return int(ambient * 10) * 1000 + scene_idx * 100 + replicate


def build_dataset():
    """Return list of (frame, true_label)."""
    frames = []
    for ambient in AMBIENTS:
        for label, idx, gen_fn in SCENES:
            for r in range(REPLICATES):
                seed_rng(seed=_stable_seed(ambient, idx, r))
                frames.append((gen_fn(ambient=ambient), label))
    return frames


def evaluate(frames, config):
    """Return (predictions, per_frame_seconds)."""
    predictions, times = [], []
    for frame, _ in frames:
        t0 = time.perf_counter()
        predictions.append(classify_frame(frame, config=config))
        times.append(time.perf_counter() - t0)
    return predictions, times


def compute_metrics(true_labels, predictions):
    """Return dict per-class + 'macro' with precision, recall, f1, tp, fp, fn."""
    per_class = {}
    for cls in CLASSES:
        tp = sum(1 for t, p in zip(true_labels, predictions) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(true_labels, predictions) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(true_labels, predictions) if t == cls and p != cls)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_class[cls] = {
            "precision": prec, "recall": rec, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
        }
    macro_prec = sum(m["precision"] for m in per_class.values()) / len(CLASSES)
    macro_rec = sum(m["recall"] for m in per_class.values()) / len(CLASSES)
    macro_f1 = sum(m["f1"] for m in per_class.values()) / len(CLASSES)
    per_class["macro"] = {"precision": macro_prec, "recall": macro_rec, "f1": macro_f1}
    return per_class


def confusion(true_labels, predictions):
    cm = {t: {p: 0 for p in CLASSES} for t in CLASSES}
    for t, p in zip(true_labels, predictions):
        cm[t][p] += 1
    return cm


# ---- Main ----
t_start = time.perf_counter()
print("Building dataset...")
frames = build_dataset()
true_labels = [label for _, label in frames]
print(f"  {len(frames)} frames "
      f"({len(AMBIENTS)} ambients x {len(SCENES)} scenes x {REPLICATES} replicates)")
print()

print("Running 4 configurations...")
results = {}
for name, config in CONFIGS:
    preds, times = evaluate(frames, config)
    results[name] = {
        "predictions": preds,
        "metrics": compute_metrics(true_labels, preds),
        "mean_ms": float(np.mean(times)) * 1000,
    }

best_name = max(results.keys(), key=lambda k: results[k]["metrics"]["macro"]["f1"])
best = results[best_name]
cm = confusion(true_labels, best["predictions"])
total_s = time.perf_counter() - t_start

print()
print("=" * 78)
print(f"SUMMARY ({len(frames)} frames x {len(CONFIGS)} configs)")
print("=" * 78)
print(f"{'Config':<12} | {'Macro P':>8} | {'Macro R':>8} | {'Macro F1':>9} | {'Frame (ms)':>11}")
print("-" * 78)
for name, _ in CONFIGS:
    r = results[name]
    m = r["metrics"]["macro"]
    marker = "  *" if name == best_name else ""
    print(f"{name:<12} | {m['precision']:>8.3f} | {m['recall']:>8.3f} | "
          f"{m['f1']:>9.3f} | {r['mean_ms']:>11.4f}{marker}")
print()
print(f"* best config by macro F1: {best_name}")
print()
print("=" * 78)
print(f"PER-CLASS METRICS ({best_name})")
print("=" * 78)
for cls in CLASSES:
    m = best["metrics"][cls]
    print(f"  {cls:<16} P={m['precision']:.3f}  R={m['recall']:.3f}  F1={m['f1']:.3f}  "
          f"(tp={m['tp']:>3} fp={m['fp']:>3} fn={m['fn']:>3})")
print()
print("=" * 78)
print(f"CONFUSION MATRIX ({best_name})")
print("=" * 78)
header = "true \\ pred"
print(f"{header:<18} | " + " | ".join(f"{c:>15}" for c in CLASSES))
print("-" * 78)
for t in CLASSES:
    row = " | ".join(f"{cm[t][p]:>15}" for p in CLASSES)
    print(f"{t:<18} | {row}")
print()
print(f"Total wall clock: {total_s:.2f}s")
print()

# ---- Write results/evaluation_report.md ----
Path("results").mkdir(exist_ok=True)
report_path = Path("results/evaluation_report.md")
with open(report_path, "w") as f:
    f.write("# ThermoShield Evaluation Report\n\n")
    f.write("Generated by scripts/run_evaluation.py. Rerun the script to regenerate.\n\n")
    f.write(f"**Dataset**: {len(frames)} frames "
            f"({len(AMBIENTS)} ambients x {len(SCENES)} scenes x {REPLICATES} replicates).  \n")
    f.write(f"**Ambients**: {', '.join(f'{a:.0f}' for a in AMBIENTS)} C.  \n")
    f.write(f"**Total wall clock**: {total_s:.2f} s.\n\n")
    f.write("## Summary\n\n")
    f.write("| Config | Macro Precision | Macro Recall | Macro F1 | Mean frame (ms) |\n")
    f.write("|---|---|---|---|---|\n")
    for name, _ in CONFIGS:
        r = results[name]
        m = r["metrics"]["macro"]
        marker = " **(best)**" if name == best_name else ""
        f.write(f"| {name}{marker} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} | {r['mean_ms']:.4f} |\n")
    f.write(f"\n## Per-class metrics ({best_name})\n\n")
    f.write("| Class | Precision | Recall | F1 | TP | FP | FN |\n")
    f.write("|---|---|---|---|---|---|---|\n")
    for cls in CLASSES:
        m = best["metrics"][cls]
        f.write(f"| {cls} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
                f"{m['tp']} | {m['fp']} | {m['fn']} |\n")
    f.write(f"\n## Confusion matrix ({best_name})\n\n")
    f.write("| True \\ Pred | " + " | ".join(CLASSES) + " |\n")
    f.write("|---|" + "---|" * len(CLASSES) + "\n")
    for t in CLASSES:
        f.write(f"| {t} | " + " | ".join(str(cm[t][p]) for p in CLASSES) + " |\n")

print(f"Wrote: {report_path}")
