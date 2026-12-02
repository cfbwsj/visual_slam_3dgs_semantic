"""Evaluate a query against manually labeled Gaussian rows (-1 unknown, 0 no, 1 yes)."""
import argparse

import numpy as np

from vslam.common import write_json


def evaluate(selected, labels, valid):
    selected, labels, valid = np.asarray(selected), np.asarray(labels), np.asarray(valid)
    if selected.ndim != 1 or labels.shape != selected.shape or valid.shape != selected.shape:
        raise ValueError("Predictions and labels must have the same row count")
    if selected.dtype != bool or valid.dtype != bool or not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError("Predictions/valid must be bool; labels must use -1, 0 or 1")
    if (selected & ~valid).any():
        raise ValueError("Predictions select unknown/invalid Gaussians")
    known = labels != -1
    if not known.any():
        raise ValueError("No annotated rows to evaluate")
    positive = labels == 1
    tp = int(np.sum(known & positive & selected))
    fp = int(np.sum(known & ~positive & selected))
    fn = int(np.sum(known & positive & ~selected))
    tn = int(np.sum(known & ~positive & ~selected))
    return {
        "annotated": int(known.sum()), "unknown_labels": int((~known).sum()),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else None,
        "semantic_coverage_on_annotated": float(valid[known].mean()),
        "metric_unit": "Gaussian rows (not surface area or image pixels)",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", required=True, help="query/scores.npz")
    parser.add_argument("--labels", required=True, help="NPZ with labels[N], query, gaussian_sha256")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with np.load(args.scores, allow_pickle=False) as pred, np.load(args.labels, allow_pickle=False) as truth:
        identity = str(pred["gaussian_sha256"].item())
        if not identity or identity != str(truth["gaussian_sha256"].item()):
            raise ValueError("Annotation and prediction must refer to the same Gaussian file hash")
        if str(truth["query"].item()) != str(pred["names"][0]):
            raise ValueError("Annotation target differs from the predicted query")
        report = evaluate(pred["selected"], truth["labels"], pred["valid"])
        report.update(query=str(truth["query"].item()), gaussian_sha256=identity)
    write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
