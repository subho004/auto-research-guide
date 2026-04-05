import json
import logging
import numpy as np
from typing import Optional, Dict

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

logger = logging.getLogger(__name__)


def _is_multiclass(y):
    return len(np.unique(y)) > 2


def compute_metrics(y_true, y_pred, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute a set of classification metrics and return as a dict.

    Handles binary and multiclass targets. If `y_prob` is provided and problem
    is binary, computes ROC AUC.
    """
    logger.info("compute_metrics called: y_true len=%d, y_pred len=%d, y_prob=%s", len(y_true), len(y_pred), 'present' if y_prob is not None else 'none')
    metrics = {}
    multiclass = _is_multiclass(y_true)
    average = "macro" if multiclass else "binary"

    metrics["accuracy"] = float(accuracy_score(y_true, y_pred))
    metrics["precision"] = float(precision_score(y_true, y_pred, average=average, zero_division=0))
    metrics["recall"] = float(recall_score(y_true, y_pred, average=average, zero_division=0))
    metrics["f1"] = float(f1_score(y_true, y_pred, average=average, zero_division=0))
    metrics["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))

    # ROC AUC only for binary or when probability shape matches classes
    try:
        if y_prob is not None:
            if not multiclass and getattr(y_prob, 'ndim', 0) == 1:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
            elif y_prob is not None and getattr(y_prob, 'ndim', 0) == 2:
                # multiclass one-vs-rest
                metrics["roc_auc_ovr"] = float(roc_auc_score(y_true, y_prob, multi_class="ovr"))
    except Exception as e:
        logger.info("roc_auc computation failed: %s", e)

    # Add confusion matrix and classification report (as nested structures)
    try:
        cm = confusion_matrix(y_true, y_pred)
        metrics["confusion_matrix"] = cm.tolist()
    except Exception as e:
        logger.info("confusion_matrix computation failed: %s", e)
        metrics["confusion_matrix"] = None

    try:
        metrics["classification_report"] = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    except Exception as e:
        logger.info("classification_report computation failed: %s", e)
        metrics["classification_report"] = None

    return metrics


def save_metrics(metrics: Dict, path: str = "results.json"):
    logger.info("Saving metrics to %s", path)
    try:
        with open(path, "w") as f:
            json.dump(metrics, f, indent=2)
    except Exception as e:
        logger.exception("Failed to save metrics to %s: %s", path, e)


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logger.info("evaluate.py provides compute_metrics() and save_metrics()")
