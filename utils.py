import os
import numpy as np
import torch
from munch import Munch
import pandas as pd
import os
import torch
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import confusion_matrix
from sklearn.metrics import roc_auc_score
from sklearn import metrics
from sklearn import metrics
from sklearn.metrics import (
    matthews_corrcoef,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    cohen_kappa_score,
    balanced_accuracy_score,
)

import warnings


def _as_int_list(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def _normalize_architecture_args(args):
    """
    Allow both:
    - legacy config: `hidden_dim` + `layers` + `filt_sizes`
    - simplified config: `hidden_dim` + `num_layers`

    The rest of the codebase still consumes `layers` and `filt_sizes`,
    so this function derives those fields in one shared place.
    """

    raw_hidden_dim = getattr(args, "hidden_dim", None)
    raw_num_layers = getattr(args, "num_layers", None)
    raw_layers = getattr(args, "layers", None)
    raw_filt_sizes = getattr(args, "filt_sizes", None)

    layers = _as_int_list(raw_layers)
    filt_sizes = _as_int_list(raw_filt_sizes)

    if raw_hidden_dim is None:
        if filt_sizes:
            args.hidden_dim = int(filt_sizes[0])
        else:
            args.hidden_dim = 64
    else:
        args.hidden_dim = int(raw_hidden_dim)

    if raw_num_layers is None:
        if layers:
            args.num_layers = int(sum(layers))
        else:
            args.num_layers = 4
    else:
        args.num_layers = int(raw_num_layers)

    using_simplified_arch = (
        raw_num_layers is not None or raw_layers is None or raw_filt_sizes is None
    )

    if using_simplified_arch:
        args.layers = [args.num_layers]
        args.filt_sizes = [args.hidden_dim]
    else:
        args.layers = layers
        args.filt_sizes = filt_sizes

    return args


def _safe_roc_auc(y_true, y_pred):
    if len(np.unique(y_true)) > 1:
        return roc_auc_score(y_true, y_pred)
    return np.nan


def _safe_pr_auc(y_true, y_pred):
    if len(np.unique(y_true)) > 1:
        return metrics.auc(
            precision_recall_curve(y_true, y_pred)[1],
            precision_recall_curve(y_true, y_pred)[0],
        )
    return np.nan


def get_perform_regression(labels, probs, tasks=None):

    actual_arr = np.array(labels)
    predicted_arr = np.array(probs)

    # Tính RMSE
    rmse = np.sqrt(np.mean((actual_arr - predicted_arr) ** 2))

    # In kết quả
    print("RMSE:", rmse)
    return rmse


def get_perform_binary(labels, probs, tasks=None):
    trn_roc = _safe_roc_auc(labels, probs)
    trn_prc = _safe_pr_auc(labels, probs)
    # ---------------------------------------------
    # --------------------------------------------
    predicted_labels = []
    for prob in probs:
        predicted_labels.append(np.round(prob))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trn_acc = accuracy_score(labels, predicted_labels)
        trn_ba = balanced_accuracy_score(labels, predicted_labels)
        trn_mcc = matthews_corrcoef(labels, predicted_labels)
        trn_ck = cohen_kappa_score(labels, predicted_labels)

    tn, fp, fn, tp = confusion_matrix(labels, predicted_labels, labels=[0, 1]).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (
        2 * precision * sensitivity / (precision + sensitivity)
        if (precision + sensitivity) > 0
        else 0.0
    )

    perform = [
        trn_roc,
        trn_prc,
        trn_acc,
        trn_ba,
        trn_mcc,
        trn_ck,
        sensitivity,
        specificity,
        precision,
        f1,
    ]
    print(f"AUC= {trn_roc} , PR_AUC={trn_prc}")
    return perform


def get_perform_multitask(y_label_list, y_pred_list, tasks):
    trn_roc = np.array(
        [_safe_roc_auc(y_label_list[i], y_pred_list[i]) for i in range(len(tasks))]
    )
    trn_prc = np.array(
        [_safe_pr_auc(y_label_list[i], y_pred_list[i]) for i in range(len(tasks))]
    )
    # ---------------------------------------------
    # --------------------------------------------
    predicted_labels = [[] for i in range(len(tasks))]
    for i in range(len(tasks)):
        for prob in y_pred_list[i]:
            predicted_labels[i].append(np.round(prob))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trn_acc = np.array(
            [
                accuracy_score(y_label_list[i], predicted_labels[i])
                for i in range(len(tasks))
            ]
        )
        trn_ba = np.array(
            [
                balanced_accuracy_score(y_label_list[i], predicted_labels[i])
                for i in range(len(tasks))
            ]
        )
        trn_mcc = np.array(
            [
                matthews_corrcoef(y_label_list[i], predicted_labels[i])
                for i in range(len(tasks))
            ]
        )
        trn_ck = np.array(
            [
                cohen_kappa_score(y_label_list[i], predicted_labels[i])
                for i in range(len(tasks))
            ]
        )

    trn_sensitivity, trn_specificity, trn_precision, trn_f1 = [], [], [], []
    for i in range(len(tasks)):
        tn, fp, fn, tp = confusion_matrix(
            y_label_list[i], predicted_labels[i], labels=[0, 1]
        ).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (
            2 * precision * sensitivity / (precision + sensitivity)
            if (precision + sensitivity) > 0
            else 0.0
        )

        trn_sensitivity.append(sensitivity)
        trn_specificity.append(specificity)
        trn_precision.append(precision)
        trn_f1.append(f1)

    trn_sensitivity, trn_specificity, trn_precision, trn_f1 = (
        np.array(trn_sensitivity),
        np.array(trn_specificity),
        np.array(trn_precision),
        np.array(trn_f1),
    )
    perform = [
        trn_roc,
        trn_prc,
        trn_acc,
        trn_ba,
        trn_mcc,
        trn_ck,
        trn_sensitivity,
        trn_specificity,
        trn_precision,
        trn_f1,
    ]

    df = pd.DataFrame({"Task": tasks, "AUC": trn_roc})
    print(df)
    print(f"\nAverage AUC across all {len(tasks)} tasks: {np.nanmean(trn_roc):.4f}")
    return perform


def parse_args(args, **kwargs):
    args = Munch({"epoch": 0}, **args)
    kwargs = Munch({"no_cuda": False, "debug": False}, **kwargs)
    args.device = "cuda" if torch.cuda.is_available() and not kwargs.no_cuda else "cpu"

    # Safe defaults for binary classification (multitask sets this dynamically)
    if "tasks" not in args:
        args.tasks = None
    if "output_dim" not in args:
        args.output_dim = 1
    if "seed" not in args:
        args.seed = 0

    # Auto-detect task regime from dataset name to avoid manual regression toggling.
    regression_datasets = {"esol", "freesolv", "freesolve", "lipophilicity"}
    dataset_name = str(getattr(args, "name", "")).strip().lower()
    if dataset_name:
        args.regression = dataset_name in regression_datasets

    args = _normalize_architecture_args(args)

    if "decoder_args" not in args or args.decoder_args is None:
        args.decoder_args = {}
    if "model_path" in args:
        args.out_path = os.path.join(args.model_path, args.name)
        os.makedirs(args.out_path, exist_ok=True)
    return args
