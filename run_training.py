import argparse
import copy
import os
import random

import numpy as np
import torch
import torch.nn as nn
import yaml
from munch import Munch
from sklearn.model_selection import train_test_split
from torch_geometric.data import DataLoader

from utils import parse_args


class RMSELoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.mse = nn.MSELoss()
        self.eps = eps

    def forward(self, yhat, y):
        loss = torch.sqrt(self.mse(yhat, y) + self.eps)
        return loss


def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 1. Force CUDNN to be deterministic
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # 2. Force PyTorch Geometric scatter ops to be deterministic
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)


def _is_regression_dataset(name):
    return name in ["ESOL", "FreeSolv", "Lipophilicity"]


def _is_binary_dataset(name):
    return name in ["BACE", "BBBP", "HIV"]


def _is_multitask_dataset(name):
    return name in ["ClinTox", "SIDER", "Tox_21"]


def _setup_task(args):
    if _is_binary_dataset(args.name):
        from data.process_binary import load_dataset_random, load_dataset_scaffold
        from train_func_binary import test as test_fn
        from train_func_binary import train_funct as train_fn
        from utils import get_perform_binary as get_perform

        criterion = nn.BCELoss()
        task_type = "binary"

    elif _is_regression_dataset(args.name):
        from data.process_regression import load_dataset_random, load_dataset_scaffold
        from train_func_regression import test as test_fn
        from train_func_regression import train_funct as train_fn
        from utils import get_perform_regression as get_perform

        criterion = RMSELoss()
        args.regression = True
        task_type = "regression"

    elif _is_multitask_dataset(args.name):
        from data.process_multitask import load_dataset_random, load_dataset_scaffold
        from train_func_multitask import test as test_fn
        from train_func_multitask import train_funct as train_fn
        from utils import get_perform_multitask as get_perform

        criterion = nn.BCELoss()
        if args.name == "ClinTox":
            args.tasks = ["CT_TOX", "FDA_APPROVED"]
        if args.name == "SIDER":
            args.tasks = [
                "Blood and lymphatic system disorders",
                "Cardiac disorders",
                "Congenital, familial and genetic disorders",
                "Ear and labyrinth disorders",
                "Endocrine disorders",
                "Eye disorders",
                "Gastrointestinal disorders",
                "General disorders and administration site conditions",
                "Hepatobiliary disorders",
                "Immune system disorders",
                "Infections and infestations",
                "Injury, poisoning and procedural complications",
                "Investigations",
                "Metabolism and nutrition disorders",
                "Musculoskeletal and connective tissue disorders",
                "Neoplasms benign, malignant and unspecified (incl cysts and polyps)",
                "Nervous system disorders",
                "Pregnancy, puerperium and perinatal conditions",
                "Product issues",
                "Psychiatric disorders",
                "Renal and urinary disorders",
                "Reproductive system and breast disorders",
                "Respiratory, thoracic and mediastinal disorders",
                "Skin and subcutaneous tissue disorders",
                "Social circumstances",
                "Surgical and medical procedures",
                "Vascular disorders",
            ]
        if args.name == "Tox_21":
            args.tasks = [
                "NR-AhR",
                "NR-AR-LBD",
                "NR-AR",
                "NR-Aromatase",
                "NR-ER-LBD",
                "NR-ER",
                "NR-PPAR-gamma",
                "SR-ARE",
                "SR-ATAD5",
                "SR-HSE",
                "SR-MMP",
                "SR-p53",
            ]

        args.output_dim = len(args.tasks)
        task_type = "multitask"
    else:
        raise ValueError("Unsupported dataset. Add dataset mapping in _setup_task().")

    return {
        "load_random": load_dataset_random,
        "load_scaffold": load_dataset_scaffold,
        "train_fn": train_fn,
        "test_fn": test_fn,
        "get_perform": get_perform,
        "criterion": criterion,
        "task_type": task_type,
    }


def _load_split(args, load_random, load_scaffold):
    if args.type_split == "random":
        return load_random(name=args.name, seed=args.seed)
    if args.type_split in ["scaffold", "scaffolds"]:
        return load_scaffold(name=args.name, seed=args.seed)
    raise ValueError("type_split must be 'random' or 'scaffold(s)'.")


def _build_model(args, sample_graph):
    model_type = getattr(args, "model", "ace").lower()

    if model_type == "ace":
        from models.ace_model import ACEGNN

        model = ACEGNN(
            sample_graph.x.shape[1],
            sample_graph.edge_attr.shape[1],
            args.hidden_dim,
            args.layers,
            args.output_dim,
            args.filt_sizes,
            args.regression,
            max_hop=getattr(args, "max_hop", 3),
            use_echo=getattr(args, "use_echo", True),
            use_role=getattr(args, "use_role", True),
            learnable_decay=getattr(args, "learnable_decay", True),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}. Only 'ace' is supported.")
    return model.to(args.device)


def _get_primary_score(metrics, task_type):
    if task_type == "regression":
        return float(metrics), False, "RMSE"

    if task_type == "multitask":
        return float(np.nanmean(metrics[0])), True, "Mean ROC-AUC"

    return float(metrics[0]), True, "ROC-AUC"


def _evaluate_metrics(model, criterion, loader, tasks, test_fn, get_perform):
    outputs = test_fn("Monitor", model, criterion, loader, tasks)
    return get_perform(outputs[2], outputs[1], tasks)


def _train_with_metric_early_stop(
    args,
    model,
    optimizer,
    criterion,
    train_loader,
    monitor_loader,
    tasks,
    train_fn,
    test_fn,
    get_perform,
    task_type,
    patience,
    min_delta,
):
    if task_type == "regression":
        best_score = float("inf")
    else:
        best_score = -float("inf")

    best_state = None
    best_epoch = -1
    epochs_no_improve = 0
    metric_name = None

    for epoch in range(args.epochs):
        train_fn(epoch, model, optimizer, criterion, train_loader, tasks)
        monitor_metrics = _evaluate_metrics(
            model, criterion, monitor_loader, tasks, test_fn, get_perform
        )
        current_score, higher_is_better, metric_name = _get_primary_score(
            monitor_metrics, task_type
        )

        if np.isnan(current_score):
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping triggered at epoch {epoch + 1} (NaN metric)")
                break
            continue

        if higher_is_better:
            improved = current_score > (best_score + min_delta)
        else:
            improved = current_score < (best_score - min_delta)

        if improved:
            best_score = current_score
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch + 1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        # Fallback for degenerate folds where monitored metric is invalid at all epochs.
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_epoch = max(args.epochs - 1, 0)
        best_score = float("nan")

    return {
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "metric_name": metric_name,
    }


def _build_loader(data_list, batch_size, shuffle, num_workers):
    return DataLoader(
        data_list,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def _split_for_inner_validation(data_list, seed, val_ratio=0.1, stratify_labels=None):
    if len(data_list) < 3:
        return data_list, data_list

    val_ratio = max(min(float(val_ratio), 0.5), 0.05)

    idx = np.arange(len(data_list))
    stratify_target = None
    if stratify_labels is not None:
        try:
            stratify_target = np.asarray(stratify_labels)
        except Exception:
            stratify_target = None

    try:
        trn_idx, val_idx = train_test_split(
            idx,
            test_size=val_ratio,
            random_state=seed,
            stratify=stratify_target,
        )
    except ValueError:
        # Fallback for rare label distributions where stratified split is infeasible.
        trn_idx, val_idx = train_test_split(
            idx,
            test_size=val_ratio,
            random_state=seed,
            stratify=None,
        )
    trn = [data_list[i] for i in trn_idx]
    val = [data_list[i] for i in val_idx]
    return trn, val


def _split_for_inner_validation_scaffold(data_list, seed, val_ratio=0.1):
    from data.utils import generate_scaffold

    if len(data_list) < 3:
        return data_list, data_list

    val_ratio = max(min(float(val_ratio), 0.5), 0.05)
    target_val = max(1, int(round(len(data_list) * val_ratio)))

    scaffold_to_indices = {}
    for idx, data in enumerate(data_list):
        smiles = getattr(data, "smiles", None)
        scaffold = generate_scaffold(smiles) if smiles is not None else None
        key = scaffold if scaffold is not None else f"__none_{idx}"
        scaffold_to_indices.setdefault(key, []).append(idx)

    keys = list(scaffold_to_indices.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    val_idx = []
    for key in keys:
        if len(val_idx) >= target_val:
            break
        val_idx.extend(scaffold_to_indices[key])

    val_idx = sorted(set(val_idx))
    if len(val_idx) == 0 or len(val_idx) >= len(data_list):
        return _split_for_inner_validation(data_list, seed=seed, val_ratio=val_ratio)

    val_set = set(val_idx)
    trn_idx = [i for i in range(len(data_list)) if i not in val_set]

    trn = [data_list[i] for i in trn_idx]
    val = [data_list[i] for i in val_idx]
    return trn, val


def tune_single_seed(args):
    seed_everything(args.seed)
    task_cfg = _setup_task(args)
    trainset, valset, _ = _load_split(
        args, task_cfg["load_random"], task_cfg["load_scaffold"]
    )

    if _is_binary_dataset(args.name):
        num_pos = sum([data.y.item() for data in trainset])
        num_neg = len(trainset) - num_pos
        print(f"Dataset active label ratio -> Pos: {num_pos}, Neg: {num_neg}")

    num_workers = getattr(args, "num_workers", 0)
    train_loader = _build_loader(trainset, args.batch_size, True, num_workers)
    val_loader = _build_loader(valset, args.batch_size, False, num_workers)

    model = _build_model(args, trainset[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    stop_info = _train_with_metric_early_stop(
        args=args,
        model=model,
        optimizer=optimizer,
        criterion=task_cfg["criterion"],
        train_loader=train_loader,
        monitor_loader=val_loader,
        tasks=args.tasks,
        train_fn=task_cfg["train_fn"],
        test_fn=task_cfg["test_fn"],
        get_perform=task_cfg["get_perform"],
        task_type=task_cfg["task_type"],
        patience=getattr(args, "patience", 20),
        min_delta=getattr(args, "min_delta", 0.0),
    )

    return {
        "best_validation_score": stop_info["best_score"],
        "best_epoch": stop_info["best_epoch"],
        "metric_name": stop_info["metric_name"],
        "higher_is_better": task_cfg["task_type"] != "regression",
        "task_type": task_cfg["task_type"],
    }


def refit_single_seed(args):
    seed_everything(args.seed)
    task_cfg = _setup_task(args)
    trainset, valset, testset = _load_split(
        args, task_cfg["load_random"], task_cfg["load_scaffold"]
    )

    merged = list(trainset) + list(valset)
    inner_val_ratio = float(getattr(args, "inner_val_ratio", 0.1))
    stratify_labels = None
    if task_cfg["task_type"] == "binary":
        stratify_labels = [int(d.y.item()) for d in merged]

    if args.type_split in ["scaffold", "scaffolds"]:
        inner_train, inner_val = _split_for_inner_validation_scaffold(
            merged,
            seed=args.seed + 12345,
            val_ratio=inner_val_ratio,
        )
    else:
        inner_train, inner_val = _split_for_inner_validation(
            merged,
            seed=args.seed + 12345,
            val_ratio=inner_val_ratio,
            stratify_labels=stratify_labels,
        )

    num_workers = getattr(args, "num_workers", 0)
    inner_train_loader = _build_loader(inner_train, args.batch_size, True, num_workers)
    inner_val_loader = _build_loader(inner_val, args.batch_size, False, num_workers)
    test_loader = _build_loader(testset, args.batch_size, False, num_workers)

    stage1_model = _build_model(args, merged[0])
    stage1_optimizer = torch.optim.Adam(
        stage1_model.parameters(), lr=args.learning_rate
    )
    stage1 = _train_with_metric_early_stop(
        args=args,
        model=stage1_model,
        optimizer=stage1_optimizer,
        criterion=task_cfg["criterion"],
        train_loader=inner_train_loader,
        monitor_loader=inner_val_loader,
        tasks=args.tasks,
        train_fn=task_cfg["train_fn"],
        test_fn=task_cfg["test_fn"],
        get_perform=task_cfg["get_perform"],
        task_type=task_cfg["task_type"],
        patience=getattr(args, "patience", 20),
        min_delta=getattr(args, "min_delta", 0.0),
    )

    final_epoch_count = max(stage1["best_epoch"] + 1, 1)
    full_loader = _build_loader(merged, args.batch_size, True, num_workers)
    final_model = _build_model(args, merged[0])
    final_optimizer = torch.optim.Adam(final_model.parameters(), lr=args.learning_rate)

    for epoch in range(final_epoch_count):
        task_cfg["train_fn"](
            epoch,
            final_model,
            final_optimizer,
            task_cfg["criterion"],
            full_loader,
            args.tasks,
        )

    test_outputs = task_cfg["test_fn"](
        "Final", final_model, task_cfg["criterion"], test_loader, args.tasks
    )
    test_metrics = task_cfg["get_perform"](test_outputs[2], test_outputs[1], args.tasks)
    test_score, higher_is_better, metric_name = _get_primary_score(
        test_metrics, task_cfg["task_type"]
    )

    return {
        "test_metrics": test_metrics,
        "test_primary_score": test_score,
        "metric_name": metric_name,
        "higher_is_better": higher_is_better,
        "selected_refit_epoch": final_epoch_count,
    }


def train(args):
    """Backward-compatible training entrypoint used by legacy scripts."""
    final_info = refit_single_seed(copy.deepcopy(args))
    return final_info["test_metrics"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train model")
    parser.add_argument(
        "--config",
        default="./config/config.yaml",
        help="path to yaml config file",
        type=argparse.FileType("r"),
    )
    parser.add_argument("--no_cuda", action="store_true", help="Use CPU")
    parser.add_argument("--name", type=str, default=None, help="Dataset name override")
    parser.add_argument("--epochs", type=int, default=None, help="Epoch override")
    parser.add_argument(
        "--batch_size", type=int, default=None, help="Batch size override"
    )
    parser.add_argument("--learning_rate", type=float, default=None, help="LR override")
    parser.add_argument(
        "--model",
        default="ace",
        help="Model to override config: ace",
    )
    parser.add_argument(
        "--max_hop", type=int, default=None, help="Max hop distance override"
    )
    parser.add_argument(
        "--patience", type=int, default=None, help="Early stopping patience override"
    )
    parser.add_argument(
        "--use_echo",
        type=lambda x: (str(x).lower() == "true"),
        default=None,
        help="Use echo branch in ACE",
    )
    parser.add_argument(
        "--use_role",
        type=lambda x: (str(x).lower() == "true"),
        default=None,
        help="Use structural roles in ACE",
    )
    parser.add_argument(
        "--learnable_decay",
        type=lambda x: (str(x).lower() == "true"),
        default=None,
        help="Use learnable decay in ACE",
    )
    parser.add_argument(
        "--min_delta",
        type=float,
        default=None,
        help="Minimum monitored metric improvement for early stopping",
    )
    parser.add_argument(
        "--inner_val_ratio",
        type=float,
        default=None,
        help="Inner validation ratio used during final refit stage",
    )

    parsed_args = parser.parse_args()

    # Load config file
    with parsed_args.config as f:
        params = yaml.full_load(f)

    # Merge CLI overrides into params
    for k, v in vars(parsed_args).items():
        if k != "config" and v is not None:
            params[k] = v

    # Munch will consume params
    args = parse_args(Munch(params), **vars(parsed_args))
    train(args)
