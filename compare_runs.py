#!/usr/bin/env python3
"""Compare *all* completed CYP experiments: MLP, Atom-JEPA, LightGBM, etc.

Standard library only; place this script beside the copied runs/ directory.

    python3 compare_runs.py
    python3 compare_runs.py --sweep experiments/atom_jepa_sweep1.csv
    python3 compare_runs.py --sweep experiments/mlp_sweep_20.csv \
        --sweep experiments/atom_jepa_sweep1.csv
    python3 compare_runs.py --runs /path/to/runs --top 0

Outputs cyp_experiments.json (complete experiment details and epoch history)
and cyp_experiments_summary.csv (one row per completed run).

Only validation metrics are used for ranking. Never select a model by test metrics.
Missing history.jsonl is allowed (e.g., LightGBM).
"""

import argparse
import csv
import json
import math
import re
import shlex
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev


# Shorthand experiment CSV columns -> Hydra config paths.
FIELD_MAP = {
    "lr": "model.readout_lr",
    "readout_lr": "model.readout_lr",
    "encoder_lr": "model.encoder_lr",
    "freeze_encoder": "model.freeze_encoder",
    "dropout": "readout.dropout",
    "hidden_dim": "readout.hidden_dim",
    "layers": "readout.num_layers",
    "batch_size": "train.batch_size",
    "weight_decay": "train.weight_decay",
    "epochs": "train.epochs",
    "grad_clip": "train.grad_clip",
    "seed": "seed",
    "model": "model.name",
}
RESERVED = {"id", "task", "extra_overrides"}
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}$")


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def fmt(value, places=6):
    return f"{value:.{places}f}" if numeric(value) else ("—" if value is None else str(value))


def load_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def as_dict(value):
    return value if isinstance(value, dict) else {}


def read_timestamp(name):
    if TIMESTAMP_RE.fullmatch(name):
        try:
            return datetime.strptime(name, "%Y-%m-%d_%H-%M-%S").strftime("%Y-%m-%d %H:%M:%S")
        except ValueError:
            pass
    return name


def run_identity(run_dir, runs_dir):
    """Support runs/<task>/<model>/<timestamp>/ and /<experiment_id>/<timestamp>/."""
    parts = run_dir.relative_to(runs_dir).parts
    if len(parts) >= 4:
        exp_id = parts[2] if not TIMESTAMP_RE.fullmatch(parts[2]) else None
    elif len(parts) == 3:
        exp_id = None if TIMESTAMP_RE.fullmatch(parts[2]) else parts[2]
    else:
        exp_id = None
    timestamp = read_timestamp(parts[-1])
    return exp_id, timestamp


def metric_for_task(task, metrics):
    if task == "regression":
        for key in ("macro_ST-RAE", "macro_ST_RAE"):
            if key in metrics:
                return key, metrics[key], "min"
        return "macro_ST-RAE", None, "min"
    if task == "classification":
        for key in ("macro_MCC", "mean_MCC", "macro_mcc", "mean_mcc"):
            if key in metrics:
                return key, metrics[key], "max"
        return "macro_MCC", None, "max"
    return None, None, None


def read_history(path, expect_history=True):
    if not path.is_file():
        return [], (["history.jsonl missing"] if expect_history else [])
    history, warnings = [], []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record must be an object")
                history.append(record)
            except (ValueError, json.JSONDecodeError) as exc:
                warnings.append(f"history.jsonl line {line_number}: {exc}")
    history.sort(key=lambda item: item.get("epoch") if numeric(item.get("epoch")) else math.inf)
    if not history and expect_history:
        warnings.append("No readable training epochs")
    return history, warnings


def history_diagnostics(history, metric_name, direction, selected_score):
    metric_rows = [row for row in history
                   if numeric(row.get("epoch")) and metric_name and numeric(row.get(metric_name))]
    loss_rows = [row for row in history if numeric(row.get("train_loss"))]
    d = {
        "epochs_recorded": len(history),
        "first_epoch": history[0].get("epoch") if history else None,
        "final_epoch": history[-1].get("epoch") if history else None,
        "initial_train_loss": loss_rows[0]["train_loss"] if loss_rows else None,
        "final_train_loss": loss_rows[-1]["train_loss"] if loss_rows else None,
        "best_epoch": None,
        "best_epoch_train_loss": None,
        "best_epoch_validation_score": None,
        "initial_validation_score": None,
        "final_validation_score": None,
        "validation_worsening_after_best": None,
        "validation_worsening_percent": None,
        "train_loss_decreased_after_best": None,
        "possible_overfitting_pattern": None,
        "matches_saved_validation_score": None,
    }
    if not metric_rows:
        return d
    best = (min(metric_rows, key=lambda x: x[metric_name]) if direction == "min"
            else max(metric_rows, key=lambda x: x[metric_name]))
    first, last = metric_rows[0], metric_rows[-1]
    best_val, final_val = best[metric_name], last[metric_name]
    worsening = max(0, final_val - best_val if direction == "min" else best_val - final_val)
    dec = (last.get("train_loss") < best.get("train_loss") - 1e-9
           if numeric(last.get("train_loss")) and numeric(best.get("train_loss")) else None)
    d.update({
        "best_epoch": best["epoch"],
        "best_epoch_train_loss": best.get("train_loss"),
        "best_epoch_validation_score": best_val,
        "initial_validation_score": first[metric_name],
        "final_validation_score": final_val,
        "validation_worsening_after_best": worsening,
        "validation_worsening_percent": 100 * worsening / abs(best_val) if best_val else None,
        "train_loss_decreased_after_best": dec,
        "possible_overfitting_pattern": bool(dec and worsening > 1e-6) if dec is not None else None,
        "matches_saved_validation_score": (
            math.isclose(selected_score, best_val, rel_tol=1e-5, abs_tol=1e-6)
            if numeric(selected_score) else None
        ),
    })
    return d


def validation_details(run_dir, config, metrics, metric_name, metric_value):
    counts = {target: stat["n"] for target, stat in metrics.items()
              if isinstance(stat, dict) and isinstance(stat.get("n"), int)}
    rows = None
    split = run_dir / "split.csv"
    if split.is_file():
        try:
            with split.open(newline="", encoding="utf-8") as source:
                reader = csv.DictReader(source)
                if "split" in (reader.fieldnames or []):
                    rows = sum((r.get("split") or "").strip().lower() in ("val", "validation")
                               for r in reader)
        except (OSError, UnicodeError, csv.Error):
            pass
    if rows is None:
        pred_path = run_dir / "validation_predictions.csv"
        if pred_path.is_file():
            try:
                with pred_path.open(newline="", encoding="utf-8") as source:
                    rows = sum(1 for _ in csv.DictReader(source))
            except (OSError, UnicodeError, csv.Error):
                pass
    hashes = as_dict(config.get("split_sha256"))
    return {
        "split": "validation",
        "unique_rows_in_split_export": rows,
        "labeled_samples_per_target": counts,
        "sha256": hashes.get("val"),
        "selection_metric": metric_name,
        "selected_checkpoint_score": metric_value,
        "all_target_metrics": metrics,
    }


def experiment_variables(config, diagnostics, model_name):
    model = as_dict(config.get("model"))
    readout = as_dict(config.get("readout"))
    train = as_dict(config.get("train"))
    return {
        "network_architecture": {
            "model": model_name,
            "model_type": model.get("type"),
            "featurizers": model.get("featurizers"),
            "readout_type": readout.get("type"),
            "hidden_dimension": readout.get("hidden_dim"),
            "number_of_layers": readout.get("num_layers"),
        },
        "encoder": {
            "learning_rate": model.get("encoder_lr"),
            "frozen": model.get("freeze_encoder"),
            # All other Atom-JEPA (or future encoder) settings live in full model config.
        },
        "optimization": {
            "learning_rate": model.get("readout_lr"),
            "readout_learning_rate": model.get("readout_lr"),
            "encoder_learning_rate": model.get("encoder_lr"),
            "batch_size": train.get("batch_size"),
            "configured_epochs": train.get("epochs"),
            "gradient_clipping": train.get("grad_clip"),
        },
        "regularization": {
            "dropout": readout.get("dropout"),
            "weight_decay": train.get("weight_decay"),
        },
        "training_loss": {
            "first_epoch": diagnostics["initial_train_loss"],
            "best_validation_epoch": diagnostics["best_epoch_train_loss"],
            "final_epoch": diagnostics["final_train_loss"],
        },
    }


def collect_runs(runs_dir):
    experiments, skipped, notices = [], 0, []
    for cfg_path in sorted(runs_dir.rglob("config.json")):
        run_dir = cfg_path.parent
        relative = run_dir.relative_to(runs_dir)
        if len(relative.parts) < 2:
            notices.append(f"Skipping unexpected run directory layout: {relative}")
            skipped += 1
            continue
        validation_path = run_dir / "validation_metrics.json"
        try:
            cfg = load_json(cfg_path)
            if not isinstance(cfg, dict):
                raise ValueError("config must be a JSON object")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            notices.append(f"Skipping unreadable config {relative}: {exc}")
            skipped += 1
            continue
        if not validation_path.is_file():
            notices.append(f"Skipping unfinished run (no validation metrics): {relative}")
            skipped += 1
            continue
        try:
            metrics = load_json(validation_path)
            if not isinstance(metrics, dict):
                raise ValueError("metrics must be a JSON object")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            notices.append(f"Skipping unreadable metrics {relative}: {exc}")
            skipped += 1
            continue
        task = cfg.get("task") or relative.parts[0]
        metric_name, metric_value, direction = metric_for_task(task, metrics)
        if direction is None:
            notices.append(f"Skipping unknown task {task!r}: {relative}")
            skipped += 1
            continue
        model = as_dict(cfg.get("model"))
        model_name = model.get("name") or relative.parts[1]
        model_type = model.get("type")
        expect_history = str(model_type).lower() not in ("lightgbm", "gbm") and "lightgbm" not in model_name.lower()
        history, warnings = read_history(run_dir / "history.jsonl", expect_history=expect_history)
        diag = history_diagnostics(history, metric_name, direction, metric_value)
        if metric_value is None:
            warnings.append(f"Saved {metric_name} not available: run is unranked")
        elif not numeric(metric_value):
            warnings.append(f"Saved {metric_name} is not a finite number: run is unranked")
        exp_id, timestamp = run_identity(run_dir, runs_dir)
        extras = {}
        if (run_dir / "best_iterations.json").is_file():
            try:
                extras["best_iterations"] = load_json(run_dir / "best_iterations.json")
            except (OSError, json.JSONDecodeError) as exc:
                warnings.append(f"Cannot read best_iterations.json: {exc}")
        experiments.append({
            "experiment_id": exp_id,
            "timestamp": timestamp,
            "task": task,
            "model_name": model_name,
            "model_type": model_type,
            "run_directory": str(relative),
            "experiment_variables": experiment_variables(cfg, diag, model_name),
            "validation_set": validation_details(run_dir, cfg, metrics, metric_name, metric_value),
            "model": model,
            "readout": as_dict(cfg.get("readout")),
            "train": as_dict(cfg.get("train")),
            "seed": cfg.get("seed"),
            "device": cfg.get("device"),
            "summary_metric": {"name": metric_name, "value": metric_value,
                               "better": "lower" if direction == "min" else "higher"},
            "validation_metrics": metrics,
            "training_diagnostics": diag,
            "epoch_history": history,
            "additional_artifacts": extras,
            "warnings": warnings,
        })
    experiments.sort(key=lambda x: (x["timestamp"], x["task"], x["run_directory"]))
    return experiments, skipped, notices


def best_first(experiments, task):
    relevant = [x for x in experiments if x["task"] == task and numeric(x["summary_metric"]["value"])]
    reverse = task == "classification"
    return sorted(relevant, key=lambda x: x["summary_metric"]["value"], reverse=reverse)


def model_summary(experiments):
    groups = defaultdict(list)
    for e in experiments:
        groups[(e["task"], e["model_name"])].append(e)
    rows = []
    for (task, model), group in sorted(groups.items()):
        scored = [e for e in group if numeric(e["summary_metric"]["value"])]
        scored.sort(key=lambda x: x["summary_metric"]["value"], reverse=task == "classification")
        values = [e["summary_metric"]["value"] for e in scored]
        rows.append({
            "task": task,
            "model": model,
            "runs": len(group),
            "scored_runs": len(scored),
            "best_score": values[0] if values else None,
            "mean_score_across_runs": mean(values) if values else None,
            "std_score_across_runs": stdev(values) if len(values) >= 2 else None,
            "best_run_directory": scored[0]["run_directory"] if scored else None,
            "metric": "macro_ST-RAE" if task == "regression" else "macro_MCC",
        })
    return rows


def print_ranked(experiments, task, top):
    runs = best_first(experiments, task)
    metric = "Macro ST-RAE ↓" if task == "regression" else "Macro MCC ↑"
    print(f"\n{task.upper()} — all models ranked by validation {metric}")
    print("=" * 100)
    shown = runs if top == 0 else runs[:top]
    for rank, exp in enumerate(shown, 1):
        v = exp["experiment_variables"]
        a, enc, opt, reg = (v["network_architecture"], v["encoder"],
                             v["optimization"], v["regularization"])
        d = exp["training_diagnostics"]
        label = exp["experiment_id"] or "manual / original layout"
        print(f"{rank:>3}. {label} | {exp['timestamp']} | {exp['model_name']} "
              f"({exp['model_type'] or 'type unspecified'}) | "
              f"{metric}={fmt(exp['summary_metric']['value'])} | seed={exp['seed']}")
        print(f"     Readout: {a['readout_type']}, hidden={a['hidden_dimension']}, "
              f"layers={a['number_of_layers']}, featurizers={a['featurizers']}")
        if enc["learning_rate"] is not None or enc["frozen"] is not None:
            print(f"     Encoder: frozen={enc['frozen']}, encoder_lr={fmt(enc['learning_rate'], 8)}")
        print(f"     Training: readout_lr={fmt(opt['readout_learning_rate'], 6)}, "
              f"batch={opt['batch_size']}, epochs={opt['configured_epochs']}, "
              f"clip={opt['gradient_clipping']}, dropout={reg['dropout']}, "
              f"weight_decay={reg['weight_decay']}")
        if d["epochs_recorded"]:
            overfit = ("possible" if d["possible_overfitting_pattern"] is True
                       else "not confirmed" if d["possible_overfitting_pattern"] is False
                       else "unknown")
            print(f"     History: best_epoch={d['best_epoch']}, "
                  f"first_loss={fmt(d['initial_train_loss'])}, "
                  f"best_loss={fmt(d['best_epoch_train_loss'])}, "
                  f"last_loss={fmt(d['final_train_loss'])}, "
                  f"final_val={fmt(d['final_validation_score'])}, overfit={overfit}")
        else:
            print("     History: no epoch history (e.g., LightGBM); saved validation score used")
        print(f"     Labeled n: {exp['validation_set']['labeled_samples_per_target']}")
    if top and len(runs) > top:
        print(f"... {len(runs) - top} additional ranked {task} runs in JSON/CSV. Use --top 0 to show all.")


def print_model_summary(rows):
    print("\nMODEL SUMMARY — scores are validation-only (not test)")
    print("=" * 100)
    for task in ("regression", "classification"):
        task_rows = [row for row in rows if row["task"] == task]
        task_rows.sort(key=lambda row: row["best_score"] if numeric(row["best_score"]) else
                       (math.inf if task == "regression" else -math.inf),
                       reverse=task == "classification")
        for r in task_rows:
            print(f"{task:<14} {r['model']:<24} runs={r['runs']:<4} "
                  f"best={fmt(r['best_score'])}  avg={fmt(r['mean_score_across_runs'])} "
                  f"std={fmt(r['std_score_across_runs'])}")


def inferred_model(plan):
    # The same inference rule as the universal experiment submission script.
    if plan.get("model"):
        return plan["model"]
    if any(plan.get(field) for field in ("encoder_lr", "freeze_encoder", "model.encoder_lr", "model.freeze_encoder")):
        return "atom_jepa"
    if any(plan.get(field) for field in ("lr", "readout_lr", "hidden_dim", "dropout", "layers")):
        return "morgan_rdkit_mlp"
    return None


def read_sweep(path, strict=False):
    if not path.is_file():
        if strict:
            raise ValueError(f"Sweep file missing: {path}")
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"id", "task"}.issubset(reader.fieldnames or []):
            if strict:
                raise ValueError(f"Sweep {path} must have 'id' and 'task' columns")
            return []
        planned = []
        for line_no, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"{path}:{line_no} has extra fields (trailing comma?)")
            clean = {k: (v or "").strip() for k, v in row.items()}
            if not clean.get("id") or clean["id"].startswith("#"):
                continue
            if clean.get("task") not in ("regression", "classification"):
                raise ValueError(f"{path}:{line_no} has invalid task {clean.get('task')!r}")
            clean["__sweep_file"] = str(path)
            clean["__inferred_model"] = inferred_model(clean)
            planned.append(clean)
        return planned


def nested_get(config, dotted):
    cur = config
    for key in dotted.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def coerce(value):
    if not isinstance(value, str):
        return value
    word = value.strip()
    if word.lower() == "true":
        return True
    if word.lower() == "false":
        return False
    if word.lower() in ("none", "null"):
        return None
    try:
        if any(c in word for c in ".eE"):
            return float(word)
        return int(word)
    except (ValueError, OverflowError):
        return word


def equal_settings(expected, actual):
    expected = coerce(expected)
    if isinstance(expected, bool):
        return isinstance(actual, bool) and expected == actual
    if numeric(expected) and numeric(actual):
        return math.isclose(expected, actual, rel_tol=1e-8, abs_tol=1e-10)
    return expected == actual


def planned_settings(plan):
    values = {}
    for col, value in plan.items():
        if col in RESERVED or col.startswith("__") or value == "":
            continue
        key = FIELD_MAP.get(col, col)
        if "." in key or key == "seed":
            values[key] = value
    if plan.get("extra_overrides"):
        for item in shlex.split(plan["extra_overrides"]):
            if "=" in item:
                k, v = item.split("=", 1)
                values[k] = v
    return values


def parameter_mismatches(plan, exp):
    data = {"model": exp["model"], "readout": exp["readout"],
            "train": exp["train"], "seed": exp["seed"]}
    diffs = []
    for key, expected in planned_settings(plan).items():
        actual = nested_get(data, key.lstrip("+"))
        if not equal_settings(expected, actual):
            diffs.append(f"{key}: planned={expected}, actual={actual}")
    return diffs


def sweep_comparison(planned, experiments):
    rows = []
    for plan in planned:
        planned_model = plan.get("__inferred_model")
        same_id = [e for e in experiments if e["experiment_id"] == plan["id"]
                   and e["task"] == plan["task"]]
        if planned_model:
            matching = [e for e in same_id if e["model_name"] == planned_model]
        else:
            matching = same_id
        scored = [e for e in matching if numeric(e["summary_metric"]["value"])]
        clean = [e for e in scored if not parameter_mismatches(plan, e)]
        reverse = plan["task"] == "classification"
        selected = sorted(clean or scored, key=lambda e: e["summary_metric"]["value"],
                          reverse=reverse)
        winner = selected[0] if selected else None
        diffs = parameter_mismatches(plan, winner) if winner else []
        status = ("completed_with_parameter_mismatch" if diffs else "completed") if winner else "no_completed_run_found"
        if not winner and same_id and planned_model and not matching:
            status = "model_mismatch"
        rows.append({
            "id": plan["id"],
            "task": plan["task"],
            "model": planned_model,
            "sweep_file": plan["__sweep_file"],
            "configured_parameters": {k: v for k, v in plan.items() if not k.startswith("__") and k not in ("id", "task")},
            "status": status,
            "parameter_mismatches": diffs,
            "completed_run_count": len(matching),
            "metric": winner["summary_metric"] if winner else None,
            "best_epoch": winner["training_diagnostics"]["best_epoch"] if winner else None,
            "best_run_directory": winner["run_directory"] if winner else None,
        })
    return rows


def print_sweep_coverage(rows):
    if not rows:
        return
    completed = sum(r["status"] == "completed" for r in rows)
    print(f"\nSWEEP COVERAGE — {completed}/{len(rows)} planned rows match completed runs & Hydra settings")
    print("=" * 100)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["sweep_file"]].append(r)
    for source, group in grouped.items():
        count = sum(x["status"] == "completed" for x in group)
        print(f"{source}: {count}/{len(group)}")
        for r in group:
            if r["status"] != "completed":
                print(f"  {r['id']} ({r['task']}/{r['model']}): {r['status']}")
                for diff in r["parameter_mismatches"]:
                    print(f"    - {diff}")


def flatten_settings(prefix, value):
    """Expose arbitrary future model settings in the flat CSV without code edits."""
    if not isinstance(value, dict):
        return {prefix: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value}
    result = {}
    for key, nested in value.items():
        field = f"{prefix}.{key}"
        if isinstance(nested, dict):
            result.update(flatten_settings(field, nested))
        elif isinstance(nested, list):
            result[field] = json.dumps(nested, ensure_ascii=False)
        else:
            result[field] = nested
    return result


def export_summary_csv(experiments, path):
    columns = [
        "task", "model", "model_type", "experiment_id", "timestamp", "seed", "metric", "score",
        "encoder_frozen", "encoder_lr", "readout_lr", "hidden_dim", "layers", "dropout",
        "batch_size", "weight_decay", "epochs", "gradient_clip", "best_epoch",
        "first_train_loss", "best_epoch_train_loss", "last_train_loss", "final_val_score",
        "possible_overfit", "val_rows", "val_split_sha256", "run_directory", "best_iterations",
    ]
    per_target_fields = set()
    dynamic_config_fields = set()
    tracked_metrics = ("MCC", "AUROC", "AP", "ST-RAE", "MAE", "R2", "n",
                       "positive_fraction", "predicted_positive_fraction", "probability_mean",
                       "probability_std", "near_threshold_fraction")
    for e in experiments:
        for t, metrics in e["validation_metrics"].items():
            if isinstance(metrics, dict):
                for name in tracked_metrics:
                    if name in metrics:
                        per_target_fields.add(f"{t}__{name}")
                matrix = metrics.get("confusion_matrix")
                if isinstance(matrix, dict):
                    for name in matrix:
                        per_target_fields.add(f"{t}__{name}")
        for section in ("model", "readout", "train"):
            dynamic_config_fields.update(flatten_settings(section, e[section]))
    columns.extend(sorted(per_target_fields))
    columns.extend(sorted(dynamic_config_fields))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for e in experiments:
            v = e["experiment_variables"]
            a, enc, opt, reg = (v["network_architecture"], v["encoder"],
                                 v["optimization"], v["regularization"])
            diag = e["training_diagnostics"]
            row = {
                "task": e["task"], "model": e["model_name"], "model_type": e["model_type"],
                "experiment_id": e["experiment_id"], "timestamp": e["timestamp"],
                "seed": e["seed"], "metric": e["summary_metric"]["name"],
                "score": e["summary_metric"]["value"],
                "encoder_frozen": enc["frozen"], "encoder_lr": enc["learning_rate"],
                "readout_lr": opt["readout_learning_rate"],
                "hidden_dim": a["hidden_dimension"], "layers": a["number_of_layers"],
                "dropout": reg["dropout"], "batch_size": opt["batch_size"],
                "weight_decay": reg["weight_decay"], "epochs": opt["configured_epochs"],
                "gradient_clip": opt["gradient_clipping"], "best_epoch": diag["best_epoch"],
                "first_train_loss": diag["initial_train_loss"],
                "best_epoch_train_loss": diag["best_epoch_train_loss"],
                "last_train_loss": diag["final_train_loss"],
                "final_val_score": diag["final_validation_score"],
                "possible_overfit": diag["possible_overfitting_pattern"],
                "val_rows": e["validation_set"]["unique_rows_in_split_export"],
                "val_split_sha256": e["validation_set"]["sha256"],
                "run_directory": e["run_directory"],
                "best_iterations": json.dumps(e["additional_artifacts"].get("best_iterations"), ensure_ascii=False)
                    if "best_iterations" in e["additional_artifacts"] else None,
            }
            for target, values in e["validation_metrics"].items():
                if isinstance(values, dict):
                    for key in tracked_metrics:
                        if key in values:
                            row[f"{target}__{key}"] = values[key]
                    matrix = values.get("confusion_matrix")
                    if isinstance(matrix, dict):
                        for name, count in matrix.items():
                            row[f"{target}__{name}"] = count
            for section in ("model", "readout", "train"):
                row.update(flatten_settings(section, e[section]))
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parent
    parser.add_argument("--runs", type=Path, default=root / "runs", help="Path to synchronized HPC runs/")
    parser.add_argument("--output", type=Path, default=root / "cyp_experiments.json", help="Full JSON report")
    parser.add_argument("--csv-output", type=Path, default=root / "cyp_experiments_summary.csv",
                        help="Flat CSV summary (set to 'none' to disable)")
    parser.add_argument("--sweep", action="append", type=Path, default=None,
                        help="Planned CSV to check; can be supplied more than once. Default: all experiments/*.csv")
    parser.add_argument("--top", type=int, default=10, help="How many ranked runs per task to print; 0=all")
    args = parser.parse_args()
    if args.top < 0:
        parser.error("--top must be >= 0")
    if not args.runs.is_dir():
        parser.error(f"Runs directory not found: {args.runs}")
    experiments, skipped, notices = collect_runs(args.runs)
    files = args.sweep if args.sweep is not None else sorted((root / "experiments").glob("*.csv"))
    planned = []
    try:
        for path in files:
            planned.extend(read_sweep(path, strict=args.sweep is not None))
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.error(str(exc))
    coverage = sweep_comparison(planned, experiments)
    model_rows = model_summary(experiments)
    by_task = {task: [e["run_directory"] for e in best_first(experiments, task)]
               for task in ("regression", "classification")}
    result = {
        "total_experiments": len(experiments),
        "skipped_experiments": skipped,
        "count_by_task": dict(Counter(e["task"] for e in experiments)),
        "count_by_model": dict(Counter(e["model_name"] for e in experiments)),
        "sweep_files": [str(f) for f in files if f.is_file()],
        "sweep_comparison": coverage,
        "model_summary": model_rows,
        "ranked_run_directories_by_task": by_task,
        "notes": {
            "ranking": "Based only on validation_metrics.json; held-out test results are not used or loaded.",
            "overfitting": "Training-loss/validation trend heuristic, not proof of overfitting.",
            "model_summary_std": "Descriptive spread across all configurations; NOT seed-repeat uncertainty.",
        },
        "collection_warnings": notices,
        "experiments": experiments,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if str(args.csv_output).lower() != "none":
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        export_summary_csv(experiments, args.csv_output)
    print(f"Completed CYP runs: {len(experiments)}; skipped: {skipped}")
    print(f"By model: {dict(Counter(e['model_name'] for e in experiments))}")
    print(f"Full JSON: {args.output}")
    if str(args.csv_output).lower() != "none":
        print(f"Summary CSV: {args.csv_output}")
    for message in notices[:20]:
        print(f"NOTE: {message}")
    if len(notices) > 20:
        print(f"... {len(notices) - 20} more warnings in JSON")
    print_model_summary(model_rows)
    for task in ("regression", "classification"):
        print_ranked(experiments, task, args.top)
    print_sweep_coverage(coverage)
    if not experiments:
        print("No completed runs found. Check runs/**/validation_metrics.json after rsync.")


if __name__ == "__main__":
    main()
