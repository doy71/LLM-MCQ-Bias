import os
import argparse
import json
from glob import glob
from typing import List, Dict, Any, Tuple

import numpy as np
import matplotlib.pyplot as plt


# 플로팅할 방법들 정의 (key, label, marker, color)
METHODS = [
    ("cyclic", "Cyclic (k rotations)", "o", "tab:blue"),
    ("full", "Full (k! permutations)", "s", "tab:orange"),
    ("ours", "Ours (Cascade)", "^", "tab:green"),
    ("ours_switch_full", "Ours → Full", "v", "tab:red"),
    ("ours_switch_cyclic", "Ours → Cyclic", "D", "tab:purple"),
    ("ours_top2flip_to_cyclic", "Top2Flip → Cyclic", "p", "tab:brown"),
    ("entropy_cyclic", "Entropy Cyclic", "h", "tab:pink"),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--curve_dir", type=str, default=None,
                        help="Directory containing *_threshold_curve.jsonl files "
                             "(e.g., results_arc/0s_MODEL/arc_full[_id-ABCD])")
    parser.add_argument("--task", type=str, default="arc", choices=["arc", "mmlu", "csqa"])
    parser.add_argument("--num_few_shot", type=int, default=0)
    parser.add_argument("--model_name", type=str, default=None,
                        help="Leaf model name (e.g., Llama-3.2-1B-Instruct)")
    parser.add_argument("--option_id_set", type=str, default=None,
                        help="Optional ID set suffix (e.g., ABCD or ABCDE)")
    parser.add_argument("--output", type=str, default=None,
                        help="Output image path. Defaults to '<curve_dir>/threshold_curve.png'")
    parser.add_argument("--methods", type=str, nargs="+", default=None,
                        help="Methods to plot (e.g., cyclic full ours). Default: all")
    return parser.parse_args()


def resolve_curve_dir(args) -> str:
    if args.curve_dir:
        return args.curve_dir
    if not args.model_name:
        raise ValueError("Either --curve_dir or --model_name must be provided.")
    base = f"results_{args.task}/{args.num_few_shot}s_{args.model_name}/{args.task}_full"
    if args.option_id_set:
        base += f"_id-{args.option_id_set}"
    if not os.path.isdir(base):
        raise FileNotFoundError(f"Curve directory not found: {base}")
    return base


def load_curves(curve_dir: str) -> List[Dict[str, Any]]:
    """Load threshold curve files from directory."""
    paths = sorted(glob(os.path.join(curve_dir, "*_threshold_curve.jsonl")))
    if len(paths) == 0:
        raise FileNotFoundError(f"No threshold curve files found in: {curve_dir}")
    curves = []
    for p in paths:
        with open(p, "r") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Validate that it's a threshold curve object
                if isinstance(obj, dict) and "conf_thresholds" in obj and "cyclic" in obj and "full" in obj:
                    curves.append(obj)
    if len(curves) == 0:
        raise RuntimeError(f"No valid threshold curve objects found in: {curve_dir}")
    return curves


def aggregate_curves(curves: List[Dict[str, Any]], method_keys: List[str]) -> Dict[str, Any]:
    """Aggregate curves for all specified methods."""
    # Get thresholds from first curve
    conf_thresholds = curves[0].get("conf_thresholds", [])
    entropy_percentiles = curves[0].get("entropy_percentiles", [])
    num_pts_conf = len(conf_thresholds)
    num_pts_entropy = len(entropy_percentiles)
    
    # Initialize aggregation
    result = {
        "conf_thresholds": conf_thresholds,
        "entropy_percentiles": entropy_percentiles,
        "default_accuracy": 0.0,
        "methods": {}
    }
    
    # Aggregate default accuracy
    defaults = [float(obj.get("default_accuracy", float("nan"))) for obj in curves]
    result["default_accuracy"] = float(np.nanmean(np.asarray(defaults, dtype=np.float64)))
    
    # Aggregate cyclic and full (single values)
    for method in ["cyclic", "full"]:
        costs = []
        accs = []
        for obj in curves:
            if method in obj and isinstance(obj[method], dict):
                if "cost" in obj[method] and "accuracy" in obj[method]:
                    costs.append(obj[method]["cost"])
                    accs.append(obj[method]["accuracy"])
        if len(costs) > 0:
            result["methods"][method] = {
                "cost": float(np.mean(costs)),
                "accuracy": float(np.mean(accs))
            }
    
    # Aggregate threshold-based methods
    threshold_methods = ["ours", "ours_switch_full", "ours_switch_cyclic", "ours_top2flip_to_cyclic"]
    for key in threshold_methods:
        if key not in method_keys:
            continue
        
        costs_sum = np.zeros(num_pts_conf, dtype=np.float64)
        accs_sum = np.zeros(num_pts_conf, dtype=np.float64)
        count = 0
        
        for obj in curves:
            if key in obj and isinstance(obj[key], dict):
                method_data = obj[key]
                if "costs" in method_data and "accuracies" in method_data:
                    costs_sum += np.asarray(method_data["costs"], dtype=np.float64)
                    accs_sum += np.asarray(method_data["accuracies"], dtype=np.float64)
                    count += 1
        
        if count > 0:
            result["methods"][key] = {
                "thresholds": conf_thresholds,
                "costs": (costs_sum / count).tolist(),
                "accuracies": (accs_sum / count).tolist()
            }
    
    # Aggregate entropy_cyclic (entropy-based)
    if "entropy_cyclic" in method_keys:
        costs_sum = np.zeros(num_pts_entropy, dtype=np.float64)
        accs_sum = np.zeros(num_pts_entropy, dtype=np.float64)
        count = 0
        
        for obj in curves:
            if "entropy_cyclic" in obj and isinstance(obj["entropy_cyclic"], dict):
                method_data = obj["entropy_cyclic"]
                if "costs" in method_data and "accuracies" in method_data:
                    costs_sum += np.asarray(method_data["costs"], dtype=np.float64)
                    accs_sum += np.asarray(method_data["accuracies"], dtype=np.float64)
                    count += 1
        
        if count > 0:
            result["methods"]["entropy_cyclic"] = {
                "percentiles": entropy_percentiles,
                "costs": (costs_sum / count).tolist(),
                "accuracies": (accs_sum / count).tolist()
            }
    
    return result


def plot_curves(aggregated: Dict[str, Any], methods_to_plot: List[Tuple], out_path: str):
    """Plot all specified method curves."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    
    # Plot each method
    for key, label, marker, color in methods_to_plot:
        if key in aggregated["methods"]:
            data = aggregated["methods"][key]
            
            # Handle single-value methods (cyclic, full)
            if "cost" in data and "accuracy" in data:
                ax.scatter([data["cost"]], [data["accuracy"]], 
                          marker=marker, s=150, label=label, color=color, zorder=5)
            # Handle threshold-based methods
            elif "costs" in data and "accuracies" in data:
                ax.plot(data["costs"], data["accuracies"], 
                       marker=marker, label=label, color=color, 
                       linewidth=1.5, markersize=6, alpha=0.85)
    
    # Default single point (cost=1)
    ax.scatter([1.0], [aggregated["default_accuracy"]], 
              marker='*', s=200, c='black', label='Default', zorder=10)
    
    ax.set_xlabel("Computational Cost (× of default)", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Accuracy vs. Computational Cost", fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right', fontsize=9)
    
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_from_single_json(json_data: Dict[str, Any], methods_to_plot: List[Tuple], out_path: str):
    """Plot directly from a single JSON object (without aggregation)."""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
    
    for key, label, marker, color in methods_to_plot:
        if key in json_data and isinstance(json_data[key], dict):
            data = json_data[key]
            
            # Handle single-value methods (cyclic, full)
            if "cost" in data and "accuracy" in data:
                ax.scatter([data["cost"]], [data["accuracy"]], 
                          marker=marker, s=150, label=label, color=color, zorder=5)
            # Handle threshold-based methods
            elif "costs" in data and "accuracies" in data:
                ax.plot(data["costs"], data["accuracies"],
                       marker=marker, label=label, color=color,
                       linewidth=1.5, markersize=6, alpha=0.85)
    
    # Default point
    if "default_accuracy" in json_data:
        ax.scatter([1.0], [json_data["default_accuracy"]],
                  marker='*', s=200, c='black', label='Default', zorder=10)
    
    ax.set_xlabel("Computational Cost (× of default)", fontsize=11)
    ax.set_ylabel("Accuracy", fontsize=11)
    ax.set_title("Accuracy vs. Computational Cost", fontsize=13)
    ax.grid(True, linestyle='--', alpha=0.4)
    ax.legend(loc='lower right', fontsize=9)
    
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    args = parse_args()
    
    # Filter methods if specified
    if args.methods:
        methods_to_plot = [m for m in METHODS if m[0] in args.methods]
    else:
        methods_to_plot = METHODS
    
    method_keys = [m[0] for m in methods_to_plot]
    
    curve_dir = resolve_curve_dir(args)
    curves = load_curves(curve_dir)
    aggregated = aggregate_curves(curves, method_keys)
    out_path = args.output or os.path.join(curve_dir, "threshold_curve.png")
    plot_curves(aggregated, methods_to_plot, out_path)


if __name__ == "__main__":
    main()
