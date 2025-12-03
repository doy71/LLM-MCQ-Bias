import os
import json
import argparse
import random
import numpy as np
from tqdm import tqdm
from sklearn.metrics import classification_report

from utils import load_results
from debias_utils import simple as debias_fn


def run_pride(task, model, num_shots, beta):
    # path to perm or cyclic
    source_path = f"experiments/results/{task}/{num_shots}s_{model}/{task}_perm"
    if not os.path.exists(source_path):
        source_path = f"experiments/results/{task}/{num_shots}s_{model}/{task}_cyclic"
        if not os.path.exists(source_path):
            raise ValueError("No perm/cyclic results found for this model/task")

    # load probability & ideal labels
    all_probs_and_ideals = load_results(source_path, by_category=None, only_probs_and_ideals=True)
    rng = random.Random(source_path.encode("utf-8"))

    num_prefix_samples = max(1, int(len(all_probs_and_ideals) * beta))

    # prefix
    rng.shuffle(all_probs_and_ideals)
    prefix_samples = all_probs_and_ideals[:num_prefix_samples]
    postfix_samples = all_probs_and_ideals[num_prefix_samples:]

    priors = []
    predictions = []
    labels = []

    # prior estimation using prefix
    for observed, ideal in prefix_samples:
        observed = np.array(observed)
        observed, debiased, prior = debias_fn(observed)
        priors.append(prior)
        predictions.append(np.argmax(debiased))
        labels.append("ABCDE".index(ideal))

    prior = np.mean(priors, axis=0)

    # debias postfix using log-odds
    for observed, ideal in postfix_samples:
        observed = np.array(observed[0])  # first row only
        debiased = np.log(observed + 1e-10) - np.log(prior + 1e-10)
        predictions.append(np.argmax(debiased))
        labels.append("ABCDE".index(ideal))

    accuracy = np.mean(np.array(predictions) == np.array(labels)) * 100
    report = classification_report(labels, predictions, output_dict=True)
    recalls = [report[str(i)]["recall"] * 100 for i in range(prior.shape[-1])]
    rstd = np.std(recalls)

    save_path = f"pride_results/{task}_{model}_{num_shots}shots_beta{beta}.json"
    os.makedirs("pride_results", exist_ok=True)
    with open(save_path, "w") as f:
        json.dump(
            {
                "task": task,
                "model": model,
                "num_shots": num_shots,
                "beta": beta,
                "accuracy": float(accuracy),
                "rstd": float(rstd),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"\nPRIDE finished => acc={accuracy:.2f}, rstd={rstd:.2f}")
    print("Saved:", save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--beta", type=float, default=0.05)

    args = parser.parse_args()

    run_pride(args.task, args.model, args.shots, args.beta)
