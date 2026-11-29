""" Pre-trained model comparison

The script compares four simple transfer-learning strategies on IMDb:

1. classification head only
2. head + the last Transformer layer
3. head + the last two Transformer layers
4. the whole Transformer network

The validation accuracy is used for the Pareto plot.  The test set is kept
separate and is reported after each experiment as an additional metric.
"""

import argparse
import gc
import os
import random
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DATASET_NAME = "stanfordnlp/imdb"
DEFAULT_MODEL = "distilbert-base-uncased"


def set_seed(seed):
    """Make the data split and model initialization repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device():
    """Use CUDA, Apple MPS, or CPU, in that order."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=258)
    parser.add_argument(
        "--max-train",
        type=int,
        default=None,
        help="Use only this many training reviews.",
    )
    parser.add_argument(
        "--max-validation",
        type=int,
        default=None,
        help="Use only this many validation reviews.",
    )
    parser.add_argument(
        "--max-test",
        type=int,
        default=None,
        help="Use only this many test reviews.",
    )
    return parser.parse_args()


def tokenize_dataset(dataset, tokenizer, max_length):
    """Tokenize text and remove the original string to save memory."""

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return dataset.map(tokenize_batch, batched=True, remove_columns=["text"])


def make_collator(tokenizer):
    """Pad each batch and move the dataset's singular label to ``labels``."""

    def collate(features):
        labels = torch.tensor([feature["label"] for feature in features], dtype=torch.long)
        token_features = [
            {key: value for key, value in feature.items() if key != "label"}
            for feature in features
        ]
        batch = tokenizer.pad(token_features, padding=True, return_tensors="pt")
        batch["labels"] = labels
        return batch

    return collate


def set_requires_grad(module, trainable):
    """Freeze or unfreeze every parameter in a module."""
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def configure_trainable_layers(model, experiment):
    """Select which DistilBERT layers are trainable for one experiment."""
    set_requires_grad(model, False)

    # DistilBERT's classification head modules.
    set_requires_grad(model.pre_classifier, True)
    set_requires_grad(model.classifier, True)

    if experiment == "last_1":
        set_requires_grad(model.distilbert.transformer.layer[-1], True)
    elif experiment == "last_2":
        for layer in model.distilbert.transformer.layer[-2:]:
            set_requires_grad(layer, True)
    elif experiment == "all":
        set_requires_grad(model, True)
    elif experiment != "head":
        raise ValueError(f"Unknown experiment: {experiment}")


def count_trainable_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def evaluate(model, loader, device):
    """Return accuracy and macro F1 without calculating gradients."""
    model.eval()
    predictions = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            logits = model(**{key: value for key, value in batch.items() if key != "labels"}).logits
            predictions.extend(torch.argmax(logits, dim=-1).cpu().numpy())
            labels.extend(batch["labels"].cpu().numpy())

    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro"),
    }


def train_one_experiment(
    experiment,
    model_name,
    train_loader,
    validation_loader,
    test_loader,
    device,
    epochs,
    learning_rate,
    seed,
):
    """Load a fresh model, fine-tune the selected layers, and evaluate it."""
    # Resetting the seed gives every experiment the same random classifier head.
    set_seed(seed)
    model_options = {"num_labels": 2}
    if device.type == "mps": # MAC specific optimisation
        model_options["attn_implementation"] = "eager"
    model = AutoModelForSequenceClassification.from_pretrained(model_name, **model_options)
    configure_trainable_layers(model, experiment)
    model.to(device)

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)

    start_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()
            outputs = model(**batch)
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_parameters, max_norm=1.0)
            optimizer.step()
            total_loss += outputs.loss.item()

        mean_loss = total_loss / len(train_loader)
        validation = evaluate(model, validation_loader, device)
        print(
            f"{experiment:>6} | epoch {epoch + 1}/{epochs} | "
            f"loss {mean_loss:.4f} | validation accuracy {validation['accuracy']:.4f}"
        )

    validation = evaluate(model, validation_loader, device)
    test = evaluate(model, test_loader, device)
    elapsed = time.perf_counter() - start_time

    result = {
        "experiment": experiment,
        "trainable_parameters": count_trainable_parameters(model),
        "validation_accuracy": validation["accuracy"],
        "validation_macro_f1": validation["macro_f1"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "training_seconds": elapsed,
    }

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return result


def save_pareto_plot(results, output_path):
    """Save accuracy against trainable parameter count and highlight the frontier."""
    results = results.sort_values("trainable_parameters")
    frontier = []
    best_accuracy = -1.0
    for _, row in results.iterrows():
        if row["validation_accuracy"] > best_accuracy:
            frontier.append(row)
            best_accuracy = row["validation_accuracy"]

    plt.figure(figsize=(8, 5))
    plt.scatter(
        results["trainable_parameters"],
        results["validation_accuracy"],
        s=80,
        label="Experiments",
    )
    for _, row in results.iterrows():
        plt.annotate(
            row["experiment"],
            (row["trainable_parameters"], row["validation_accuracy"]),
            xytext=(5, 5),
            textcoords="offset points",
        )

    if frontier:
        frontier = pd.DataFrame(frontier)
        plt.plot(
            frontier["trainable_parameters"],
            frontier["validation_accuracy"],
            linestyle="--",
            color="tab:red",
            label="Pareto frontier",
        )

    plt.xscale("log")
    plt.xlabel("Number of trainable parameters (log scale)")
    plt.ylabel("Validation accuracy")
    plt.title("IMDb transfer learning: accuracy vs. trainable weights")
    plt.ylim(0.5, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    args = parse_args()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device()
    print(f"Using device: {device}")
    print("Loading IMDb dataset...")

    dataset = load_dataset(DATASET_NAME)
    train_validation = dataset["train"].train_test_split(
        test_size=0.1,
        seed=args.seed,
        stratify_by_column="label",
    )
    splits = {
        "train": train_validation["train"],
        "validation": train_validation["test"],
        "test": dataset["test"],
    }

    limits = {
        "train": args.max_train,
        "validation": args.max_validation,
        "test": args.max_test,
    }
    for split_name, limit in limits.items():
        if limit is not None:
            splits[split_name] = splits[split_name].select(
                range(min(limit, len(splits[split_name])))
            )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenized = {
        name: tokenize_dataset(split, tokenizer, args.max_length)
        for name, split in splits.items()
    }
    collator = make_collator(tokenizer)
    train_loader = DataLoader(
        tokenized["train"],
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    validation_loader = DataLoader(
        tokenized["validation"],
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
    )
    test_loader = DataLoader(
        tokenized["test"],
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collator,
    )

    experiments = ["head", "last_1", "last_2", "all"]
    results = []
    for experiment in experiments:
        print(f"\nStarting experiment: {experiment}")
        results.append(
            train_one_experiment(
                experiment=experiment,
                model_name=args.model_name,
                train_loader=train_loader,
                validation_loader=validation_loader,
                test_loader=test_loader,
                device=device,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                seed=args.seed,
            )
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_dir / "transfer_learning_results.csv", index=False)
    save_pareto_plot(results_df, output_dir / "pareto_frontier.png")

    print("\nFinal results:")
    print(results_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved results to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
