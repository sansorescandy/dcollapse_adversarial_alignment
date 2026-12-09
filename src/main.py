"""
Command-Line Entry Point for Single Transfer-Task Experiments.

Executes a single (dataset, source, target, method, seed) run, saves the entropy-selected
checkpoint, records epoch-by-epoch logs, and appends the summary row to the global CSV.
"""

import argparse
import os
import pandas as pd
import torch

from .data_loader import get_dataloaders, get_target_train_loader
from .models import CDANModel, DANNModel
from .trainer import set_deterministic_seed, train_and_evaluate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dimensional Collapse Under Adversarial Alignment - Experiment Runner"
    )
    parser.add_argument("--dataset", type=str, required=True, choices=["office31", "office_home"])
    parser.add_argument("--data_dir", type=str, required=True, help="Root path to dataset folder")
    parser.add_argument("--source", type=str, required=True, help="Source domain name")
    parser.add_argument("--target", type=str, required=True, help="Target domain name")
    parser.add_argument("--method", type=str, required=True, choices=["Source", "DANN", "CDAN"])
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--results_dir", type=str, default="./results", help="Directory for summary CSVs")
    parser.add_argument("--logs_dir", type=str, default="./logs", help="Directory for per-epoch history CSVs")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints", help="Directory for weights")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_deterministic_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 31 if args.dataset == "office31" else 65

    src_slug = args.source.replace(" ", "_")
    tgt_slug = args.target.replace(" ", "_")
    run_id = f"{args.method}_{src_slug}_to_{tgt_slug}_seed{args.seed}"

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.logs_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)

    summary_filename = (
        "office31_results_10seeds.csv"
        if args.dataset == "office31"
        else "office_home_results_10seeds.csv"
    )
    summary_path = os.path.join(args.results_dir, summary_filename)
    history_path = os.path.join(args.logs_dir, f"history_{run_id}.csv")
    ckpt_path = os.path.join(args.ckpt_dir, f"best_model_{run_id}.pth")

    # Resume-safe check: skip if both history and summary row already exist
    if os.path.exists(history_path) and os.path.exists(summary_path):
        existing_df = pd.read_csv(summary_path)
        already_done = (
            (existing_df["Metodo"] == args.method)
            & (existing_df["Origen"] == args.source)
            & (existing_df["Destino"] == args.target)
            & (existing_df["Seed"] == args.seed)
        ).any()
        if already_done:
            print(f"[SKIP] Completed run already exists: {run_id}")
            return

    print(f"[RUN] Dataset={args.dataset} | {args.source} -> {args.target} | {args.method} | Seed={args.seed}")

    src_train_loader, src_eval_loader = get_dataloaders(
        data_dir=args.data_dir,
        domain=args.source,
        batch_size=args.batch_size,
        is_source=True,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    tgt_train_loader = get_target_train_loader(
        data_dir=args.data_dir,
        domain=args.target,
        batch_size=args.batch_size,
        seed=args.seed,
        num_workers=args.num_workers,
    )
    tgt_eval_loader = get_dataloaders(
        data_dir=args.data_dir,
        domain=args.target,
        batch_size=args.batch_size,
        is_source=False,
        seed=args.seed,
        num_workers=args.num_workers,
    )

    if args.method == "CDAN":
        model = CDANModel(num_classes=num_classes, bottleneck_dim=256, random_dim=1024, pretrained=True).to(device)
    else:
        model = DANNModel(num_classes=num_classes, bottleneck_dim=256, pretrained=True).to(device)

    results = train_and_evaluate(
        model=model,
        method=args.method,
        src_train_loader=src_train_loader,
        src_eval_loader=src_eval_loader,
        tgt_train_loader=tgt_train_loader,
        tgt_eval_loader=tgt_eval_loader,
        device=device,
        epochs=args.epochs,
        checkpoint_path=ckpt_path,
        history_path=history_path,
    )

    row = {
        "Dataset": args.dataset,
        "Metodo": args.method,
        "Origen": args.source,
        "Destino": args.target,
        "Seed": args.seed,
        **results,
    }
    row_df = pd.DataFrame([row])

    if os.path.exists(summary_path):
        df_all = pd.read_csv(summary_path)
        df_all = df_all[~(
            (df_all["Metodo"] == args.method)
            & (df_all["Origen"] == args.source)
            & (df_all["Destino"] == args.target)
            & (df_all["Seed"] == args.seed)
        )]
        df_all = pd.concat([df_all, row_df], ignore_index=True)
    else:
        df_all = row_df

    df_all.to_csv(summary_path, index=False)
    print(
        f"[DONE] {run_id} | Target Acc: {results['Target_Acc']:.2f}% "
        f"(Oracle: {results['Oracle_Acc']:.2f}%) | Src FFI: {results['Src_FFI']:.4f} | "
        f"Src erank: {results['Src_Erank']:.2f}"
    )


if __name__ == "__main__":
    main()
