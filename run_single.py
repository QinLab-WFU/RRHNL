"""Single-run script. Set noise_type to 'symmetric' or 'asymmetric'."""
import argparse
import json
import os
import pickle

from loguru import logger

from _data import build_loaders, get_topk, get_class_num
from _network import build_model
from _utils import (
    EarlyStopping,
    build_optimizer,
    calc_learnable_params,
    init,
    save_checkpoint,
    seed_everything,
    validate_smart,
)
from config import get_config
from loss import PRISMLoss
import train as training
from train import train_epoch
from NRCH.utils import add_noise_to_labels, add_asymmetric_noise_to_labels


def main():
    init()

    parser = argparse.ArgumentParser(description="Run one PRISM training experiment.")
    parser.add_argument("--dataset", choices=["cifar", "nuswide", "flickr", "coco"], default="flickr")
    parser.add_argument("--noise-rate", type=float, choices=[0.2, 0.4, 0.6, 0.8], default=0.4)
    parser.add_argument("--noise-type", choices=["symmetric", "asymmetric"], default="symmetric")
    parser.add_argument("--bits", type=int, choices=[32, 64, 128], default=64)
    parser.add_argument("--seed", type=int, default=None, help="Training seed; defaults to config.py.")
    parser.add_argument("--noise-seed", type=int, default=0, help="Seed used to generate synthetic noisy labels.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-root", default="./output_pre_eval")
    run_args, remaining_args = parser.parse_known_args()
    args = get_config(remaining_args)

    args.dataset = run_args.dataset
    args.n_bits = run_args.bits
    args.noise_rate = run_args.noise_rate
    args.noise_type = run_args.noise_type
    args.n_epochs = run_args.epochs
    args.batch_size = run_args.batch_size
    if run_args.seed is not None:
        args.seed = run_args.seed

    # ---- 数据集相关 ----
    args.n_classes = get_class_num(args.dataset)
    args.topk = get_topk(args.dataset)

    train_loader, query_loader, dbase_loader, _ = build_loaders(
        args.dataset, args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.n_workers,
    )
    args.n_samples = len(train_loader.dataset)

    # ---- 噪声标签 ----
    seed_everything(run_args.noise_seed)
    if args.noise_type == "asymmetric":
        nl_dir = f"../NRCH/output/asymmetric/noise_rate={args.noise_rate}"
    else:
        nl_dir = f"../NRCH/output/noise_rate={args.noise_rate}"
    os.makedirs(nl_dir, exist_ok=True)
    nl_pth = f"{nl_dir}/{args.dataset}_{args.noise_rate}_seed={run_args.noise_seed}_noisy_labels.pkl"

    if os.path.exists(nl_pth):
        with open(nl_pth, "rb") as f:
            noisy_labels = pickle.load(f)
        logger.info(f"Loaded existing noisy labels from {nl_pth}")
    else:
        from NRCH.utils import add_noise_to_labels, add_asymmetric_noise_to_labels
        all_labels = train_loader.dataset.get_all_labels()
        if args.noise_type == "asymmetric":
            noisy_labels = add_asymmetric_noise_to_labels(
                all_labels, args.noise_rate, args.dataset)
        else:
            noisy_labels = add_noise_to_labels(all_labels, args.noise_rate)
        with open(nl_pth, "wb") as f:
            pickle.dump(noisy_labels, f)
        logger.info(f"Generated and saved {args.noise_type} noisy labels to {nl_pth}")

    training.noisy_labels = noisy_labels.to(args.device)
    args.noise_seed = run_args.noise_seed

    # ---- 输出目录 ----
    noise_prefix = f"noise_type={args.noise_type}/" if args.noise_type != "symmetric" else ""
    args.save_dir = (
        f"{run_args.output_root}/{noise_prefix}noise_rate={args.noise_rate}/"
        f"{args.backbone}/{args.dataset}/{args.n_bits}/"
        f"noise_seed={run_args.noise_seed}/train_seed={args.seed}"
    )
    os.makedirs(args.save_dir, exist_ok=True)

    logger.add(f"{args.save_dir}/train.log", mode="w", level="INFO")

    with open(f"{args.save_dir}/config.json", "w") as f:
        json.dump(vars(args), f, indent=4, sort_keys=True)

    # ---- 训练 ----
    seed_everything(args.seed)
    net, criterion, optimizer = train_init(args)

    early_stopping = EarlyStopping()
    for epoch in range(args.n_epochs):
        train_epoch(args, train_loader, net, criterion, optimizer, epoch)
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.n_epochs:
            early_stop = validate_smart(
                args, query_loader, dbase_loader,
                early_stopping, epoch,
                model=net, multi_thread=args.multi_thread,
            )
            if early_stop:
                break

    logger.info(f"Best mAP: {early_stopping.best_map:.4f} at epoch {early_stopping.best_epoch}")
    save_checkpoint(args, early_stopping.best_checkpoint)


def train_init(args):
    net = build_model(args, True)
    criterion = PRISMLoss(args).to(args.device)
    logger.info(f"Learnable params: {calc_learnable_params(net)}")
    optimizer = build_optimizer(args.optimizer, net.parameters(), lr=args.lr, weight_decay=args.wd)
    return net, criterion, optimizer


if __name__ == "__main__":
    main()
