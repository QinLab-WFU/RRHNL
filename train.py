import json
import os
import pickle
import time

import torch
from loguru import logger

from loss import TripletLoss
from _data import build_loaders, get_topk, get_class_num
from _network import build_model
from _utils import (
    AverageMeter,
    build_optimizer,
    calc_learnable_params,
    calc_map_eval,
    EarlyStopping,
    init,
    print_in_md,
    save_checkpoint,
    seed_everything,
    validate_smart,
    rename_output,
)
from config import get_config
from loss import RRHNLLoss


def train_epoch(args, dataloader, net, criterion, optimizer, epoch, noisy_labels=None):
    tic = time.time()

    stat_meters = {}
    for x in ["loss1", "loss2", "loss", "mAP"]:
        stat_meters[x] = AverageMeter()
    pre_total = 0
    pre_retained = 0
    pre_clean_total = 0
    pre_clean_retained = 0

    net.train()
    for images, labels, indices in dataloader:
        images, labels = images.to(args.device), labels.to(args.device)

        embeddings = net(images)

        # NRCH labels are stored in dataset order. The dataloader-provided
        # indices are therefore required to keep labels aligned after shuffle.
        batch_labels = labels if noisy_labels is None else noisy_labels[indices].to(args.device)
        # 双重损失函数联合优化
        out = criterion(embeddings, batch_labels)
        keep = getattr(criterion, "last_keep", None)
        if keep is not None and noisy_labels is not None:
            clean = (batch_labels == labels).all(dim=1)
            pre_total += keep.numel()
            pre_retained += keep.sum().item()
            pre_clean_total += clean.sum().item()
            pre_clean_retained += (keep & clean).sum().item()
        if isinstance(out, tuple):
            loss1, loss2 = out
        else:
            loss1, loss2 = out, out.new_tensor(0.0, requires_grad=True)

        stat_meters["loss1"].update(loss1.item())
        stat_meters["loss2"].update(loss2.item())

        loss = args.lambda1 * loss1 + args.lambda2 * loss2
        stat_meters["loss"].update(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # to check overfitting
        map_v = calc_map_eval(embeddings.detach().sign(), labels)
        stat_meters["mAP"].update(map_v)

        torch.cuda.empty_cache()

    toc = time.time()
    sm_str = ""
    for x in stat_meters.keys():
        sm_str += f"[{x}:{stat_meters[x].avg:.4f}]"
    if pre_total > 0:
        pre_clean_ratio = pre_clean_total / pre_total
        pre_precision = pre_clean_retained / max(pre_retained, 1)
        pre_retained_ratio = pre_retained / pre_total
        sm_str += (
            f"[PRE_clean_base:{pre_clean_ratio:.4f}]"
            f"[PRE_precision:{pre_precision:.4f}]"
            f"[PRE_retained:{pre_retained_ratio:.4f}]"
        )

    gpu_mem_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    torch.cuda.reset_peak_memory_stats()

    logger.info(
        f"[Training][dataset:{args.dataset}][bits:{args.n_bits}][epoch:{epoch}/{args.n_epochs - 1}]"
        f"[time:{(toc - tic):.3f}][GPU_mem:{gpu_mem_gb:.1f}GB]{sm_str}"
    )


def train_init(args):
    # setup net
    net = build_model(args, True)

    # setup criterion
    if args.loss_type == "prism":
        criterion = RRHNLLoss(args).to(args.device)
    elif args.loss_type == "triplet":
        criterion = TripletLoss(normalized="normalize" in args.backbone)
    else:
        raise NotImplementedError

    logger.info(f"Number of learnable params: {calc_learnable_params(net)}")

    # setup optimizer
    optimizer = build_optimizer(args.optimizer, net.parameters(), lr=args.lr, weight_decay=args.wd)

    return net, criterion, optimizer


def train(args, train_loader, query_loader, dbase_loader):
    net, criterion, optimizer = train_init(args)
    noisy_labels = load_noisy_labels(args, train_loader)

    early_stopping = EarlyStopping()

    for epoch in range(args.n_epochs):
        train_epoch(args, train_loader, net, criterion, optimizer, epoch, noisy_labels)

        # we monitor mAP@topk validation accuracy every 5 epochs
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.n_epochs:
            early_stop = validate_smart(
                args,
                query_loader,
                dbase_loader,
                early_stopping,
                epoch,
                model=net,
                multi_thread=args.multi_thread,
            )
            if early_stop:
                break

    if early_stopping.counter == early_stopping.patience:
        logger.info(
            f"Without improvement, will save & exit, best mAP: {early_stopping.best_map:.3f}, best epoch: {early_stopping.best_epoch}"
        )
    else:
        logger.info(
            f"Reach epoch limit, will save & exit, best mAP: {early_stopping.best_map:.3f}, best epoch: {early_stopping.best_epoch}"
        )

    save_checkpoint(args, early_stopping.best_checkpoint)

    return early_stopping.best_epoch, early_stopping.best_map


def load_noisy_labels(args, train_loader):
    """Load a fixed NRCH noisy-label matrix in dataset sample order."""
    clean_labels = train_loader.dataset.get_all_labels()
    clean_labels = torch.as_tensor(clean_labels, dtype=torch.float32).cpu()

    if args.noise_rate == 0:
        logger.info("noise_rate=0: using dataset-provided labels")
        return None
    if args.noise_rate is None or not 0 < args.noise_rate < 1:
        raise ValueError(f"noise_rate must be 0 or lie in (0, 1), got {args.noise_rate}")

    root = args.noise_dir
    if root is None:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noisy_labels")
    root = os.path.abspath(os.path.expanduser(root))
    rate = f"{args.noise_rate:g}"
    label_path = os.path.join(
        root,
        f"noise_rate={rate}",
        f"{args.dataset}_{rate}_noisy_labels.pkl",
    )

    if not os.path.isfile(label_path):
        raise FileNotFoundError(
            "NRCH noisy-label file was not found:\n"
            f"  {label_path}\n"
            "Generate or copy the fixed NRCH PKL before training."
        )

    with open(label_path, "rb") as f:
        noisy_labels = torch.as_tensor(pickle.load(f), dtype=torch.float32).cpu()
    if noisy_labels.shape != clean_labels.shape:
        raise ValueError(
            f"Noisy-label shape mismatch for {args.dataset}: expected "
            f"{tuple(clean_labels.shape)}, got {tuple(noisy_labels.shape)} from {label_path}. "
            "The baseline and RRHNL must use the same training split and sample ordering."
        )

    logger.info(
        f"Loaded fixed NRCH noisy labels: rate={args.noise_rate:g}, "
        f"shape={tuple(noisy_labels.shape)}, path={label_path}"
    )
    return noisy_labels


def main():
    init()
    args = get_config()

    if getattr(args, "rename", False):
        rename_output(args)

    dummy_logger_id = None
    output_root = args.save_dir
    noise_rates = [args.noise_rate] if args.noise_rate is not None else [0.2, 0.4, 0.6, 0.8]
    for noise_rate in noise_rates:
        if str(noise_rate) in args.skips:
            continue
        print(f"Processing noise_rate: {noise_rate}")
        args.noise_rate = noise_rate
        rst = []
        for hash_bit in args.bits:
            if str(hash_bit) in args.skips:
                continue
            print(f"Processing hash-bit: {hash_bit}")
            args.n_bits = hash_bit

            for dataset in args.datasets:
                if dataset in args.skips:
                    continue
                print(f"Processing dataset: {dataset}")
                args.dataset = dataset
                args.n_classes = get_class_num(dataset)
                args.topk = get_topk(dataset)

                # Match Baseline_NL: reset the seed and rebuild loaders for
                # every independent dataset/bit/noise-rate run.
                seed_everything(args.seed)
                train_loader, query_loader, dbase_loader, _ = build_loaders(
                    dataset, args.data_dir, batch_size=args.batch_size, num_workers=args.n_workers
                )
                args.n_samples = len(train_loader.dataset)

                args.save_dir = os.path.join(
                    output_root, f"{dataset}_nr={noise_rate:g}", str(hash_bit)
                )
                os.makedirs(args.save_dir, exist_ok=True)
                if any(x.endswith(".pth") for x in os.listdir(args.save_dir)):
                    print(f"*.pth exists in {args.save_dir}, will pass...")
                    continue

                if dummy_logger_id is not None:
                    logger.remove(dummy_logger_id)
                dummy_logger_id = logger.add(f"{args.save_dir}/train.log", mode="w", level="INFO")

                with open(f"{args.save_dir}/config.json", "w") as f:
                    json.dump(vars(args), f, indent=4, sort_keys=True)

                best_epoch, best_map = train(args, train_loader, query_loader, dbase_loader)
                rst.append({"dataset": dataset, "hash_bit": hash_bit, "best_epoch": best_epoch, "best_map": best_map})

        print(f"noise_rate: {noise_rate}")
        print_in_md(rst)
        print("-" * 10)


if __name__ == "__main__":
    main()
