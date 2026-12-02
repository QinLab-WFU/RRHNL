import torch
from torch import nn
import torch.nn.functional as F
import os
import pickle

import numpy as np
import torch
from sklearn.mixture import GaussianMixture

from _data import build_loaders
from _utils import seed_everything

class CenterHelper(nn.Module):
    def __init__(self, n_classes, n_bits):
        super().__init__()

        self.register_buffer("center_embs", torch.zeros(n_classes, n_bits))
        self.last_col_labs = None

    def update(self, row_embs, row_labs):
        if self.last_col_labs is None:
            return

        for x in self.last_col_labs:
            mask = row_labs[:, x] == 1
            if mask.sum() > 0:
                center_emb = row_embs[mask].mean(0)
                self.center_embs[x].copy_(center_emb)

    def set_last_col_labs(self, col_labs):
        self.last_col_labs = (col_labs.sum(0) > 0).nonzero(as_tuple=True)[0]

    @property
    def centers(self):
        idxes = (self.center_embs.abs().sum(1) > 0).nonzero(as_tuple=True)[0]
        return self.center_embs[idxes], F.one_hot(idxes, self.center_embs.size(0)).float()


class CrossModalCenterHelper(nn.Module):
    def __init__(self, n_classes, n_bits):
        super().__init__()
        self.register_buffer("img_centers", torch.zeros(n_classes, n_bits))
        self.register_buffer("txt_centers", torch.zeros(n_classes, n_bits))
        self.last_col_labs = None

    def update(self, row_img_embs, row_txt_embs, row_labs):
        if self.last_col_labs is None:
            return

        for c in self.last_col_labs:
            mask = row_labs[:, c] == 1
            if mask.sum() > 0:
                self.img_centers[c].copy_(row_img_embs[mask].mean(0))
                self.txt_centers[c].copy_(row_txt_embs[mask].mean(0))

    def set_last_col_labs(self, col_labs):
        self.last_col_labs = (col_labs.sum(0) > 0).nonzero(as_tuple=True)[0]

    @property
    def centers(self):
        valid = ((self.img_centers.abs().sum(1) > 0) & (self.txt_centers.abs().sum(1) > 0)).nonzero(as_tuple=True)[0]
        center_labs = F.one_hot(valid, self.img_centers.size(0)).float()
        return self.img_centers[valid], self.txt_centers[valid], center_labs

if __name__ == "__main__":
    ch = CenterHelper(10, 8)
    ch.center_embs[3, 1] = 1.0
    print(ch.centers)



def add_noise_to_labels(labels: torch.Tensor, noise_rate: float):
    num_samples, num_labels = labels.shape
    num_noise = int(num_samples * noise_rate)
    # 创建一个随机的索引列表，用于选择要添加噪声的样本
    noise_indices = np.random.choice(num_samples, num_noise, replace=False)

    noisy_labels = labels.clone()  # keep origin labels unchanged!

    # 随机改变选定样本的标签
    for i in noise_indices:
        ones_indices = np.where(noisy_labels[i, :] == 1)[0]
        zeros_indices = np.where(noisy_labels[i, :] == 0)[0]

        # 随机选择一个值为1的元素，并将其变为0
        if len(ones_indices) > 0:
            j = np.random.choice(ones_indices)
            noisy_labels[i, j] = 0

        # 随机选择一个值为0的元素，并将其变为1
        if len(zeros_indices) > 0:
            j = np.random.choice(zeros_indices)
            noisy_labels[i, j] = 1

    return noisy_labels


def add_asymmetric_noise_to_labels(labels: torch.Tensor, noise_rate: float,
                                    dataset: str = "cifar") -> torch.Tensor:
    """
    Asymmetric label noise: flip labels to semantically similar classes
    instead of random flipping.

    CIFAR-10: uses fixed asymmetric mapping (truck->automobile, bird->plane,
              deer->horse, cat<->dog).
    Multi-label: uses class co-occurrence statistics to identify the most
                 confusable class for each category.
    """
    num_samples, num_labels = labels.shape
    num_noise = int(num_samples * noise_rate)
    noise_indices = np.random.choice(num_samples, num_noise, replace=False)

    noisy_labels = labels.clone()

    if dataset == "cifar":
        # CIFAR-10 asymmetric mapping (standard in literature)
        # 0=airplane, 1=automobile, 2=bird, 3=cat,
        # 4=deer, 5=dog, 6=frog, 7=horse, 8=ship, 9=truck
        asym_map = {
            9: 1,   # truck -> automobile
            2: 0,   # bird  -> airplane
            4: 7,   # deer  -> horse
            3: 5,   # cat  <-> dog
            5: 3,   # dog   -> cat
        }
        for i in noise_indices:
            true_label = int(torch.argmax(labels[i]))
            if true_label in asym_map:
                noisy_labels[i, true_label] = 0
                noisy_labels[i, asym_map[true_label]] = 1
            else:
                zeros = np.where(noisy_labels[i, :] == 0)[0]
                noisy_labels[i, true_label] = 0
                noisy_labels[i, int(np.random.choice(zeros))] = 1
    else:
        # Multi-label: use co-occurrence for asymmetric flipping
        labels_np = labels.numpy()
        co_occur = labels_np.T @ labels_np
        np.fill_diagonal(co_occur, 0)

        for i in noise_indices:
            ones = np.where(noisy_labels[i, :] == 1)[0]
            if len(ones) == 0:
                continue
            flip_from = int(np.random.choice(ones))
            noisy_labels[i, flip_from] = 0

            co_occur_vec = co_occur[flip_from]
            co_occur_vec[ones] = -1
            if co_occur_vec.max() > 0:
                flip_to = int(co_occur_vec.argmax())
            else:
                zeros = np.where(noisy_labels[i, :] == 0)[0]
                flip_to = int(np.random.choice(zeros))
            noisy_labels[i, flip_to] = 1

    return noisy_labels


def get_pred(net, dataloader, W, epoch, threshold=0.3):
    device = next(net.parameters()).device
    net.eval()

    all_losses = torch.zeros(len(dataloader.dataset), device=device)
    with torch.no_grad():
        for images, labels, indices in dataloader:
            images, labels = images.to(device), labels.to(device)
            embeddings = net(images)
            labels_ = (labels - 0.5) * 2  # [-1, 1]
            sims = embeddings @ W.tanh().T  # N X C  [-1, 1]
            loss_ = (labels_ - sims) ** 2
            loss = (loss_ * labels).max(1).values
            all_losses[indices] = loss
            # right = ((gt_labels == labels).float().mean(1) == 1).float()

    min_l = all_losses.min()
    max_l = all_losses.max()
    all_losses = (all_losses - min_l + 1e-8) / (max_l - min_l + 1e-8)
    all_losses = all_losses.unsqueeze(1)

    all_losses = all_losses.cpu().numpy()

    gmm = GaussianMixture(n_components=2, max_iter=10, tol=5e-1, reg_covar=5e-4)
    gmm.fit(all_losses)
    prob = gmm.predict_proba(all_losses)

    prob = prob[:, gmm.means_.argmin()]

    cur_threshold = threshold if epoch + 1 >= 20 else 0.0
    pred = (prob >= cur_threshold).astype(np.float32)

    return torch.from_numpy(pred)


def add_long_tail_noise_to_labels(labels, noise_rate, dataset="cifar"):
    """
    Long-tail (class-imbalanced) label noise: head classes get lower noise,
    tail classes get higher noise.

    Single-label (CIFAR): noise_rate varies by class index.
        head (classes 0-4): noise = noise_rate * 0.5
        tail (classes 5-9): noise = noise_rate * 1.5

    Multi-label: uses per-class sample counts to define head (top 50%)
    and tail (bottom 50%) classes.
    """
    assert noise_rate > 0
    n_samples, n_classes = labels.shape

    if torch.is_tensor(labels):
        noisy_labels = labels.clone()
        labels_np = labels.numpy()
    else:
        noisy_labels = labels.copy()
        labels_np = labels

    if dataset == "cifar":
        # Single-label: fixed head/tail split by class index
        # head: 0-4, tail: 5-9
        head_classes = list(range(0, 5))
        tail_classes = list(range(5, 10))

        true_labels = np.argmax(labels_np, axis=1)

        for i in range(n_samples):
            cls = int(true_labels[i])
            if cls in head_classes:
                p = noise_rate * 0.5
            elif cls in tail_classes:
                p = noise_rate * 1.5
            else:
                p = noise_rate
            p = min(p, 1.0)

            if np.random.random() < p:
                # Flip to a random different class
                other_classes = [c for c in range(n_classes) if c != cls]
                new_cls = int(np.random.choice(other_classes))
                if torch.is_tensor(noisy_labels):
                    noisy_labels[i, cls] = 0
                    noisy_labels[i, new_cls] = 1
                else:
                    noisy_labels[i][cls] = 0
                    noisy_labels[i][new_cls] = 1
    else:
        # Multi-label: compute class frequencies for head/tail
        class_counts = labels_np.sum(axis=0)
        sorted_classes = np.argsort(class_counts)[::-1]  # descending
        n_head = n_classes // 2
        head_classes = set(sorted_classes[:n_head].tolist())
        tail_classes = set(sorted_classes[n_head:].tolist())

        for i in range(n_samples):
            if torch.is_tensor(noisy_labels):
                pos_classes = np.where(noisy_labels[i].numpy() == 1)[0]
            else:
                pos_classes = np.where(noisy_labels[i] == 1)[0]

            if len(pos_classes) == 0:
                continue

            for cls in pos_classes:
                if cls in head_classes:
                    p = noise_rate * 0.5
                elif cls in tail_classes:
                    p = noise_rate * 1.5
                else:
                    p = noise_rate
                p = min(p, 1.0)

                if np.random.random() < p:
                    zeros = np.where(
                        noisy_labels[i].numpy() == 0 if torch.is_tensor(noisy_labels)
                        else noisy_labels[i] == 0
                    )[0]
                    if len(zeros) > 0:
                        flip_to = int(np.random.choice(zeros))
                        if torch.is_tensor(noisy_labels):
                            noisy_labels[i, int(cls)] = 0
                            noisy_labels[i, flip_to] = 1
                        else:
                            noisy_labels[i][int(cls)] = 0
                            noisy_labels[i][flip_to] = 1

    return noisy_labels


if __name__ == "__main__":
    for noise_rate in [0.2, 0.4, 0.6, 0.8]:
        for dataset in ["cifar", "nuswide", "flickr", "coco"]:
            print(f"Processing dataset: {dataset}")

            train_loader, query_loader, dbase_loader = build_loaders(
                dataset, "../_datasets", batch_size=128, num_workers=4
            )

            nl_dir = f"./output/noise_rate={noise_rate}"
            nl_pth = f"{nl_dir}/{dataset}_{noise_rate}_noisy_labels.pkl"
            assert not os.path.exists(nl_pth)

            os.makedirs(nl_dir, exist_ok=True)
            all_labels = train_loader.dataset.get_all_labels()

            seed_everything()

            noisy_labels = add_noise_to_labels(all_labels, noise_rate)
            with open(nl_pth, "wb") as f:
                pickle.dump(noisy_labels, f)
            print(f"Saving noisy labels to: {nl_pth}")
