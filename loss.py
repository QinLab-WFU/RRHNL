from argparse import Namespace

import torch
import torch.nn.functional as F
from torch import nn

from xbm import XBM
from _utils import gen_triplets
from utils import CenterHelper, CrossModalCenterHelper


class RRHNLLoss(nn.Module):
    def __init__(self, args: Namespace):
        super().__init__()

        self.margin = 0.25
        self.noise_rate = args.noise_rate
        self.normalized = "normalize" in args.backbone
        self.use_smooth = getattr(args, "use_smooth", True)

        self.center_helper = CenterHelper(args.n_classes, args.n_bits)
        self.xbm = XBM(args)
        self.last_keep = None

        # for threshold m
        self.m_list = []
        self.m_size = 30

    def fwd_triplet_loss(self, col_embs, col_labs, row_embs, row_labs):
        if not self.normalized:
            col_embs = F.normalize(col_embs)
            row_embs = F.normalize(row_embs)

        sim_mat = col_embs @ row_embs.T

        anc_idxes, pos_idxes, neg_idxes = (
            gen_triplets(col_labs) if col_labs is row_labs else gen_triplets(col_labs, row_labs)
        )

        S_ap = sim_mat[anc_idxes, pos_idxes]
        S_an = sim_mat[anc_idxes, neg_idxes]

        losses = F.relu(S_an - S_ap + self.margin)

        mask = losses > 0
        if mask.sum() == 0:
            return col_embs.new_tensor(0.0, requires_grad=True)

        return losses[mask].mean()

    def calc_keep(self, col_embs, col_labs, row_embs, row_labs):
        self.center_helper.update(row_embs, row_labs)
        center_embs, center_labs = self.center_helper.centers

        if center_embs.size(0) == 0:
            P_clean = torch.ones_like(col_labs.sum(1))
        else:
            # B x K, N x K -> B x N
            sim_exp = (col_embs @ center_embs.T).exp()
            # B x C, N x C -> B x N
            mask = (col_labs @ center_labs.T) > 0

            numerator = (sim_exp * mask).sum(dim=1)
            denominator = sim_exp.sum(dim=1)
            P_clean = numerator / denominator
            hit_cnt = mask.sum(dim=1)
            P_clean = torch.where(hit_cnt > 0, P_clean / hit_cnt, 1)

        # Calculate the threshold m using TRM or sTRM;
        idx_sorted = torch.argsort(P_clean)
        to_remove = idx_sorted[: int(self.noise_rate * len(P_clean))]
        m = P_clean[to_remove[-1]]

        if self.use_smooth:
            # ========== sTRM: sliding-window smooth threshold ==========
            if not torch.isnan(m) and m != 1.0:
                self.m_list.append(m.item())
                self.m_list = self.m_list[-self.m_size:]

            if len(self.m_list) > 0:
                keep = P_clean > sum(self.m_list) / len(self.m_list)
                if not keep.any():  # nothing keeps — fallback
                    keep = torch.ones_like(keep)
                    keep[to_remove] = False
                    self.m_list = self.m_list[-1:]
            else:
                keep = torch.ones_like(col_labs.sum(1), dtype=torch.bool)
                keep[to_remove] = False
        else:
            # ========== w/o sTRM: instantaneous threshold ==========
            if not torch.isnan(m) and m != 1.0:
                keep = P_clean > m
                if not keep.any():
                    keep = torch.ones_like(col_labs.sum(1), dtype=torch.bool)
                    keep[to_remove] = False
            else:
                keep = torch.ones_like(col_labs.sum(1), dtype=torch.bool)
                keep[to_remove] = False

        return keep

    def forward(self, embs, labs):
        self.last_keep = None
        xbm_embs, xbm_labs = self.xbm.get()

        if xbm_embs.size(0) == 0:
            loss1 = embs.new_tensor(0.0, requires_grad=True)
        else:
            keep = self.calc_keep(embs, labs, xbm_embs, xbm_labs)
            self.last_keep = keep.detach()
            # print(keep.sum() / keep.shape[0])
            embs, labs = embs[keep], labs[keep]
            loss1 = self.fwd_triplet_loss(embs, labs, xbm_embs, xbm_labs)
            self.center_helper.set_last_col_labs(labs)

        loss2 = self.fwd_triplet_loss(embs, labs, embs, labs)
        self.xbm.set(embs.clone().detach(), labs)

        return loss1, loss2
class TripletLoss(nn.Module):
    def __init__(self, args, margin=0.25, verbose=False, normalized=True):
        super().__init__()
        self.margin = margin
        self.verbose = verbose
        self.normalized = normalized

    def forward(self, embeddings, labels, embeddings_t):
        # if not self.normalized:
        embeddings = F.normalize(embeddings)
        embeddings_t = F.normalize(embeddings_t)

        # sim_mat = embeddings @ embeddings_t.T

        sim_mat = torch.mm(embeddings, embeddings_t.t())

        anc_idxes, pos_idxes, neg_idxes = gen_triplets(labels)

        S_ap = sim_mat[anc_idxes, pos_idxes]
        S_an = sim_mat[anc_idxes, neg_idxes]

        losses = F.relu(S_an - S_ap + self.margin)

        # mask = (losses > 0) & (S_ap - S_an >= 0)  # semi-hard
        mask = losses > 0  # all

        N = mask.sum()
        HN_ratio = 0

        if N == 0:
            loss = embeddings.new_tensor(0.0, requires_grad=True)
            # loss = torch.tensor(0.0, requires_grad=True, device=embeddings.device)
        else:
            loss = losses[mask].mean()

            N_hard = (mask & (S_an >= S_ap)).float().sum()
            HN_ratio = N_hard / N

        if not self.verbose:
            return loss

        return loss, N, HN_ratio





if __name__ == "__main__":
    from _utils import gen_test_data

    B, C, K = 4, 10, 8
    e, t, l = gen_test_data(B, C, K)
