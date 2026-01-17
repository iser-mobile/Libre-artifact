#!/usr/bin/env python3
# -*- coding: utf-8 -*-


import sys
import os
sys.path.append(os.path.dirname(__file__))  # add current directory to sys path
import torch
import torch.nn as nn
import torch.nn.functional as F
from tree import Tree
import config


class TreeAggregator(nn.Module):
    def __init__(self, input_dim, hidden_dim, vocab_size, device):
        """ Tree Aggregator
        
            Parameters
            ----------
              input_dim: input dimension.
              hidden_dim: hidden dimension.
              vocab_size: collected from train dataset.
              device: cpu / cuda:0

            Returns
            ----------
              
        """
        super(TreeAggregator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.device = device
        self.ioux = nn.Linear(input_dim,  3 * hidden_dim)
        self.iouh = nn.Linear(hidden_dim, 3 * hidden_dim)

        self.vocab_emb = nn.Embedding(vocab_size, input_dim, padding_idx=0)


    def node_forward(self, input_i, child_c, child_h):
        child_h_sum = torch.sum(child_h, dim=0, keepdim=True)
        iou = self.ioux(input_i) + self.iouh(child_h_sum)                           # (1, hidden_dim * 3)
        i, o, u = torch.split(iou, self.hidden_dim, dim=1)                          # (1, hidden_dim)
        i, o, u = torch.sigmoid(i), torch.sigmoid(o), torch.tanh(u)
        
        if child_h.size(0) == 0:
            c = i * u
        else:
            c = i * u + torch.mean(child_c, dim=0, keepdim=True)  
        h = o * torch.tanh(c)
        return c, h
        
    def forward(self, tree:Tree):
        input_i = self.vocab_emb(torch.as_tensor([tree.idx], dtype=torch.long, device=self.device)) # (1, D)
        if tree.is_leaf():
            empty = torch.zeros((0, self.hidden_dim), device=self.device)
            return self.node_forward(input_i, empty, empty)

        child_cs, child_hs = [], []
        with torch.no_grad():
            for child in tree.children:
                c, h = self.forward(child)
                child_cs.append(c)
                child_hs.append(h)
        child_c = torch.cat(child_cs, dim=0)    # (K, hidden_dim)
        child_h = torch.cat(child_hs, dim=0)    # (K, hidden_dim)
        return self.node_forward(input_i, child_c, child_h)


class InfoNCELoss(nn.Module):
    def __init__(self, temperature=0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, a_embed, p_embed, n_embeds):
        a_embed  = F.normalize(a_embed,  p=2, dim=1)
        p_embed  = F.normalize(p_embed,  p=2, dim=1)
        n_embeds = F.normalize(n_embeds, p=2, dim=2)

        pos_sim  = torch.sum(a_embed * p_embed, dim=1, keepdim=True)     # [1, 1]
        neg_sims = torch.bmm(n_embeds, a_embed.unsqueeze(2)).squeeze(2) # [1, N]
        logits = torch.cat([pos_sim, neg_sims], dim=1) / self.temperature
        labels = torch.zeros(a_embed.size(0), dtype=torch.long, device=a_embed.device)
        loss = F.cross_entropy(logits, labels)
        return loss
