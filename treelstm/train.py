#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
from os.path import exists
sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # add Libre to sys path

from vocab import Vocabulary
from model import InfoNCELoss, TreeAggregator
from data import TreeDataLoader
import torch
import torch.nn.functional as F
from logger import LOGGER
import config
import numpy as np
import math
import argparse
from tqdm import trange


def parse_arguments():
    parser = argparse.ArgumentParser(description='Training Model')
    parser.add_argument('--model_dim',           type=int, required=True, help='model dimension.')
    parser.add_argument('--vocab_embedding_dim', type=int, required=True, help='node embedding dimension.')
    parser.add_argument('--epochs',              type=int, required=True, help='training epochs.')
    return parser.parse_args()


if __name__ == "__main__":
    # args = parse_arguments()
    # config.HIDDEN_DIM = args.model_dim
    # config.TREE_VOCAB_EMBEDDING_DIM = args.vocab_embedding_dim
    # config.EPOCHS = args.epochs
    # MODEL_DIR = f"./model/adaptive_inlined_invariant_model_training_on_new_generated_dataset_dim{config.HIDDEN_DIM}.pt"
    # LOGGER.info(f"Adaptive Child Sum Tree-LSTM Training. Dim:{config.HIDDEN_DIM}")
    MODEL_DIR = "./model/adaptive_inlined_invariant_model_training_on_new_generated_dataset_dim64.pt"

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataloader = TreeDataLoader()
    model = TreeAggregator(config.HIDDEN_DIM, config.HIDDEN_DIM, dataloader.vocab.size, device)
    model.to(device)  # move model params to device
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    epoch_start = 1
    if config.RETRAINING:
        checkpoint = torch.load(config.CHECKPOINT_PATH, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch_start = checkpoint['epoch'] + 1

    lossF = InfoNCELoss()
    batches = math.ceil(dataloader.train_data_size / config.BATCH_SIZE)
    best_loss = float("inf")
    loss_values = np.zeros(batches)

    if not exists(config.MODEL_SAVE_PATH):
        os.makedirs(config.MODEL_SAVE_PATH)

    model.train()
    for epoch in range(epoch_start, config.EPOCHS + 1):    
        for batch_i in range(batches):
            LOGGER.info("Epoch {:02d} batch {:03d}/{:03d}".format(epoch, batch_i+1, batches))
            if batch_i < batches-1:
                start = config.BATCH_SIZE * batch_i
                end   = config.BATCH_SIZE * (batch_i + 1)
            else:
                start = config.BATCH_SIZE * batch_i
                end   = dataloader.train_data_size
            
            loss = 0
            for i in trange(start, end):
                atree, ptree, ntrees = dataloader.get_item(i)
                _, anchor_embed   = model(atree)
                _, positive_embed = model(ptree)
                negative_embeds = []
                for ntree in ntrees:
                    _, negative_embed = model(ntree)
                    negative_embeds.append(negative_embed)
                negative_embeds = torch.cat(negative_embeds, dim=0).unsqueeze(0)
                loss_i = lossF(anchor_embed, positive_embed, negative_embeds)
                loss += loss_i
                atree.clear(), ptree.clear()
                for ntree in ntrees:
                    ntree.clear()
            
            batch_loss = loss.detach().item()
            loss_values[batch_i] = batch_loss
            LOGGER.info("\t batch loss:{:.4f}".format(batch_loss))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        # model_save_path = join(config.MODEL_SAVE_PATH, f"treelstm_InfoNCE_dim64_learnable_global_mean_h_fusion_checkpoint.pt")
        loss_avg = np.sum(loss_values) / dataloader.train_data_size
        if loss_avg < best_loss:
            best_loss = loss_avg
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "vocab" : dataloader.vocab.label2id
            }
            torch.save(checkpoint, MODEL_DIR)
        dataloader.shuffle()    
        LOGGER.info("[EPOCH {}] Training loss:{:.4f}\n\n".format(epoch, loss_avg))
