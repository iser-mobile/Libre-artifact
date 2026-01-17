#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import os
sys.path.append(os.path.dirname(__file__))  # add current directory to sys path

from vocab import Vocabulary
import json
import pickle
import random
from os.path import join
from tree import update_tree_top2down


class TreeDataLoader(object):
    def __init__(self, 
                  train_samples_file="./data/train.json",
                  train_dataset_repo="./data/train"):
        """ 
        Load train data.
        
        Parameters
        ----------
        * `train_samples_file`: training data files.
        * `train_dataset_repo`: the root dir of samples.              
        """
        with open(train_samples_file, "r") as ft:
            self.train_data = json.load(ft)
        self.train_data_size = len(self.train_data)
        self.tree_data_repo  = train_dataset_repo
        self.vocab = Vocabulary()
        self.vocab.load()

    def shuffle(self):
        random.shuffle(self.train_data)

    def get_item(self, idx):
        """ 
        Get an item (a,p,n) from dataset. 
        
        Parameters
        ----------
        * `idx`: index.

        Returns
        ----------
        * (Tree, Tree, Tree).
        """
        item = self.train_data[idx]
        anchor    = self._load_tree(item['a'])
        # update_tree_top2down(anchor, 1)
        positive  = self._load_tree(item['p'])
        # update_tree_top2down(positive, 1)
        negatives,negnodes = [], []
        for i in range(20):
            negative = self._load_tree(item[f"n{i+1}"])
            # update_tree_top2down(negative, 1)
            negatives.append(negative)
            negnodes.append(negative.nodes) 
        # print(f"a:{anchor.nodes}, p:{positive.nodes}, n:{str(negnodes)}")
        return anchor, positive, negatives

    def _load_tree(self, filename):
        """ 
        Load tree data from file as Tree object.
        
        Parameters
        ----------
        * `filename`: sample file.

        Returns
        ----------
        * Tree.
        """
        data_dir = join(self.tree_data_repo, f"{filename}.pkl")
        with open(data_dir, "rb") as f:
            tree, _ = pickle.load(f)
            tree.update_node_id(self.vocab)
            return tree
