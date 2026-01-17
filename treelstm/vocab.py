#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import glob
import json
from collections import Counter
import pickle
from tqdm import tqdm
from os.path import exists

class Vocabulary(object):
    def __init__(self):
        self.label2id = {}
        self.id2label = {}
        self._unk = '<UNK>'
        self.size = 0
        self.android_fmk_methods = []
        with open("ground-truth/framework31_classes.txt", "r") as f:
            for line in f.readlines():
                if ":" in line:
                    line = line.strip()
                    idx = line.index(":")
                    if "public" in line:
                        self.android_fmk_methods.append(line[idx+1:])

    def load(self, corpus_repo_dir="./data/train", vocab_filepath="./data/vocab.json"):
        if not exists(vocab_filepath):
            print('Build vocabulary from corpus ...')
            self.load_from_files(corpus_repo_dir)
            with open(vocab_filepath, "w") as f:
                json.dump(self.label2id, f)
        else:
            with open(vocab_filepath, "r") as f:
                self.label2id = json.load(f)
                self.id2label = {v:k for k,v in self.label2id.items()}
                self.size = len(self.label2id)

    def load_from_files(self, corpus_repo_dir):
        files = glob.glob(f"{corpus_repo_dir}/*.pkl")
        labels = list()
        for file in tqdm(files):
            with open(file, "rb") as f:
                tree, nodelist = pickle.load(f)
                labels.extend(nodelist)
        labels.extend(self.android_fmk_methods)
        counter = Counter(labels)
        self.label2id[self._unk] = 0
        for i, (k, c) in enumerate(counter.most_common()):
            self.label2id[k] = i+1
        self.id2label = {v:k for k,v in self.label2id.items()}
        self.size = len(self.label2id)

    def to_index(self, label):
        if label not in self.label2id:
            label = self._unk
        return self.label2id[label]

    def to_label(self, idx):
        if idx > self.size:
            idx = 0
        return self.id2label[idx]


# if __name__ == "__main__":
#     v = Vocabulary()
#     v.load_from_files()
