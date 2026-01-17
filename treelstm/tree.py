#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import sys
import os
sys.path.append(os.path.dirname(__file__))  # add current directory to sys path
import torch
from vocab import Vocabulary
import random
import hashlib
from typing import List


class Tree(object):
    def __init__(self, label, norm, idx, code_size, callsites):
        """ A constructor of Tree object.
        
            Parameters
            ----------
              label: node label.
              norm: normalization signature.
              idx: index of norm signature.
              code_size: the code size of current function.
              callsites: callsites count of current function.

            Returns
            ----------
              
        """
        self.label = label
        self.norm = norm
        self.idx = idx
        self.depth = 0                               # tree current depth
        self.nodes = 1                               # tree current nodes
        self.parent = None
        self.code_size = code_size
        self.callsites = callsites                  # current udef api invoke count 
        self.fingerprint = None                     # MD5 hash for fingerprint
        self.children = []
        self.c = None   # cell   state
        self.h = None   # hidden state

    def add_child(self, child: Tree):
        self.children.append(child)

    def add_child_list(self, child_list: List[Tree]):
        self.children.extend(child_list)

    def update_node_state(self, c, h):
        self.c = c
        self.h = h

    def update_depth(self, depth):
        self.depth = depth

    def update_nodes(self, nodes):
        self.nodes = nodes

    def md5_hex(self, s:str):
        return hashlib.md5(s.encode("utf-8")).hexdigest()

    def update_fingerprint(self):
        if self.is_leaf():
            self.fingerprint = self.md5_hex(self.norm)
        else:
            fingerprints = sorted([c.fingerprint for c in self.children])
            fingerprints.append(self.md5_hex(self.norm))
            _fingerprints_str = "".join(fingerprints)
            self.fingerprint = self.md5_hex(_fingerprints_str)
    
    def get_all_normnodes(self):
        normnodes = []
        queue = [self]
        while queue:
            node = queue.pop(0)
            normnodes.append(node.norm)
            for child in node.children:
                queue.append(child)
        return normnodes

    def is_leaf(self):
        return len(self.children) == 0
    
    def clear(self):
        for child in self.children:
            child.clear()
        self.children = []
        if isinstance(self.c, torch.Tensor):
            self.c = self.c.detach().cpu()
        if isinstance(self.h, torch.Tensor):
            self.h = self.h.detach().cpu()
        self.c = None
        self.h = None

    def update_node_id(self, vocab:Vocabulary):
        self.idx = vocab.to_index(self.norm)
        for child in self.children:
            child.update_node_id(vocab)

    def to_dict(self):
        """ Serialize Tree object to dict object.
        
            Parameters
            ----------
              self
              
            Returns
            ----------
              json_str (dict).
        """
        children = []
        for child in self.children:
            children.append(child.to_dict())
        json_str = {
            "label": self.label,
            "norm": self.norm,
            "idx": self.idx,
            "depth": self.depth,
            "nodes": self.nodes,
            "code_size": self.code_size,
            "fingerprint": self.fingerprint,
            "callsites": self.callsites,
            "children": children 
        }
        return json_str


def collect_candidate_nodes(root:Tree):
    """ 
    Collect candidate method nodes from Tree. 
    
    Parameters
    ----------
    * `root`: root node of Tree.

    Returns
    ----------
    * [non_leaf_nodes, cand_inline_nodes, cand_inline_nodes_tree_depth].
    """
    nonleaf_nodes, cand_nodes, cand_nodes_tree_depth = [], [], []
    def DFS(node):
        if not node.is_leaf():
            nonleaf_nodes.append(node)
            if node.code_size <= 28 and node.callsites <= 5 and node != root:  # NOTE: use method inline rules in LibHunter (code size <= 28)
                cand_nodes.append(node)
                cand_nodes_tree_depth.append(node.depth)
        for child in node.children:
            child.parent = node
            DFS(child)

    DFS(root)
    return nonleaf_nodes, cand_nodes, cand_nodes_tree_depth

def remove_nodes_randomly(root:Tree, remove_ratio=(0.1, 0.2)):
    """ 
    Select some (low depth-) candidate inline nodes and remove them.
    
    Parameters
    ----------
    * `root`: Tree.
    * `remove_ratio`: [0.1, 0.2]

    Returns
    ----------
    * removed nodes location (depth).
    """
    _, cand_nodes, _ = collect_candidate_nodes(root)
    if root in cand_nodes:
        cand_nodes.remove(root)
    
    n = len(cand_nodes)
    if n > 0:
        k = random.randint(int(n * remove_ratio[0]), int(n * remove_ratio[1])) + 1 # make sure k > 0
        cand_nodes = random.sample(cand_nodes, k)
        cand_nid2depth = {i:cand_nodes[i].depth for i in range(k)}
        cand_nid2depth = sorted(cand_nid2depth.items(), key=lambda x:x[1])
        for id,_ in cand_nid2depth:
            node = cand_nodes[id]
            parent = node.parent
            if node in parent.children:
                idx = parent.children.index(node)
                parent.children.pop(idx)
                for child in reversed(node.children):
                    parent.children.insert(idx, child)
                    child.parent = parent
    # update each node fields (depth, nodes)
    update_tree_botton2up(root)


def replace_node_randomly(root:Tree, another:Tree):
    """ Random select a non-leaf node from a Tree and replace it with another Tree.
    
        Parameters
        ----------
          root: Tree.
          another: Tree.
          
        Returns
        ----------
          None. New Tree.
    """
    nonleaf_nodes, _, _ = collect_candidate_nodes(root)
    n = len(nonleaf_nodes)
    if n > 1:
        id = random.randint(2, n) - 1
        nonleaf_nodes[id].children.append(another)
        update_tree_botton2up(root)

def update_tree_botton2up(node:Tree):
    """ Update tree nodes depth and subtree nodes from bottom to up.
    
        Parameters
        ----------
          node: Tree Node.

        Returns
        ----------
          depth: current node depth.
    """
    if node.is_leaf():
        return 0
    else:
        depths = []
        total_children = 1
        for child in node.children:
            depth = update_tree_botton2up(child)
            depths.append(depth)
            total_children += child.nodes
        node.nodes = total_children
        node.depth = 1 + max(depths)
        return node.depth

def update_tree_top2down(node:Tree, depth:int):
    """
    Update tree nodes/depth from top to down.
    
    Parameters
    ----------
    * `node`: Tree Node. 
      
    Returns
    ----------
    * nodes count of Tree rooted with `node`.
    """
    node.depth = depth
    if node.is_leaf():
        return 1
    total_children = 1
    for child in node.children:
        nodenum = update_tree_top2down(child, depth + 1)
        total_children += nodenum
    node.nodes = total_children
    return total_children
