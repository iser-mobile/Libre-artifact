#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from typing import Dict, Set
from ORFTreeBaseCollector import ORFTreeBaseCollector
# from treelstm.model import TreeAggregator
from treelstm.omodel import ChildSumTreeLSTM
from treelstm.tree import Tree
import treelstm.config as config
from os.path import splitext, exists
from utils import DBUtil, NormUtil, md5_hex, get_libname_version
from os.path import basename
import glob
import json
import torch
import torch.nn.functional as F
import copy
import multiprocessing
from multiprocessing import Pool
from itertools import repeat
from collections import defaultdict, deque
import networkx as nx
import argparse


class LibORFTreeCollector(ORFTreeBaseCollector):
    def __init__(self, 
                dataset,
                dependencies_considered = False, 
                lib2deps_file = "/specify/related/ground/truth/file.json", 
                deps_base = "/specify/the/directory/of/dependency"): 
        """
        
        
        Parameters
        ----------
        * `dataset`: 'opensource' | 'closedsource' | 'fdroid1200' | 'orlis451' 
        * `dependencies_considered`: 

        Returns
        ----------
          
        """
        super().__init__(False, dependencies_considered)
        self.deps_base = deps_base
        self.lib_to_dependencies = defaultdict(list)
        if dependencies_considered:
            with open(lib2deps_file, "r") as f:
                gt_data = json.load(f)
                for app, libs in gt_data.items():
                    for lib in libs:
                        if dataset == 'opensource':
                            libname = f"{lib['groupId']}.{lib['artifactId']}-{lib['version']}" # open source
                        else:
                            libname = f"{lib['artifactId']}-{lib['version']}" # fdroid-dataset | orlis-451libs-dataset
                        if lib['dependency']:
                            self.lib_to_dependencies[libname] = lib['dependency']
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ChildSumTreeLSTM(config.HIDDEN_DIM, config.HIDDEN_DIM, self.vocab.size, self.device)
        # self.model = TreeAggregator(config.HIDDEN_DIM, config.HIDDEN_DIM, self.vocab.size, self.device)
        checkpoint = torch.load(config.MODEL_DIR, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()

    def build_trees(self, call_info:dict, dep_libs_call_info:dict, max_tree_nodes:int):
        """ 
        Build trees for a bunch of call info. First, select all entires.
        
        Parameters 
        ----------
        * `call_info`: a bunch of call info.
        * `dep_libs_call_info`: current lib dependencies call info.
        * `max_tree_nodes`: the maximum tree nodes to be considered. (heustric #1): remove too large tree, infer vector is time consuming. 

        Returns
        ----------
        * dict of {entry: Tree}.
        """
        entries = list()
        for caller_id, cinfo in call_info.items():
            if cinfo["is_public"] and cinfo["callee"] and not cinfo["is_constructor"]:
                entries.append(caller_id)
            
        if self.dependencies_considered:
            call_info.update(dep_libs_call_info)
        entries_c = copy.deepcopy(entries)
        subtrees  = defaultdict(Tree)
        build_fail = list()
        while entries:
            entry = entries[0]
            parent_stack = list()
            self.build_tree_for_entry(call_info, entry, entries, build_fail, subtrees, parent_stack, max_tree_nodes)
        return subtrees, entries_c

    def scan_4_reachable_set(self, call_info:dict, dep_libs_call_info: dict, entries: list):
        """
        Scan reachable set related to entries from call graph.
        
        Parameters
        ----------
        * `call_info`: library call information. 
        * `dep_libs_call_info`: dependency call information.
        * `entries`: selected entries. 
          
        Returns
        ----------
        * reachable set.
        * node2id: a mapping of node to id.
        * id2node: a mapping of id to node.
        """
        merged_call_info = {}
        merged_call_info.update(call_info)
        merged_call_info.update(dep_libs_call_info)
        node2id, edges = self.build_call_graph_metadata(merged_call_info)
        id2node = {id : node for node, id in node2id.items()}
        cg = nx.DiGraph()
        cg.add_edges_from(edges)

        reachable_set = set()
        S = {node2id[entry] for entry in entries if entry in node2id}
        for u in S:
            seen = {u}
            q = deque([u])
            while q:
                x = q.popleft()
                for v in cg.successors(x):
                    if v not in seen:
                        seen.add(v)
                        q.append(v)
                        if v in S:
                            reachable_set.add((u, v))
        return reachable_set, node2id, id2node

       
    def write_info_in_DB(self,
            embedding_model, 
            libv: str, 
            trees: Dict, 
            root_package: str, 
            reachable_set: Set, 
            id2node: Dict
        ):
        """ 
        Write all library information in DataBase.(Table `trees`, `libraries`, `versioned_libraries`)
        
        Parameters
        ----------
        * `embedding_model`:.
        * `libv`: library with version.
        * `trees`: {entry:Tree}.
        * `root_package`: root package.
        * `reachable_set`: reachable pairs set. 
        """
        # tree items have exist in DB, update involved version
        libname, version = get_libname_version(libv)
        fingerprint2treeid = DBUtil.get_fingerprint_2_treeid()
        entry2fingerprint, entry2treeid = {}, {}
        unseen, seen_fingerprints = set(), []
        for entry in trees.keys():
            fgp = md5_hex(libname + trees[entry].fingerprint)
            entry2fingerprint[entry] = fgp
            if fgp in fingerprint2treeid:  
                seen_fingerprints.append(fgp)
                entry2treeid[entry] = fingerprint2treeid[fgp]
            else:
                unseen.add(entry)
        DBUtil.update_version_by_fingerprint(seen_fingerprints, version)
        libid = DBUtil.insert_library_item(libname)
        last_treeid = DBUtil.get_last_treeid()

        metadata = []
        for i, entry in enumerate(unseen):
            treeid = last_treeid + i + 1
            entry2treeid[entry] = treeid
            id1 = entry.find("@")
            id2 = entry.find("@", id1+1)
            classname = entry[:id1]
            method = entry[id1+1:id2]
            descriptor = entry[id2+1:]
            fuzzy_descriptor = NormUtil.method_norm(entry)
            # embedding
            embed = trees[entry].h
            embed = F.normalize(embed, p=2, dim=1).squeeze(0).tolist()
            # embed = self.tree_embed(embedding_model, trees[entry])
            # embed = embed.squeeze(0).tolist()
            metadata.append([treeid, libid, trees[entry].depth, trees[entry].nodes, trees[entry].callsites, entry2fingerprint[entry], 
                             json.dumps([version]), DBUtil.insert_class(classname), method, descriptor, fuzzy_descriptor, json.dumps(embed)]) 
        DBUtil.batch_insert_trees_data(metadata)

        # reachable pairs selfdef_id -> table_item_row_id
        reachable_nset = set()
        for pair in reachable_set:
            snode, enode = id2node[pair[0]], id2node[pair[1]]
            if snode in entry2treeid and enode in entry2treeid:
                reachable_nset.add((entry2treeid[snode], entry2treeid[enode]))
        DBUtil.insert_versioned_library_item(libv, root_package, len(unseen) + len(seen_fingerprints), reachable_nset) 

    def get_dependencies_for_lib(self, library):
        """ Search all dependencies of a specified library. If A depends on B, and B depends on C and D, 
            this will return [B,C,D] when get dependencies for A.
        
            Parameters
            ----------
              library:

            Returns
            ----------
              dependencies [list].
        """
        dep_libs, analysis_queue = defaultdict(dict), [library]
        while analysis_queue:
            lib = analysis_queue.pop(0)
            if lib in self.lib_to_dependencies:
                for dep_lib in self.lib_to_dependencies[lib]:
                    group_id, artifact_id, version = dep_lib["groupId"], dep_lib["artifactId"], dep_lib["version"]
                    dep_libname = f"{group_id}.{artifact_id}-{version}"
                    analysis_queue.append(dep_libname)    # add to analysis queue
                    dep_libs[dep_libname] = dep_lib 
        return list(dep_libs.values())

        
def collect_lib_orftree_info(args):
    lib_dir, collector, lock = args
    libv = basename(lib_dir)[:-4]
    print("Analyze {}".format(libv))   
    
    call_info, root_package, annotation_classes = collector.extract_call_info(lib_dir)
    dep_libs_call_info = {}
    if collector.dependencies_considered:
        dep_libs = collector.lib_to_dependencies[libv]
        for dep_lib in dep_libs:
            dep_lib_dir = f"{collector.deps_base}/{dep_lib['groupId']}.{dep_lib['artifactId']}-{dep_lib['version']}.dex"
            if exists(dep_lib_dir):
                dep_lib_call_info, _, _ = collector.extract_call_info(dep_lib_dir)
                dep_libs_call_info.update(dep_lib_call_info)
    
    subtrees, entries_pub = collector.build_trees(call_info, dep_libs_call_info, config.MAX_TREE_NODES)
    reachable_set, _, id2node = collector.scan_4_reachable_set(call_info, dep_libs_call_info, list(subtrees.keys()))
    subtrees = collector.infer_vector(collector.model, subtrees, entries_pub, config.MIN_TREE_NODES)
    with lock:
        collector.write_info_in_DB(collector.model, libv, subtrees, root_package, reachable_set, id2node)
        if len(annotation_classes) > 0:
            DBUtil.insert_annotated_tpl_feature(libv, annotation_classes)
            if not DBUtil.versioned_library_exists(libv):
                DBUtil.insert_versioned_library_item(libv, root_package, 0, [])


def parse_arguments():
    parser = argparse.ArgumentParser(description='Constructing ORFTrees and embedding for all TPLs.')
    parser.add_argument('-ld', type=str, required=True, help='specify tpl repository directory.')
    parser.add_argument('-p',  type=int, required=False, default=10, help='specify the number of processes to use.')
    return parser.parse_args()


if __name__ == "__main__":
    # args = parse_arguments()
    # libs_repo = args.ld
    # proc_num  = args.p

    DBUtil.initialize()
    
    # libs_repo = "/media/xue/xdisk/TPLs-detection/Dataset/large-scale/TPLs-repo-30k/7k-part4/TPLs_dex"  
    # libs_repo = "/media/xue/xdisk/TPLs-detection/Dataset/opensource/TPLs_min4/TPLs_dex"  # 
    # libs_repo = "/media/xue/xdisk/TPLs-detection/Dataset/ATVHunter/obfuscated/TPLs_dex"
    # libs_repo = "/media/xue/xdisk/TPLs-detection/Dataset/closed-source/TPLs_dex"
    libs_repo = "/home/xue/AndroidAnalysis/gitwork/Libre/data/fine-tuning-libs"
    # libs_repo = "/home/xue/AndroidAnalysis/gitwork/Libre/data/all-libs"
    lib_dirs = glob.glob(f"{libs_repo}/*.dex")

    collector = LibORFTreeCollector(
        dataset='fdroid1200', 
        dependencies_considered=True, 
        lib2deps_file='./ground-truth/fdroid-120apps-gt-deps.json', 
        deps_base='./data/all-libs-dependencies') # fdroid

    # collector = LibORFTreeCollector(
    #     dataset='closedsource', 
    #     dependencies_considered=False) # closedsource
    
    # collector = LibORFTreeCollector(
    #     dataset='orlis451', 
    #     dependencies_considered=True, 
    #     lib2deps_file='./ground-truth/orlis-ground-truth-451libs.json', 
    #     deps_base='/media/xue/xdisk/TPLs-detection/Dataset/ATVHunter/obfuscated/TPLs_dex') # orlis451
    
    # collector = LibORFTreeCollector(
    #     dataset='opensource', 
    #     dependencies_considered=True, 
    #     lib2deps_file='./ground-truth/100apps-ground-truth_fixed4.json', 
    #     deps_base='/media/xue/xdisk/TPLs-detection/Dataset/opensource/TPLs_min4/dependencies_dex') # opensource

    pool = Pool(processes=10)
    lock = multiprocessing.Manager().Lock()  # file sync lock
    pool.map(collect_lib_orftree_info, zip(lib_dirs, repeat(collector), repeat(lock)))
    pool.close()
    pool.join() # wait all subprocesses complete.

# # Audit
# if __name__ == "__main__":
#     lib_dir = "/home/xue/AndroidAnalysis/gitwork/Libre/data/fine-tuning-libs/appcompat-1.2.0.dex"
#     entry = "Landroidx/appcompat/view/menu/ActionMenuItem;@setIcon@(I)Landroid/view/MenuItem;"
#     audit_file = "outputs/trees/audit6_from_lib.json"
#     collector = LibORFTreeCollector(
#         dataset='fdroid1200', 
#         dependencies_considered=True, 
#         lib2deps_file='./ground-truth/fdroid-120apps-gt-deps.json', 
#         deps_base='./data/all-libs-dependencies') # fdroid
#     call_info, root_package, annotation_classes = collector.extract_call_info(lib_dir)
#     subtrees, entries_pub = collector.build_trees(call_info, {}, config.MAX_TREE_NODES)
#     if entry in subtrees:
#         _tree_info = subtrees[entry].to_dict()
#         with open(audit_file, 'w') as f:
#             json.dump(_tree_info, f)
