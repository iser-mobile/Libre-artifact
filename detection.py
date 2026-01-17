#!/usr/bin/env python3
# -*- coding: utf-8 -*-


from typing import Tuple
import torch.nn.functional as F
from AppORFTreeCollector import AppORFTreeCollector
from utils import DBUtil, NormUtil, is_meaningful_token, get_libname_version, make_sure_path_exists
from logger import LOGGER
from os.path import basename, join
from collections import defaultdict, deque
import treelstm.config as config
import faiss
import numpy as np
import time
import glob
import json
import re
import argparse
import networkx as nx


def tree_pair_checking(libT: Tuple[str, str, str], appT: Tuple[str, str, str], fat_packages:dict):
    """ 
    Check if an app tree originates from a given lib tree, return STATUS CODE. `clazz_lib` is assumed unobfuscated. 
    
    Parameters
    ----------
    * `libT`: Tuple.
    * `appT`: Tuple.
    * `fat_packages`:Dict, im-pack/en-pack extracted from the APP. 
        
    Returns
    ----------
    * `STATUS_CODE`. 
      0: fuzzy signatures are different or unobfuscated funcname differ.
      1: classnames are identical.
      2: im/en-pack matched.
      3. share common package prefix.
      4: un-determined 
    """
    (clazz_lib, fname_lib, ffsig_lib) = libT
    (clazz_app, fname_app, ffsig_app) = appT
    if ffsig_app != ffsig_lib:
        return 0
    if is_meaningful_token(fname_app) and fname_app != fname_lib:
        return 0
    clazzapp_pack = {"immediate-package" : "none", "enclosing-package" : "none"}
    if clazz_app == clazz_lib:
        return 1    # identical
    clazzapp_tokens = clazz_app[:-1].split("/")
    clazzlib_tokens = clazz_lib[:-1].split("/")
    clazzapp_tokens_num = len(clazzapp_tokens)
    clazzlib_tokens_num = len(clazzlib_tokens)
    clazzapp_pack["immediate-package"] = "/".join(clazzapp_tokens[:-1])
    if clazzapp_tokens_num >= 2:
        clazzapp_pack["enclosing-package"] = "/".join(clazzapp_tokens[:-2])
    if app_class_in_fat_packages(clazzapp_pack, fat_packages):
        return 2    # im/en-pack matched
    clazzapp_last_meaningful_id = -1
    for i in range(clazzapp_tokens_num): # greedy search
        if is_meaningful_token(clazzapp_tokens[i]):
            clazzapp_last_meaningful_id = i
        else:
            break
    id = min(clazzapp_last_meaningful_id, clazzlib_tokens_num)
    if id != -1:
        has_same_pkg_layers = clazzapp_tokens_num == clazzlib_tokens_num
        if all(a == b for a,b in zip(clazzapp_tokens[:id+1], clazzlib_tokens[:id+1])) and has_same_pkg_layers:
            return 3
        else:
            return 0
    else:
        return 4 # un-determined.   


def app_class_in_fat_packages(clazzapp_pack, fat_packages:list):
    """ Check if an app class is in fat packages. 
    
        Parameters
        ----------
          clazzapp_pack. 
          fat_packages. potential repack/flatten target by app analytics. 

        Returns
        ----------
          bool. True/False. True if app class in fat packages, otherwize False.
    """
    return clazzapp_pack["immediate-package"] == fat_packages["immediate-package"] or \
           clazzapp_pack["enclosing-package"] == fat_packages["enclosing-package"] or \
           clazzapp_pack["immediate-package"].startswith(fat_packages["app-root-package"])      


def check_reachability_consistency_optimal(app_cg: nx.DiGraph, libv_reachability: list, matched_pairs: list):
    """ 
    Reachability consistency checking.
    
    Parameters
    ----------
    * `app_cg` : application call graph.
    * `lib_cg` : library reachability (prestore in DB). 
    * `matched_pairs`: list of <lib_api, app_api>  

    Returns
    ----------
    * reachable edges.
    """
    lib_treeid2id = {p[0] : i for i,p in enumerate(matched_pairs)}
    app_node2id   = {p[1] : i for i,p in enumerate(matched_pairs)}

    Slib, lib_pairs = set(lib_treeid2id.keys()), set()
    for (sid, eid) in libv_reachability:
        if sid in Slib and eid in Slib:
            lib_pairs.add((lib_treeid2id[sid], lib_treeid2id[eid]))
    if len(lib_pairs) == 0:
        return []

    Sapp, app_pairs = set(app_node2id.keys()), set()
    for u in Sapp:
        seen = {u}
        q = deque([u])
        while q:
            x = q.popleft()
            for y in app_cg.successors(x):
                if y not in seen:
                    seen.add(y)
                    q.append(y)
                    if y in Sapp:
                        app_pairs.add((app_node2id[u], app_node2id[y]))
    reachable = list(app_pairs & lib_pairs)
    reachable = [] if len(reachable) == 1 else reachable
    return reachable


def detect_annotated_tpl(app_annotation_classes:set, annotated_tpls_feature:dict):
    app_lib_match_sim = defaultdict(list)
    report_libs = []
    for tpl in annotated_tpls_feature.keys():
        libname, version = get_libname_version(tpl)
        jaccard_sim = len(app_annotation_classes & annotated_tpls_feature[tpl]) / len(annotated_tpls_feature[tpl])
        if jaccard_sim > 0:
            app_lib_match_sim[libname].append((version, jaccard_sim))
    for libname, v_sim_list in app_lib_match_sim.items():
        v_sim_descend = sorted(v_sim_list, key=lambda x:x[1], reverse=True)
        max_sim = v_sim_descend[0][1]
        detect_lib = {"name":libname, "version":[v_sim_descend[0][0]]}
        count = len(v_sim_descend)
        if count > 1:
            for i in range(1, count):
                if v_sim_descend[i][1] == max_sim:
                    detect_lib["version"] = [v_sim_descend[i][0]]
                else:
                    break
        report_libs.append(detect_lib)
    return report_libs


def two_stages_checking(args, mode= "Libre"):
    """ Conduct two stages checking and arrange detection result in library-level.   
    
        Parameters
        ----------
            args:
            mode: Libre / Libre- / Libre--

        Returns
        ----------
          libraries.
    """
    app_collector, entries, data, app_node2id, app_cg, D, I, k, metadata, annotated_tpls_feature, app_annotation_classes = args
    if mode == "Libre":
        tree_level_checking, library_checking = True, True
    elif mode == "Libre-":
        tree_level_checking, library_checking = True, False
    else:
        tree_level_checking, library_checking = False, False

    tpl_result = defaultdict(dict)
    for i, entry in enumerate(entries):
        id1 = entry.find("@")
        id2 = entry.find("@", id1+1)
        classname_app = entry[:id1]
        funcname_app  = entry[id1+1:id2]
        ffsig_app = NormUtil.method_norm(entry)
        for j in range(k):
            if D[i][j] < config.TREE_EMBEDDING_SIM_THRESHOLD:   # NOTE:break for efficiency
                break
            else:
                sim, id = float(D[i][j]), I[i][j]
                entry_from_lib_s = f"{metadata['id2class'][metadata['classids'][id]]}@{metadata['methods'][id]}@{metadata['descriptors'][id]}"  # BUG: func_fuzzy_sigs[id]
                LOGGER.info("[Q] [depth:{} nodes:{}] {}".format(data[entry].depth, data[entry].nodes, entry))
                LOGGER.info("[M{}][sim:{:.4f}] [depth:{} nodes:{}] {}".format(j+1, sim, metadata['tree_depth'][id], metadata['tree_nodes'][id], entry_from_lib_s))
                # Tree-level Checking
                if tree_level_checking:
                    libT = (metadata['id2class'][metadata['classids'][id]], metadata['methods'][id], metadata['fuzzy_descriptors'][id])  # (class,fname,desp)
                    appT = (classname_app, funcname_app, ffsig_app)
                    if metadata['id2class'][metadata['classids'][id]].startswith('Lcom/nineoldandroids'):
                        print("pause")
                    pair_checking_statuscode = tree_pair_checking(libT, appT, app_collector.fat_packages)
                    condition = pair_checking_statuscode in [1, 2, 3, 4]    
                else:
                    pair_checking_statuscode = -1
                    condition = True
                if condition:                 
                    libname = metadata['id2lib'][metadata['libids'][id]]
                    involved_vers = metadata['involved_versions'][id]
                    if libname not in tpl_result:
                        tpl_result[libname] = defaultdict(dict)
                    for ver in involved_vers:
                        if ver not in tpl_result[libname]:
                            tpl_result[libname][ver] = defaultdict(list)
                        tpl_result[libname][ver][entry_from_lib_s].append({
                            "method(app)" : entry,
                            "vector_similarity": round(sim, 4),
                            "depth" : f"{metadata['tree_depth'][id]}/{data[entry].depth}",
                            "nodes" : f"{metadata['tree_nodes'][id]}/{data[entry].nodes}",
                            "meaningful_package" : 1 if pair_checking_statuscode in [1, 3] else 0,
                            "matched_treeid": metadata['treeids'][id] 
                        })   
    detect_libs = defaultdict(dict)
    for libname, vers_data in tpl_result.items():
        vers_data = dict(sorted(vers_data.items(), key= lambda x:len(x[1]), reverse=True))
        for version, match_items in vers_data.items():
            libv = f"{libname}-{version}" # open source | orlis | DS1
            # libv = f"{libname}_{version}" # closed source
            hits = len(match_items)
            if libv not in metadata['libv_reachability']:
                continue
            
            # Library-level Checking
            if library_checking:
                start = time.time()
                keep_pack_classes = sum([item[0]["meaningful_package"] for item in match_items.values()])
                retain = False  
                if keep_pack_classes: # classname should be the same when only one pair is matched.
                    retain = True
                    reason = "one or more classes prefixes are kept."
                elif hits <= config.LIBRARY_CHECKING_MATCHED_PAIRS or hits <= 0.1 * metadata['libv_treenum'].get(libv, 0):
                    if libname in detect_libs:
                        retain = True
                        reason = "library with another version has been checked."
                    else:
                        libv_reachable_set = metadata['libv_reachability'][libv]
                        lib_app_id_mapping = []
                        for lib_entry, cand_app_entries in match_items.items():
                            lib_app_id_mapping.append((cand_app_entries[0]['matched_treeid'], app_node2id[cand_app_entries[0]['method(app)']]))
                        reachable_edges = check_reachability_consistency_optimal(app_cg, libv_reachable_set, lib_app_id_mapping)
                        if len(reachable_edges):
                            retain = True
                            reason = "reachable path:" + str(reachable_edges)
                else:
                    retain = True
                    reason = "more than 20 hits."
                end = time.time()
                if retain:
                    detect_libs[libname][version] = {
                        "hits":hits, 
                        "match_pairs": match_items, 
                        "keep_reason": reason,
                        "library_checking_time": round(end-start, 4)
                    } 
            else: 
                detect_libs[libname][version] = {
                    "hits":hits, 
                    "match_pairs": match_items, 
                    # "keep_reason": "skip library checking." 
                }

    libraries, detect_libs_namelist = [], []
    for libname, ver_with_hits in detect_libs.items():
        # keep versions with max hits
        res_vers = list(ver_with_hits.keys())
        cand_vers, max_hits, detail = [res_vers[0]], ver_with_hits[res_vers[0]]["hits"], {res_vers[0]: ver_with_hits[res_vers[0]]}
        for ver in res_vers[1:]:
            if ver_with_hits[ver]["hits"] == max_hits:
                cand_vers.append(ver)
                detail[ver] = ver_with_hits[ver]
            else:
                break
        lib = {
            "name": libname, 
            "version": cand_vers,
            "detail": detail
        }
        libraries.append(lib)
        detect_libs_namelist.append(libname)

    # append annotation detection result.
    reported_annotated_tpls = detect_annotated_tpl(app_annotation_classes, annotated_tpls_feature)  
    for annotated_tpl in reported_annotated_tpls:
        if annotated_tpl["name"] not in detect_libs_namelist:
            libraries.append(annotated_tpl)
    return libraries


def tpl_detection(args):
    app_dir, index, metadata, annotated_tpls_feature, output_dir = args
    app_name = basename(app_dir)[:-4]
    LOGGER.info("Analyze {} ..".format(app_name))

    app_collector = AppORFTreeCollector()
    embed_array, entries = [], []
    t1 = time.time()
    call_info, app_annotation_classes = app_collector.extract_call_info(app_dir)
    node2id, edges = app_collector.build_call_graph_metadata(call_info)
    app_cg = nx.DiGraph()
    app_cg.add_edges_from(edges)

    subtrees, entries_pub = app_collector.build_trees(call_info, config.MAX_TREE_NODES)
    t2 = time.time()
    Tconstruction = t2 - t1
    LOGGER.info("Construct ORFtrees ..{:.3f}s".format(Tconstruction))
    subtrees = app_collector.infer_vector(app_collector.model, subtrees, entries_pub, config.MIN_TREE_NODES)
    t3 = time.time()
    Tembedding = t3 - t2
    LOGGER.info("Embedding for ORFTrees ..{:.3f}s".format(Tembedding))
    for entry in subtrees.keys():
        embed = subtrees[entry].h
        embed = F.normalize(embed, p=2, dim=1) 
        # embed = app_collector.tree_embed(app_collector.model, subtrees[entry])
        embed_array.append(embed.squeeze(0).numpy())
        entries.append(entry)
    query = np.array(embed_array)
    k = 1
    D, I = index.search(query, k)
    t4 = time.time()
    Tmatching = t4 - t3

    args = app_collector, entries, subtrees, node2id, app_cg, D, I, k, metadata, annotated_tpls_feature, app_annotation_classes 
    
    # "Libre", "Libre-", "Libre--":
    modes = ["Libre--", "Libre-", "Libre"]
    for mode in modes:
        t5 = time.time()
        libraries = two_stages_checking(args, mode)
        Tchecking = time.time() - t5
        result = {  
                    "appname":app_name, 
                    "libraries": libraries, 
                    "time(in seconds)": {
                        "total"                 : round(Tconstruction + Tembedding + Tmatching + Tchecking, 3),
                        "ORFTree Construction"  : round(Tconstruction, 3),
                        "embedding"             : round(Tembedding, 3),
                        "checking"              : round(Tmatching + Tchecking, 3)
                        }
                }

        output_dir = f"./outputs/performance-on-DS4-IST/{mode}" 
        make_sure_path_exists(output_dir)
        with open(join(output_dir, f"{app_name}.json"), "w") as f:
            json.dump(result, f)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Libre (TPL Detection by Obfuscation-Resistant Freture Tree Matching)')
    parser.add_argument('-repo', type=str, required=False, help='specify tpl repo')
    parser.add_argument('-o',  type=str, required=True, help='output')
    return parser.parse_args()
    

if __name__ == "__main__":
    # args = parse_arguments()
    
    # config.TPL_DB_DIR = f"/home/xue/AndroidAnalysis/gitwork/tpld-embedding/function_calling_tree/embeddings/{args.repo}"
    # output_dir = args.o
    output_dir = ""
    # app_repo = "/home/xue/AndroidAnalysis/gitwork/tpld-embedding/function_calling_tree/data/app"
    # app_dirs = sorted(glob.glob(f"{app_repo}/*.apk"))

    app_repo = [
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/proguard-basic-obf",           # R8D
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/proguard-flatten",             # R8F
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/proguard-repackage",           # R8R
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/dasho-flatten",                # DOF
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/dasho-repackage",              # DOR
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/allatori-strong-repackage",    # ALS
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/allatori-weak-repackage",      # ALW
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/obfuscapk",                    # OBK
        # "/media/xue/xdisk/TPLs-detection/Dataset/opensource/Apps/without-obfuscation",          # ORIGINAL
        "/media/xue/xdisk/TPLs-detection/Dataset/ATVHunter/obfuscated/apps/obfuscate_each/all", # 88x4 origin
        # "/media/xue/xdisk/TPLs-detection/Dataset/closed-source/Apps",                           # closedsource
        # "/media/xue/xdisk/TPLs-detection/Dataset/large-scale/20apps_googleplay",                # 20apps_googleplay
        # "/media/xue/xdisk/TPLs-detection/Dataset/build-success/fine-tuning-apps/20x4"           #dcr_noRnm
        # "/home/xue/AndroidAnalysis/gitwork/Libre/data/app"
    ]
    app_dirs = []
    for repo in app_repo:
        app_dirs += sorted(glob.glob(f"{repo}/*.apk")) 

    loading_start = time.time()
    metadata = DBUtil.load_trees_meta_from_TPLs_DB(config.MIN_TREE_NODES)
    annotated_tpls_feature = DBUtil.load_annotated_tpls_feature_from_DB()
    LOGGER.info(f"Loading TPL repository database .. {(time.time() - loading_start):.2f}s")
    
    # use faiss to create index
    dim = config.HIDDEN_DIM
    index = faiss.IndexFlatIP(dim)
    index.add(metadata['embeddings'])

    for app_dir in app_dirs:
        args = app_dir, index, metadata, annotated_tpls_feature, output_dir
        tpl_detection(args)
