import sqlite3
import json
from typing import List, Set
import numpy as np
import re
import os
from os.path import exists, splitext, join
from collections import defaultdict
import hashlib
import threading
from contextlib import contextmanager
import treelstm.config as config
import shutil


def tokenize(name: str):
    """ Tokenize `name` to meaningful words.

        Parameters
        ----------
            name(str).

        Returns
        ----------
            List[str]
    """
    # 0. split by '-'(first), '_', , '/','$' for classname
    name = re.sub(r'[-_/\$]', ' ', name)

    tokens = []
    # 1. CamelCase，保留缩写
    #   - (?<=[a-z])(?=[A-Z])       aB → a B
    #   - (?<=[A-Z])(?=[A-Z][a-z])  UAa → U Aa
    name = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', name)
    name = re.sub(r'(?<=[A-Z])(?=[A-Z][a-z])', ' ', name)
    tokens.extend(name.split())

    # 2. split by whitespace, then filter single letter and digits. 
    tokens = [t.lower() for t in tokens if len(t) > 1 and not re.fullmatch(r'\d+', t)]
    return tokens

def is_meaningful_token(token: str):
    """ Check if a token is meaningful or obfuscated (re).
    
        Parameters
        ----------
          token (str).
          
        Returns
        ----------
          bool. True/False
    """
    if token in NormUtil.MEANINGFUL_TOKES:
        return True
    pieces = tokenize(token)
    is_meaningful = False
    for t in pieces:
        if token in NormUtil.MEANINGFUL_TOKES:
            is_meaningful = True
            break
    return is_meaningful

def get_libname_version(filename, domain="opensource"):
    """ Split libname and version from a given filename.
    
        Parameters
        ----------
          filename. i.e., gson-2.8.0.jar, gson_2.8.0.jar 
          domain: opensource/closedsource
          
        Returns
        ----------
          (name, version).
    """
    libname, version = filename, None
    ext = splitext(filename)[-1]
    if ext in [".txt", ".aar", ".jar", ".dex"]:
        filename = filename[:-4]
    elif ext ==".json":
        filename = filename[:-5]
    if domain == "closedsource":
        idx = filename.find("_")
        libname = filename[0 : idx]
        version = filename[idx+1 : ]
    else:
        match = re.search(r"[-_]\d+(\.\d+)*", filename)
        # match = re.search(r"_\d+(\.\d+)*", filename)
        if match:
            idx = match.start()
            libname = filename[0 : idx]
            version = filename[idx+1 : ]
    return libname, version

def md5_hex(s:str):
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def make_sure_path_exists(path):
    """ Make sure the path exist. If not, create it.
    
        Parameters
        ----------
          path: str. 
    
        Returns
        ----------
          None
    """
    if not exists(path):
        os.makedirs(path)

class NormUtil:
    """ Method Normalization Utility.
    """
    ANDROID_FRAMEWORK_TYPES = []
    ANDROID_FRAMEWORK_CLASS2API = defaultdict(list)
    PRIMITIVE_DATA_TYPES = ["V", "Z", "I", "S", "J", "F", "D", "C", "[Z", "[I", "[S", "[J", "[F", "[D", "[C", "[B"]
    
    android_fmk_dir = "ground-truth/framework31_classes.txt"
    with open(android_fmk_dir, 'r') as f:
        clazz, apis = None, []
        for line in f.readlines():
            if ":" not in line:
                if clazz and apis:
                    ANDROID_FRAMEWORK_CLASS2API[clazz] = apis
                apis = []
                clazz = line.strip("\n") + ";"
                ANDROID_FRAMEWORK_TYPES.append(clazz)
            else:
                # public:getNetworkId:()I
                apis.append(line.split(":")[1])
    KEEP_TYPES = ANDROID_FRAMEWORK_TYPES + PRIMITIVE_DATA_TYPES

    meaningful_tokens_file = "ground-truth/meaningful_tokens.json"
    with open(meaningful_tokens_file, "r") as f:
        data = json.load(f)
        MEANINGFUL_TOKES = set(data.keys())

    @staticmethod    
    def method_norm(sig:str):
        norm_sig = ""
        id_sep1 = sig.find("@")
        if id_sep1 < 0:
            return sig
        id_sep2 = sig.find("@", id_sep1 + 1)
        # mname = sig[id_sep1+1 : id_sep2]
        # if mname in ["<init>", "<clinit>"]: # consider <init> alone  
        #     norm_sig += mname
        descripter = sig[id_sep2+1:]
        if ":" in descripter:   # Android Framework method
            return descripter 
        id = descripter.find(")")
        if id < 0:
            print("Wrong Signature Format.")
            print(sig)
            return None
        elif id == 1:
            params = []
        else:   
            params = descripter[1:id].split(" ")
        nparams = []
        rtn_type = descripter[id+1:]
        for param in params:
            if param in NormUtil.KEEP_TYPES:
                nparams.append(param)
            else:
                nparams.append("X;")
        if rtn_type in NormUtil.KEEP_TYPES:
            n_rtn_type = rtn_type 
        else:
            n_rtn_type = "X;"
        norm_sig += "(" + ",".join(nparams) + ")" + n_rtn_type
        return norm_sig

    @staticmethod
    def methods_norm(methods:list):
        norm_methods = [NormUtil.method_norm(m) for m in methods]
        return norm_methods

    @staticmethod
    def is_android_api(classname):
        return classname in NormUtil.ANDROID_FRAMEWORK_TYPES


class DBUtil:
    # connect SQLite DB
    # If not exist, create at current directory.
    _thread_local = threading.local()
    _db_path = config.TPL_DB_DIR
    _initialized = False

    # ------------------------------------------------------------
    # 1. Get a thread-local connection
    # ------------------------------------------------------------
    @staticmethod
    def _get_connection():
        """
        Return a thread-local SQLite connection.
        """
        conn = getattr(DBUtil._thread_local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(DBUtil._db_path)
            # conn.execute("PRAGMA foreign_keys = ON")
            DBUtil._thread_local.conn = conn
        return conn

    # ------------------------------------------------------------
    # 2. Context manager for cursor + automatic commit/rollback
    # ------------------------------------------------------------
    @staticmethod
    @contextmanager
    def get_conn():
        """
        Usage:
            with DBUtil.get_conn() as (cursor, conn):
                cursor.execute(...)
        """
        conn = DBUtil._get_connection()
        cursor = conn.cursor()
        try:
            yield cursor, conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            cursor.close()
    
    # ------------------------------------------------------------
    # 3. Initialize tables (run only once)
    # ------------------------------------------------------------
    @staticmethod
    def initialize():
        if DBUtil._initialized:
            return
        with DBUtil.get_conn() as (cursor, _):
            cursor.execute('''CREATE TABLE IF NOT EXISTS trees 
                            (tree_id            integer PRIMARY KEY AUTOINCREMENT, 
                            lib_id              integer, 
                            tree_depth          integer, 
                            tree_nodes          integer,
                            callsites           integer,
                            fingerprint         text,
                            involved_versions   text, 
                            class_id            integer,
                            method              text,
                            descriptor          text,
                            fuzzy_descriptor    text, 
                            embedding           text,
                            FOREIGN KEY (lib_id)   REFERENCES libraries(lib_id),
                            FOREIGN KEY (class_id) REFERENCES classes(class_id)) ''')

            cursor.execute('''CREATE INDEX IF NOT EXISTS idx_fingerprint ON trees(fingerprint)
                            ''') # NOTE: VERY IMPORTANT FOR LARGE-SCALE TPL SET.

            cursor.execute('''CREATE TABLE IF NOT EXISTS versioned_libraries 
                            (libv_id            integer PRIMARY KEY AUTOINCREMENT, 
                            lib_with_version    text, 
                            root_package        text, 
                            trees               integer, 
                            reachable_set       text) ''')

            cursor.execute('''CREATE TABLE IF NOT EXISTS libraries 
                            (lib_id             integer PRIMARY KEY AUTOINCREMENT,  
                            lib_name            text)''')

            cursor.execute('''CREATE TABLE IF NOT EXISTS classes 
                            (class_id           integer PRIMARY KEY AUTOINCREMENT, 
                            classname           text) ''')  

            cursor.execute('''CREATE TABLE IF NOT EXISTS annotated_features 
                            (id                 integer PRIMARY KEY AUTOINCREMENT, 
                            lib_with_version    text, 
                            annotated_classes   text)''')
        DBUtil._initialized = True
    
    @staticmethod
    def batch_insert_trees_data(data: list):
        """ 
        Use transcation to insert a batch of trees data once time.
        
        Parameters
        ----------
        * `data`. list. 
        [(tree_id, lib_id, tree_depth, tree_nodes, callsites, fingerprint, involved_versions, class_id, method, descriptor, fuzzy_descriptor, embedding)] 
        """
        if not data:
            return
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("BEGIN TRANSACTION")
            insert_stmt = 'INSERT INTO trees (tree_id, lib_id, tree_depth, tree_nodes, callsites, fingerprint, involved_versions, \
                        class_id, method, descriptor, fuzzy_descriptor, embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)'
            cursor.executemany(insert_stmt, data)


    @staticmethod
    def insert_versioned_library_item(libv:str, root_package:str, trees:int, reachable_set: set):
        """ 
        Insert item into table `versioned_libraries`.
        
        Parameters
        ----------
        * `libv`: library with version.
        * `root_package`: root package of the TPL, If not exist, keep empyt.
        * `trees`: total trees number of the TPL. 
        * `reachable_set: reachable set.
            
        Returns
        ----------
        * New added item ID.
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute(
                "INSERT INTO versioned_libraries (lib_with_version, root_package, trees, reachable_set) VALUES (?, ?, ?, ?)", 
                (libv, root_package, trees, json.dumps(list(reachable_set)))
            )
            libvid = cursor.lastrowid
            return libvid

    @staticmethod
    def insert_library_item(libname: str):
        """ 
        Insert a library item into table `libraries`.
        
        Parameters
        ----------
        * `lib_name`: library name without version.
            
        Returns
        ----------
        * If library has exist, return libid. Otherwize, return the last rowid.
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT lib_id FROM libraries WHERE lib_name=?", (libname,))
            row = cursor.fetchone()
            if row:
                return row[0]
            
            cursor.execute("INSERT INTO libraries (lib_name) VALUES (?)", (libname,))
            libid = cursor.lastrowid
            return libid
    
    @staticmethod
    def insert_class(classname: str):
        """ 
        Insert a classname into table `classes`. If the class has been added in table, return its id.
        
        Parameters
        ----------
        * `classname`: class to be added.
            
        Returns
        ----------
        * New added class ID.
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT class_id FROM classes WHERE classname=?", (classname, ))
            row = cursor.fetchone()
            if row:  # has exist
                return row[0]
        
            cursor.execute("INSERT INTO classes (classname) VALUES (?)", (classname, ))
            classid = cursor.lastrowid
            return classid

    @staticmethod
    def insert_annotated_tpl_feature(libv: str, annotated_classes: set):
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute(
                "INSERT INTO annotated_features (lib_with_version, annotated_classes) VALUES (?, ?)", 
                (libv, json.dumps(list(annotated_classes)))
            )

    @staticmethod
    def load_trees_meta_from_TPLs_DB(min_tree_nodes):
        """ 
        Load all tree metadata in TPLs database.
        
        Parameters
        ----------
        * `min_tree_nodes`:

        Returns
        ----------
        * Metadata in database (dict). Contain keys (treeids, libids, tree_depth, tree_nodes, involved_versions, classids, methods, descriptors, fuzzy_descriptors, embeddings, id2lib, id2class, libv_reachability)
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute(
                "SELECT tree_id, lib_id, tree_depth, tree_nodes, involved_versions, class_id, method, descriptor, fuzzy_descriptor, embedding FROM trees WHERE tree_nodes >= ?", 
                (min_tree_nodes,)
            )
            rows = cursor.fetchall()
            treeids, libids, tree_depth, tree_nodes, involved_versions, classids, methods, descriptors, fuzzy_descriptors, embeddings = [], [], [], [], [], [], [], [], [], []
            for row in rows:
                treeid, libid, depth, nodes, vers, cid, fname, fsig, ffsig, embed = row
                treeids.append(treeid)
                libids.append(libid)
                tree_depth.append(depth)
                tree_nodes.append(nodes)
                involved_versions.append(json.loads(vers))
                classids.append(cid)
                methods.append(fname)
                descriptors.append(fsig)
                fuzzy_descriptors.append(ffsig)
                embeddings.append(json.loads(embed))

            cursor.execute("SELECT lib_id, lib_name FROM libraries")
            rows = cursor.fetchall()
            id2lib = {row[0]:row[1] for row in rows}

            libv_treenum, libv_reachability = {}, {}
            cursor.execute("SELECT lib_with_version, trees, reachable_set FROM versioned_libraries")
            rows = cursor.fetchall()
            for row in rows:
                libv_treenum[row[0]] = row[1]
                libv_reachability[row[0]] = json.loads(row[2])

            cursor.execute("SELECT class_id, classname FROM classes")
            rows = cursor.fetchall()
            id2class = {row[0]:row[1] for row in rows}

            db_data = {
                "treeids": treeids,
                "libids": libids,
                "tree_depth": tree_depth,
                "tree_nodes": tree_nodes,
                "involved_versions": involved_versions,
                "classids": classids,
                "methods": methods,
                "descriptors": descriptors,
                "fuzzy_descriptors": fuzzy_descriptors,
                "embeddings": np.array(embeddings),
                "id2lib": id2lib,
                "id2class": id2class,
                "libv_treenum": libv_treenum,  
                "libv_reachability": libv_reachability
            }
            return db_data

    @staticmethod
    def get_fingerprint_2_treeid():
        """
        Get fingerprint2treeid in current DB. 
          
        Returns
        ----------
        * {fingerprint : treeid}
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT tree_id, fingerprint FROM trees")
            rows = cursor.fetchall()
            fingerprint2treeid = {}
            for row in rows:
                fingerprint2treeid[row[1]] = row[0]
            return fingerprint2treeid

    @staticmethod
    def get_last_treeid():
        """
        Get last treeid from table `trees`.
          
        Returns
        ----------
        * tree_id.
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT MAX(tree_id) FROM trees")
            row = cursor.fetchone()
            return row[0] if row[0] is not None else -1
        
    @staticmethod
    def load_annotated_tpls_feature_from_DB():
        """ 
        Load annotated tpl features from DB.
        
        Returns
        ----------
        * dict {libv: annotated classes set}
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT lib_with_version, annotated_classes FROM annotated_features")
            rows = cursor.fetchall()
            annotated_features = defaultdict(set)
            for libv, classes in rows:
                annotated_features[libv] = set(json.loads(classes))
            return annotated_features

    @staticmethod
    def versioned_library_exists(libv):
        """ 
        Check if a versioned library has exists in table `versioned_libraries`.
        
        Parameters
        ----------
        * libv: the versioned library.
        
        Returns
        ----------
        * bool.  
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT 1 FROM versioned_libraries WHERE lib_with_version=?", (libv,))
            row = cursor.fetchone()
            return row[0] is not None

    @staticmethod
    def update_version_by_fingerprint(fingerprints, version):
        """
        The tree item has exist, update its involved version by fingerprint.
        
        Parameters
        ----------
        * `fingerprints`: a batch of fingerprints.
        * `version`: version to add. 
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("BEGIN")
            update_stmt = "UPDATE trees SET involved_versions=? WHERE fingerprint=?"
            for fgp in fingerprints:
                cursor.execute("SELECT involved_versions FROM trees WHERE fingerprint=?", (fgp,))
                row = cursor.fetchone()
                if not row:
                    continue
                vers = list(set(json.loads(row[0])) | {version})
                cursor.execute(update_stmt, (json.dumps(vers), fgp))

    @staticmethod
    def get_all_versioned_libs():
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("SELECT lib_with_version FROM versioned_libraries")
            rows = cursor.fetchall()
            libvs = [row[0] for row in rows]
            return libvs

    @staticmethod
    def find_trees_by_tpl(tpl):
        """ Dump tree data of specified tpl.
        
            Parameters
            ----------
              tpl: str.

            Returns
            ----------
              dict. {entry : {tree_depth:, tree_nodes:, embedding: np.array}, }
        """
        with DBUtil.get_conn() as (cursor, conn):
            cursor.execute("""
                SELECT c.classname, t.tree_nodes, t.tree_depth, t.method, t.fuzzy_descriptor, t.embedding
                FROM trees t
                JOIN classes c ON c.class_id = t.class_id
                JOIN libraries l ON  l.lib_id = t.lib_id
                WHERE l.lib_name = ?
                ORDER BY l.lib_id, c.class_id """, (tpl, ))

            rows = cursor.fetchall()
            result = defaultdict(dict)
            for cname, nodes, depth, mname, fsig, embed in rows:
                entry = f"{cname}@{mname}@{fsig}"
                tree_info = {}
                tree_info["tree_depth"] = depth
                tree_info["tree_nodes"] = nodes
                tree_info["embedding"] = np.array(json.loads(embed))
                result[entry] = tree_info
            return result

    @staticmethod
    def close():
        """Close thread-local connection manually if needed."""
        conn = getattr(DBUtil._thread_local, "conn", None)
        if conn:
            conn.close()
            DBUtil._thread_local.conn = None

if __name__ == "__main__":
    libs_repo = "/media/xue/xdisk/TPLs-detection/Dataset/large-scale/TPLs-repo-30k/7k-part4/TPLs_dex"
    libs_new = "/media/xue/xdisk/TPLs-detection/Dataset/large-scale/TPLs-repo-30k/7k-part4/other"

    libs = set([lib[:-4] for lib in os.listdir(libs_repo)])
    libs_haved = set(DBUtil.get_all_versioned_libs())

    libs_rest = libs - libs_haved
    for lib in libs_rest:
        src = f"{libs_repo}/{lib}.dex"
        dst = f"{libs_new}/{lib}.dex"
        shutil.copyfile(src, dst)
