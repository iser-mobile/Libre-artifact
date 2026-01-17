""" 
    Convert TPL(.aar .jar) to DEX format. 
    Androguard only support .apk and .dex format.
"""
import os
import shutil
import subprocess
from os.path import splitext, dirname, basename, join, exists
import zipfile
import shutil
import multiprocessing
from multiprocessing import Pool
from itertools import repeat
import argparse

class Jar2Dex:
    def __init__(self) -> None:
        self.android_d8_path = "/opt/android-sdk/build-tools/30.0.3/d8"  # d8 path in ANDROID SDK on YOUR machine.
        # ./d8 --min-api 21 --output folder jar-path
        pass

    def convert(self, ipath, outdir=None):
        """ Convert jar to dex.

            :param ipath: path of .jar file.
            :param outdir: directory of output .dex file.(default: jar file folder)
            :return: execute status(True/False)
        """
        ext = splitext(ipath)[-1]
        if ext != ".jar" or not exists(ipath):
            return False
        libname = basename(ipath)[:-4]
        if outdir is None:
            outdir = dirname(ipath)
        if not exists(outdir):
            os.makedirs(outdir)
        tmp_outdir = join(outdir, libname)
        os.makedirs(tmp_outdir)
                
        cmd = ["bash", self.android_d8_path, "--min-api", "21", "--output", tmp_outdir, ipath]  # 
        result = subprocess.run(cmd)
        if result.returncode == 0:
            dex_file_path = join(tmp_outdir, "classes.dex")
            if exists(dex_file_path):
                new_dex_path = join(outdir, f"{libname}.dex")
                shutil.copyfile(dex_file_path, new_dex_path)
            shutil.rmtree(tmp_outdir)
            return True
        else:
            shutil.rmtree(tmp_outdir)
            return False
        

class Aar2Dex:
    def __init__(self) -> None:
        self.jar2dex = Jar2Dex()
        pass


    def aar2jar(self, aar_path, jar_outdir=None):
        """ Convert aar to jar.

            :param aar_path: path of input .aar file.
            :param jar_outdir: directory of output .jar file. If None, use current aar file direcory.
        """
        ext = splitext(aar_path)[-1]
        if ext != ".aar" or not exists(aar_path):
            return False
        libname = basename(aar_path)[:-4]
        if jar_outdir is None: 
            output_dir = join(dirname(aar_path), libname)
            jar_path = join(dirname(aar_path), f"{libname}.jar")
        else:
            output_dir = join(jar_outdir, libname)
            jar_path = join(jar_outdir, f"{libname}.jar")
        if not exists(output_dir):
            os.makedirs(output_dir) 
        try:
            with zipfile.ZipFile(aar_path, "r") as zipf:
                zipf.extract("classes.jar", output_dir)
        except zipfile.BadZipFile:
            shutil.rmtree(output_dir)
            return False
        class_jar_path = join(output_dir, "classes.jar")
        if exists(class_jar_path):
            shutil.copyfile(class_jar_path, jar_path)
            shutil.rmtree(output_dir)
            return True
        else:
            shutil.rmtree(output_dir)
            return False


    def convert(self, ipath, outdir=None):
        """ convert aar to dex.

            :param ipath: path of input .aar file.
            :param outdir: directory of output .dex file.
        """
        if outdir is None:
            outdir = dirname(ipath)
        result = False
        if self.aar2jar(ipath, outdir):
            jar_path = join(outdir, f"{basename(ipath)[:-4]}.jar")
            result = self.jar2dex.convert(jar_path, outdir)
            os.remove(jar_path)
        return result
        

class Lib2Dex:
    def __init__(self) -> None:
        self.jar2dex = Jar2Dex()
        self.aar2dex = Aar2Dex()
    
    def convert(self, args):
        """ Convert a library instance to .dex format.

            :param ipath: path of the input library instance.
            :param outdir: directory of output .dex files.
        """
        ipath, outdir, lock = args
        if not exists(ipath):
            return False
        if outdir is None:
            outdir = dirname(ipath)
        if not exists(outdir):
            os.makedirs(outdir)
        ext = splitext(ipath)[-1]
        is_ok = False
        if ext == ".aar":
            is_ok = self.aar2dex.convert(ipath, outdir)
        elif ext == ".jar":
            is_ok = self.jar2dex.convert(ipath, outdir)
        return is_ok


    def convert_all(self, lib_repo_dir, output_dir, processes=15):
        """ Convert a batch of libraries to .dex format, then store in output directory.

            :param lib_repo_dir: directory of input libraries.
            :param output_dir: directory of output .dex files.
            :param processes: the number of processes.
        """
        if not exists(lib_repo_dir):
            raise FileNotFoundError("Wrong dir, please check input dirs.")
        if output_dir is None:
            output_dir = lib_repo_dir
        if not exists(output_dir):
            os.makedirs(output_dir)
        all_libs = os.listdir(lib_repo_dir)
        all_dexes = [dex[:-4] for dex in os.listdir(output_dir)]
        # check if lib exists before convert
        lib_dirs = []  
        for lib in all_libs:
            if lib[:-4] not in all_dexes:
                lib_dirs.append(join(lib_repo_dir, lib))    

        pool = Pool(processes=processes)
        lock = multiprocessing.Manager().Lock()  # file sync lock
        pool.map(self.convert, zip(lib_dirs, repeat(output_dir), repeat(lock)))
        pool.close()
        pool.join() # wait all subprocesses complete.


    def convert_recursive(self, lib_repo_dir):
        """ Convert libraries to .dex format, recursive search folder.

            :param lib_repo_dir: directory of input libraries.
        """
        for root, dirs, files in os.walk(lib_repo_dir):
            done = False
            for file in files:
                if file.endswith(".dex") or file.startswith("tencent-map-nav-sdk"):
                    done = True
            if done:
                print(f"[Skip]{os.path.join(root, file)}")
                continue
            for file in files:
                if file.endswith(".xml"):
                    continue
                elif file.endswith(".aar") or file.endswith(".jar"):
                    file_absurl = os.path.join(root, file)
                    is_ok = self.convert(file_absurl)
                    if is_ok:
                        print(f"[Done]{file_absurl}")
                    else:
                        print(f"[Failed]{file_absurl}")

            for dir in dirs:
                self.convert_recursive(dir)


def parse_arguments():
    parser = argparse.ArgumentParser(description='Transform AAR/JAR to DEX using Android SDK tool D8.')
    parser.add_argument('-ld', type=str, required=True, help='specify tpl repository directory.')
    parser.add_argument('-o',  type=str, required=True, help='specify output dex directory.')
    parser.add_argument('-p',  type=int, required=False, default=10, help='specify the number of processes to use.')
    return parser.parse_args()


if __name__ == "__main__":
    # args = parse_arguments()
    # repo_dir  = args.ld
    # dex_dir   = args.o
    processes = 15 # args.p    

    # repo_dir = "/media/xue/xdisk/TPLs-detection/Dataset/build-success/20apps-libs-dependencies"
    # dex_dir = "/home/xue/AndroidAnalysis/gitwork/Libre/data/all-libs-denpencies"
    repo_dir = "/media/xue/xdisk/TPLs-detection/Dataset/opensource/TPLs_min4/other"
    dex_dir = "/media/xue/xdisk/TPLs-detection/Dataset/opensource/TPLs_min4/other1"
    lib2dex = Lib2Dex()
    # lib2dex.convert_all("./data/missing", "./data/dex")
    
    lib2dex.convert_all(repo_dir, dex_dir, processes)
    # repo_dir = "/media/xue/xdisk/TPLs-detection/Dataset/my-lib-repo"
    # lib2dex.convert_recursive(repo_dir)
    
