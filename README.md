# Libre
An Android third-party libraries (TPLs) detection tool that resilient to package modification and agressive code shrinking. It uses Obfuscation-Resistant Feature Tree (ORFTree) matching to decide TPL usage.

## Installation
Libre use Python 3.6+. You can create a virtual environment using `conda` and add dependencies using the  following command: 
``` 
  $ pip install -r requirements.txt
```

## Usage
### preprocessing (offline)
At preprocessing stage, Libre constructs all ORFTrees for TPL instances and embeds them.   
First, all TPL instances (`.aar` or `.jar` ) should be transformed `.dex` format using script `dex_converter.py`.
```
  $ python dex_converter.py  [-ld tpl_repo] [-o dex_dir] [-p N]  
  
  Arguments:  
    -ld  tpl_repo  specify tpl repository directory.  
    -o   dex_dir   specify dex files directory.
    -p   N         specify processor number.
```
Then, Libre generates tree embeddings for all ORFTrees and stores them in `SQLite` database (`database directory` can be configured in `config.py`)  
```
  $ python LibFCTreeCollector.py [-ld dex_dir] [-p N]
  
  Arguments:  
    -ld  dex_dir  specify dex files directory.  
    -p   N        specify processor number.
```
### detection (online)
Given a list of apps, Libre can detect TPLs from apps using `detection.py`. The result list the ORFTrees matching pairs.   
```
  $ python detection.py [-ad apps_dir] [-ld tpl_embedding_db] [-o result] 
  
  Arguments:  
    -ad  apps_dir          specify apps repository directory.  
    -ld  tpl_embedding_db  specify tpls embedding database directory.
    -o   result            specify result directory.
```