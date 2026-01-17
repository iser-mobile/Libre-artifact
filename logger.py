import logging
import time
import os
from os.path import join, dirname, exists


log_folder = join(dirname(__file__), "log")
if not exists(log_folder):
    os.makedirs(log_folder)

LOGGER = logging.getLogger()
LOGGER.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s - %(message)s') # 设置日志格式
# console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
console_handler.setFormatter(formatter)
# file handler
TIMESTAP = time.strftime("%Y%m%d_%H%M%S", time.localtime())
file_handler = logging.FileHandler(join(log_folder, f"logfile_{TIMESTAP}.log")) 
file_handler.setLevel(logging.INFO)
file_handler.setFormatter(formatter)
LOGGER.addHandler(console_handler)  # add console handler to logger
LOGGER.addHandler(file_handler)     # add file handler to logger