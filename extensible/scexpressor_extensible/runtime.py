"""Distributed execution and local model assets."""

import json
import logging
import os
import pickle

import torch
import torch.distributed as dist


def init_distributed(enable_distributed=False):
    """初始化分布式训练环境"""
    if not enable_distributed:
        print('Distributed training disabled by user')
        return False, 0, 1, 0
        
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        print('Distributed environment variables not found, using single GPU mode')
        return False, 0, 1, 0
    
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    dist.barrier()
    return True, rank, world_size, local_rank

def cleanup_distributed():
    """清理分布式训练环境"""
    if dist.is_initialized():
        dist.destroy_process_group()

def is_main_process(rank=None):
    """判断是否为主进程"""
    if rank is None:
        return not dist.is_initialized() or dist.get_rank() == 0
    return rank == 0

def get_model(model):
    """获取实际的模型对象，处理DDP包装"""
    return model.module if hasattr(model, 'module') else model

# 设置日志
def setup_logging(log_file, rank=0):
    """设置日志，只有主进程记录日志"""
    if is_main_process(rank):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
    else:
        # 非主进程只记录错误级别的日志
        logging.basicConfig(
            level=logging.ERROR,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[logging.StreamHandler()]
        )
    logger = logging.getLogger(__name__)
    return logger

# 读取 JSON 文件
def read_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

# 读取 Pickle 文件
def read_pickle_file(file_path):
    with open(file_path, 'rb') as fp:
        data = pickle.load(fp)
    return data
