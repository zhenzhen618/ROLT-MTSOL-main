# 保存到 D:\PyCharm\Py_Projects\iTransformer-main\iTransformer\hyper_connections.py
import torch
from torch import nn
from torch.nn import Module
from typing import Callable, Tuple

class HyperConnections:
    @staticmethod
    def get_init_and_expand_reduce_stream_functions(num_streams: int, disable: bool = False):
        # 初始化函数
        def init_hyper_conn(dim: int, branch: Module) -> Module:
            return branch

        # 展开多流
        def expand_streams(x: torch.Tensor) -> torch.Tensor:
            return x

        # 收缩多流
        def reduce_streams(x: torch.Tensor) -> torch.Tensor:
            return x

        return init_hyper_conn, expand_streams, reduce_streams
