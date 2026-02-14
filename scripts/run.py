"""
scripts/run.py
Unified entrypoint for dual-stream online experiments (default: ETTh2 settings).
- Attention: LOLA
- Backbone:  ROLT
- Online:    MTSOL
"""
from __future__ import annotations

import os
import sys
import time
import copy
import argparse
import random
from collections import deque
from typing import Optional, Tuple, List, Union

import math
import numpy as np
import pandas as pd
import torch

import warnings
warnings.filterwarnings('ignore', message=r'.*TF32 behavior.*deprecated.*', category=UserWarning)

try:
    torch.backends.cuda.matmul.fp32_precision = 'tf32'
    torch.backends.cudnn.conv.fp32_precision = 'tf32'
except Exception:
    pass
from torch.func import functional_call
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import contextlib

try:
    from torch.amp import autocast as _autocast_new, GradScaler as _GradScalerNew

    def autocast(device_type='cuda', enabled=True, **kwargs):
        if device_type == 'cuda':
            return _autocast_new('cuda', enabled=enabled)
        return contextlib.nullcontext()

    GradScaler = _GradScalerNew
except Exception:
    from torch.cuda.amp import autocast as _autocast_cuda, GradScaler as _GradScalerCuda

    def autocast(device_type='cuda', enabled=True, **kwargs):
        if device_type == 'cuda':
            return _autocast_cuda(enabled=enabled)
        return contextlib.nullcontext()

    GradScaler = _GradScalerCuda

from torch.optim.lr_scheduler import CosineAnnealingLR

# === 路径设置：把项目根目录加入 sys.path ===
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------
# -----------------------
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, os.pardir))
DEFAULT_DATA_PATHS = {
    "ETTh1": os.path.join(PROJECT_ROOT, "dataset", "ETT-small", "ETTh1.csv"),
    "ETTh2": os.path.join(PROJECT_ROOT, "dataset", "ETT-small", "ETTh2.csv"),
    "ETTm1": os.path.join(PROJECT_ROOT, "dataset", "ETT-small", "ETTm1.csv"),
    "ETTm2": os.path.join(PROJECT_ROOT, "dataset", "ETT-small", "ETTm2.csv"),
    "Weather": os.path.join(PROJECT_ROOT, "dataset", "weather", "weather.csv"),
    "Solar": os.path.join(PROJECT_ROOT, "dataset", "solar", "solar.csv"),
    "PEMS03": os.path.join(PROJECT_ROOT, "dataset", "PEMS03", "PEMS03.npz"),
    "PEMS04": os.path.join(PROJECT_ROOT, "dataset", "PEMS04", "PEMS04.npz"),
    "PEMS07": os.path.join(PROJECT_ROOT, "dataset", "PEMS07", "PEMS07.npz"),
    "PEMS08": os.path.join(PROJECT_ROOT, "dataset", "PEMS08", "PEMS08.npz"),
    "CSI300": os.path.join(PROJECT_ROOT, "dataset", "CSI300.npz"),
    "NASDAQ100": os.path.join(PROJECT_ROOT, "dataset", "NASDAQ100.npz"),
}

def resolve_data_path(dataset: str, data_path: str | None) -> str:
    if data_path and str(data_path).strip():
        return data_path
    ds = (dataset or "").strip()
    if ds in DEFAULT_DATA_PATHS:
        return DEFAULT_DATA_PATHS[ds]
    for k, v in DEFAULT_DATA_PATHS.items():
        if k.lower() == ds.lower():
            return v
    raise ValueError(f"Unknown dataset '{dataset}'. Please pass --data_path explicitly.")

from src.models.ROLT_Transformer import ROLT

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def raf_tokenize(x: np.ndarray,
                 eps: float = 1e-6,
                 use_log_mag: bool = True,
                 per_window_norm: bool = False) -> np.ndarray:
    X = np.asarray(x, dtype=np.float32)
    if X.ndim == 2:
        X = X[None, ...]
        squeeze = True
    else:
        squeeze = False

    if per_window_norm:
        mu = X.mean(axis=1, keepdims=True)
        sd = X.std(axis=1, keepdims=True) + eps
        X = (X - mu) / sd

    norms = np.linalg.norm(X, axis=-1, keepdims=True).clip(min=eps)
    directions = X / norms
    mag = np.log1p(norms) if use_log_mag else norms
    tokens = np.concatenate([directions, mag], axis=-1).astype(np.float32)
    return tokens[0] if squeeze else tokens

def raf_tokenize_torch(x: torch.Tensor,
                       eps: float = 1e-6,
                       use_log_mag: bool = True,
                       per_window_norm: bool = False) -> torch.Tensor:
    if x.dim() == 2:
        x = x.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    if per_window_norm:
        mu = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True).clamp_min(eps)
        x = (x - mu) / std
    norms = x.norm(dim=-1, keepdim=True).clamp_min(eps)
    directions = x / norms
    mag = norms.log1p() if use_log_mag else norms
    tokens = torch.cat([directions, mag], dim=-1)
    return tokens.squeeze(0) if squeeze else tokens

def _raf_token_on_raw_np(seq: np.ndarray) -> np.ndarray:
    return raf_tokenize(seq, eps=1e-6, use_log_mag=True, per_window_norm=False)

from typing import Optional

def build_raf_mem_tokens_batch(
        np_tokens_b,
        adapter: nn.Linear,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    if device is None:
        device = adapter.weight.device
    if isinstance(np_tokens_b, np.ndarray):
        tok = torch.from_numpy(np_tokens_b).to(device=device, dtype=dtype)
    else:
        tok = np_tokens_b.to(device=device, dtype=dtype)
    return adapter(tok)

def raf_build_query_embedding(x_window: np.ndarray) -> np.ndarray:
    """
    用于在线检索的查询 embedding：对当前输入窗口 x:[L,D] 做 RAF token 化。
    """
    return raf_tokenize(x_window)

def ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def now_str():
    return time.strftime("%Y%m%d-%H%M%S", time.localtime())

def _take_core(t: torch.Tensor, core_dim: Optional[int]):
    if (core_dim is not None) and (core_dim > 0) and (core_dim <= t.shape[-1]):
        return t[..., :core_dim]
    return t

# ---- EMA ----
class EMAHelper:
    def __init__(self, model: nn.Module, beta: float = 0.995):
        self.beta = float(beta)
        self.shadow = {}
        self.backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.data.clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        b = self.beta
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.shadow[n].mul_(b).add_(p.data, alpha=1.0 - b)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self.backup[n] = p.data.clone()
            p.data.copy_(self.shadow[n])

    @torch.no_grad()
    def restore(self, model: nn.Module):
        if not self.backup:
            return
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            p.data.copy_(self.backup[n])
        self.backup = {}

def _pad_mem_list(mem_list, D, device, dtype):
    if (not mem_list) or all(m is None for m in mem_list):
        return None
    maxL = max((m.shape[0] for m in mem_list if m is not None), default=0)
    if maxL == 0:
        return None
    B = len(mem_list)
    mem = torch.zeros(B, maxL, D, device=device, dtype=dtype)
    mask = torch.zeros(B, maxL, dtype=torch.bool, device=device)
    for i, m in enumerate(mem_list):
        if m is None:
            continue
        m = m.to(device=device, dtype=dtype)
        Lm = m.shape[0]
        mem[i, :Lm, :] = m
        mask[i, :Lm] = True
    return mem, mask

def build_concat_with_memory(x: torch.Tensor,
                             lookback_len: int,
                             pred_len: int,
                             memory_bank) -> torch.Tensor:
    x_np = x.detach().cpu().numpy()
    Xr_list, Yr_list = [], []
    for b in range(x_np.shape[0]):
        Xr, Yr = memory_bank.retrieve_xy_top1(x_np[b])
        D = x.shape[-1]
        if (Xr is None) or (Xr.shape[0] < lookback_len):
            Xr = np.zeros((lookback_len, D), np.float32)
        if (Yr is None) or (Yr.shape[0] < pred_len):
            Yr = np.zeros((pred_len, D), np.float32)
        Xr_list.append(torch.from_numpy(Xr))
        Yr_list.append(torch.from_numpy(Yr))
    Xr = torch.stack(Xr_list, dim=0).to(x.device, x.dtype)
    Yr = torch.stack(Yr_list, dim=0).to(x.device, x.dtype)

    def _instancenorm(t):
        mu = t.mean(dim=1, keepdim=True)
        sigma = t.std(dim=1, keepdim=True).clamp_min(1e-6)
        return (t - mu) / sigma

    xr_n = _instancenorm(Xr)
    yr_n = _instancenorm(Yr)
    x_n = _instancenorm(x)
    return torch.cat([xr_n, yr_n, x_n], dim=1)

def build_input_concat_from_bank(x: torch.Tensor,
                                 memory_bank,
                                 topk: int = 2,
                                 pred_len: int = 96,
                                 concat_mode: bool = True) -> torch.Tensor:
    if (not concat_mode) or (memory_bank is None) or (len(memory_bank.hist) == 0):
        return x

    B, L, D = x.shape
    device = x.device
    x_np = x.detach().cpu().numpy()

    aug_list = []

    for b in range(B):
        Xs_list, Ys_list = memory_bank.retrieve_xy_topk(x_np[b], topk=topk)

        parts = [x[b]]

        for Y_hist in Ys_list:
            if Y_hist is None:
                Y_tensor = torch.zeros(pred_len, D, device=device, dtype=x.dtype)
            else:
                Y_tensor = torch.from_numpy(Y_hist).to(device, dtype=x.dtype)
                if Y_tensor.shape[0] > pred_len:
                    Y_tensor = Y_tensor[:pred_len]
                elif Y_tensor.shape[0] < pred_len:
                    pad = torch.zeros(pred_len - Y_tensor.shape[0], D, device=device, dtype=x.dtype)
                    Y_tensor = torch.cat([Y_tensor, pad], dim=0)
            parts.append(Y_tensor)

        x_aug_b = torch.cat(parts, dim=0)
        aug_list.append(x_aug_b)

    return torch.stack(aug_list, dim=0)

class StandardScalerTorch:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: np.ndarray):
        self.mean = x.mean(axis=0, keepdims=True)
        self.std = x.std(axis=0, keepdims=True) + 1e-8

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

class RunningStandardizer:
    def __init__(self, dim: int, eps: float = 1e-8):
        self.dim = dim
        self.eps = eps
        self.n = 0
        self.mean = np.zeros((1, dim), dtype=np.float64)
        self.M2 = np.zeros((1, dim), dtype=np.float64)

    def update(self, x_new: np.ndarray):
        if x_new.size == 0:
            return
        if x_new.ndim == 1:
            x_new = x_new[None, :]
        for row in x_new:
            self.n += 1
            delta = row - self.mean
            self.mean += delta / self.n
            delta2 = row - self.mean
            self.M2 += delta * delta2

    def current_std(self) -> np.ndarray:
        if self.n < 2:
            return np.ones_like(self.mean)
        var = self.M2 / (self.n - 1 + 1e-8)
        return np.sqrt(np.maximum(var, 0.0)) + self.eps

    def transform(self, x: np.ndarray) -> np.ndarray:
        m = self.mean.astype(np.float32)
        s = self.current_std().astype(np.float32)
        return (x - m) / s

    def snapshot_scaler(self) -> StandardScalerTorch:
        sc = StandardScalerTorch()
        sc.mean = self.mean.astype(np.float32)
        sc.std = self.current_std().astype(np.float32)
        return sc

class ETTHWindowDataset(Dataset):
    def __init__(self, data: np.ndarray, lookback_len: int, pred_len: int):
        super().__init__()
        self.data = data.astype(np.float32)
        self.L = lookback_len
        self.H = pred_len

    def __len__(self):
        return max(0, self.data.shape[0] - self.L - self.H + 1)

    def __getitem__(self, idx):
        x = self.data[idx: idx + self.L]
        y = self.data[idx + self.L: idx + self.L + self.H]
        return torch.from_numpy(x), torch.from_numpy(y)

def make_val_test_loaders(val: np.ndarray, test: np.ndarray,
                          L: int, H: int, batch_size: int, num_workers: int,
                          scaler: StandardScalerTorch):
    val_ds = ETTHWindowDataset(scaler.transform(val), L, H)
    test_ds = ETTHWindowDataset(scaler.transform(test), L, H)
    val_loader = None if len(val_ds) == 0 else DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                                                          num_workers=num_workers, pin_memory=True,
                                                          persistent_workers=(num_workers > 0))
    test_loader = None if len(test_ds) == 0 else DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                                                            num_workers=num_workers, pin_memory=True,
                                                            persistent_workers=(num_workers > 0))
    return val_loader, test_loader

def _flatten_TNC_to_TD(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 3:
        return arr[:, :, 0]
    elif arr.ndim == 2:
        return arr
    else:
        raise ValueError(f"Unsupported array shape: {arr.shape}")

def _reconstruct_sequence_from_windows(x_win: np.ndarray, y_win: np.ndarray) -> np.ndarray:
    assert x_win.ndim == 4 and y_win.ndim == 4, "x/y windows must be [Ns, L/H, N, C]"
    Ns, L, N, C = x_win.shape
    _, H, _, _ = y_win.shape
    x0 = x_win[0].reshape(L, N * C)
    tails = y_win[:, -1, :, :].reshape(Ns, N * C)
    seq = np.concatenate([x0, tails], axis=0)
    return seq.astype(np.float32)

def _check_data_path(path: str) -> str:
    path = os.path.normpath(os.path.expanduser(path))
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    return path

def load_ETTh2_splits(path: str,
                      val_ratio: float,
                      test_ratio: float,
                      use_calendar_ignored: bool = False):
    path = _check_data_path(path)
    ext = os.path.splitext(path)[1].lower()

    if ext == '.npz':
        npz = np.load(path, allow_pickle=True)
        keys = set(npz.files)

        if {'train', 'test'}.issubset(keys):
            train = np.array(npz['train'])
            test = np.array(npz['test'])
            if 'val' in keys:
                val = np.array(npz['val'])
            else:
                val = np.empty((0, train.shape[1] if train.ndim == 2 else np.prod(train.shape[1:])), dtype=train.dtype)

            train = _flatten_TNC_to_TD(train)
            test = _flatten_TNC_to_TD(test)
            if val.size > 0:
                val = _flatten_TNC_to_TD(val)
            else:
                val = np.empty((0, train.shape[1]), dtype=train.dtype)

            train = train.astype(np.float32, copy=False)
            val = val.astype(np.float32, copy=False)
            test = test.astype(np.float32, copy=False)

            D = train.shape[1]
            core = int(npz['core_dim']) if 'core_dim' in keys else D
            return train, val, test, D, core

        if 'data' in keys:
            data = np.array(npz['data'])
            data = _flatten_TNC_to_TD(data).astype(np.float32, copy=False)
            T = data.shape[0]
            n_test = int(round(T * float(test_ratio)))
            n_val = int(round(T * float(val_ratio)))
            n_train = T - n_val - n_test
            assert n_train > 0 and n_val >= 0 and n_test >= 0, "Split sizes invalid."
            train = data[:n_train]
            val = data[n_train:n_train + n_val]
            test = data[n_train + n_val:]
            D = data.shape[1]
            return train, val, test, D, D

        required = {'x_train', 'y_train', 'x_val', 'y_val', 'x_test', 'y_test'}
        if required.issubset(keys):
            xtr, ytr = np.array(npz['x_train']), np.array(npz['y_train'])
            xva, yva = np.array(npz['x_val']), np.array(npz['y_val'])
            xte, yte = np.array(npz['x_test']), np.array(npz['y_test'])
            train = _reconstruct_sequence_from_windows(xtr, ytr)
            val = _reconstruct_sequence_from_windows(xva, yva)
            test = _reconstruct_sequence_from_windows(xte, yte)
            train = train.astype(np.float32, copy=False)
            val = val.astype(np.float32, copy=False)
            test = test.astype(np.float32, copy=False)
            D = train.shape[1]
            return train, val, test, D, D

        raise ValueError(f"NPZ keys unsupported: {keys}")

    if ext == '.csv':
        df = pd.read_csv(path, header=0, low_memory=False)

        non_numeric_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
        if non_numeric_cols:
            df = df.drop(columns=non_numeric_cols)

        df = df.apply(pd.to_numeric, errors='coerce')

        df = df.ffill().bfill().fillna(0.0)

        data = df.values.astype(np.float32)

        T = data.shape[0]
        n_test = int(round(T * float(test_ratio)))
        n_val = int(round(T * float(val_ratio)))
        n_train = T - n_val - n_test
        assert n_train > 0 and n_val >= 0 and n_test >= 0, "Split sizes invalid."
        train = data[:n_train]
        val = data[n_train:n_train + n_val]
        test = data[n_train + n_val:]
        D = data.shape[1]
        return train, val, test, D, D

    raise ValueError(f"Unsupported file extension for ETTh2: {ext}")

def _periods_by_freq(freq: str):
    """根据频率给出常用周期长度（单位：步数）。"""
    f = freq.lower()
    if f == 'h':
        return {'hod': 24, 'dow': 24 * 7, 'doy': 24 * 365, 'moy': 24 * 30}
    if f == '30min':
        return {'hod': 48, 'dow': 48 * 7, 'doy': 48 * 365, 'moy': 48 * 30}
    if f == '15min':
        return {'hod': 96, 'dow': 96 * 7, 'doy': 96 * 365, 'moy': 96 * 30}
    if f == '10min':
        return {'hod': 6 * 24, 'dow': 6 * 24 * 7, 'doy': 6 * 24 * 365, 'moy': 6 * 24 * 30}
    if f == 'd':
        return {'dow': 7, 'doy': 365, 'moy': 30}
    if f == 'm':
        return {'moy': 12}
    return {'hod': 24, 'dow': 24 * 7, 'doy': 24 * 365, 'moy': 24 * 30}

def _build_time_features(length: int, offset: int, feats: list[str], freq: str) -> np.ndarray:
    periods_map = _periods_by_freq(freq)
    t = np.arange(offset, offset + length, dtype=np.float32)
    cols = []
    for key in feats:
        key = key.strip().lower()
        if key not in periods_map:
            continue
        P = float(periods_map[key])
        if P <= 0:
            continue
        ang = 2.0 * np.pi * (t / P)
        cols.append(np.sin(ang))
        cols.append(np.cos(ang))
    if not cols:
        return np.zeros((length, 0), dtype=np.float32)
    return np.stack(cols, axis=1).astype(np.float32)

def attach_time_features(train: np.ndarray,
                         val: np.ndarray,
                         test: np.ndarray,
                         time_feats: str = 'hod,dow,doy',
                         time_freq: str = '10min') -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    feat_list = [s.strip() for s in time_feats.split(',') if s.strip()]
    Ttr = train.shape[0]
    Tva = val.shape[0]
    Tte = test.shape[0]
    F_tr = _build_time_features(Ttr, 0, feat_list, time_freq)
    F_va = _build_time_features(Tva, Ttr, feat_list, time_freq)
    F_te = _build_time_features(Tte, Ttr + Tva, feat_list, time_freq)

    def _cat(a, f):
        if f.shape[1] == 0:
            return a.astype(np.float32, copy=False)
        return np.concatenate([a.astype(np.float32, copy=False), f.astype(np.float32, copy=False)], axis=1)

    train_ex = _cat(train, F_tr)
    val_ex = _cat(val, F_va)
    test_ex = _cat(test, F_te)
    added_dim = F_tr.shape[1]
    return train_ex, val_ex, test_ex, added_dim

class DataStreamETT:
    def __init__(self,
                 lookback_len: int,
                 pred_len: int,
                 batch_size: int,
                 standardize_mode: str,
                 fixed_scaler: Optional[StandardScalerTorch],
                 running_std: Optional[RunningStandardizer],
                 device: torch.device,
                 max_rows_kept: Optional[int] = None):
        self.L = lookback_len
        self.H = pred_len
        self.batch_size = batch_size
        self.mode = standardize_mode
        self.fixed_scaler = fixed_scaler
        self.running_std = running_std
        self.device = device
        self.buf_raw = deque()
        self.buf_std = deque()
        self.ptr_win = 0
        self.max_rows_kept = max_rows_kept or (lookback_len + pred_len + 512)
        self._xb_batch, self._yb_batch = [], []

    def _append_rows(self, rows: np.ndarray):
        if rows.ndim == 1:
            rows = rows[None, :]
        if self.mode == 'running' and self.running_std is not None:
            self.running_std.update(rows)
            std_rows = self.running_std.transform(rows)
        else:
            std_rows = self.fixed_scaler.transform(rows) if self.fixed_scaler is not None else rows
        for r_raw, r_std in zip(rows, std_rows):
            self.buf_raw.append(r_raw.astype(np.float32))
            self.buf_std.append(r_std.astype(np.float32))
        while len(self.buf_std) > self.max_rows_kept:
            self.buf_std.popleft()
            self.buf_raw.popleft()
            self.ptr_win = max(0, self.ptr_win - 1)

    def feed(self, rows: np.ndarray):
        self._append_rows(rows)
        xs, ys = [], []
        buf_len = len(self.buf_std)
        while self.ptr_win + self.L + self.H <= buf_len:
            x_slice = list(self._slice(self.buf_std, self.ptr_win, self.ptr_win + self.L))
            y_slice = list(self._slice(self.buf_std, self.ptr_win + self.L, self.ptr_win + self.L + self.H))
            x = np.stack(x_slice, axis=0)
            y = np.stack(y_slice, axis=0)
            xs.append(torch.from_numpy(x));
            ys.append(torch.from_numpy(y))
            self.ptr_win += 1
            if len(xs) == self.batch_size:
                xb = torch.stack(xs, dim=0)
                yb = torch.stack(ys, dim=0)
                if torch.cuda.is_available():
                    xb = xb.pin_memory()
                    yb = yb.pin_memory()
                    xb = xb.to(self.device, non_blocking=True)
                    yb = yb.to(self.device, non_blocking=True)
                else:
                    xb = xb.to(self.device)
                    yb = yb.to(self.device)
                xs, ys = [], []
                yield xb, yb
        self._xb_batch.extend(xs);
        self._yb_batch.extend(ys)
        if len(self._xb_batch) >= self.batch_size:
            xb = torch.stack(self._xb_batch[:self.batch_size], dim=0).to(self.device)
            yb = torch.stack(self._yb_batch[:self.batch_size], dim=0).to(self.device)
            self._xb_batch = self._xb_batch[self.batch_size:]
            self._yb_batch = self._yb_batch[self.batch_size:]
            yield xb, yb

    def flush(self):
        if self._xb_batch:
            xb = torch.stack(self._xb_batch, dim=0).to(self.device)
            yb = torch.stack(self._yb_batch, dim=0).to(self.device)
            self._xb_batch, self._yb_batch = [], []
            yield xb, yb

    @staticmethod
    def _slice(dq: deque, a: int, b: int):
        it = iter(dq)
        for _ in range(a):
            next(it)
        for _ in range(b - a):
            yield next(it)

class TriStageMemory:
    def __init__(self,
                 hist_cap: int,
                 F: int,
                 sigma_init: float = 0.5,
                 dist: str = 'raf',
                 use_ctx_plus_fut: bool = True,
                 pending_cap: Optional[int] = None,
                 use_embedding: bool = True,
                 raf_w_dir: float = 1.0,
                 raf_w_mag: float = 1.0,
                 raf_max_shift: int = 0,
                 raf_use_dtw=False,
                 bypass_filter: bool = False,
                 device: torch.device = None):

        self.hist_cap = hist_cap
        self.F = F
        self.sigma = sigma_init
        self.dist = dist
        self.use_ctx_plus_fut = use_ctx_plus_fut
        self.bypass_filter = bypass_filter
        self.raf_w_dir = raf_w_dir
        self.raf_w_mag = raf_w_mag
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.keys_buffer = None
        self.nn_dists = None
        self.hist_size = 0
        self.hist_fifo_ptr = 0
        self.nn1_idx = None
        self.nn2_idx = None
        self.nn1_dist = None
        self.nn2_dist = None
        self.delta_nn = None
        self.hist_values_X = [None] * hist_cap
        self.hist_values_Y = [None] * hist_cap
        self.hist_X_gpu = None
        self.hist_Y_gpu = None
        self._xy_cache_L = None
        self._xy_cache_F = None
        self._xy_cache_D = None
        self._xy_cache_dtype = None
        self.pending_cap = int(pending_cap) if (pending_cap is not None and int(pending_cap) > 0) else 0
        self.pending = deque()
        self.embedder = None
        self._sigma_q = 0.75
        self._dist_history = deque(maxlen=hist_cap)

    @property
    def hist(self):
        ret = []
        for i in range(self.hist_size):
            ret.append({'X': self.hist_values_X[i], 'Y': self.hist_values_Y[i]})
        return ret

    def set_embedder(self, fn):
        self.embedder = fn

    def set_bypass_filter(self, flag: bool):
        self.bypass_filter = bool(flag)

    def _pack_mem_seq(self, X, Y):
        if self.use_ctx_plus_fut and (Y is not None):
            axis = 1 if X.ndim == 3 else 0
            return np.concatenate([X, Y], axis=axis)
        return X

    def build_query_embedding(self, X: np.ndarray) -> np.ndarray:
        return self.embedder(X)

    def _to_tensor(self, x):
        if isinstance(x, torch.Tensor): return x.to(self.device, non_blocking=True)
        return torch.from_numpy(np.asarray(x)).float().to(self.device, non_blocking=True)

    def _ensure_buffer(self, dim):
        if self.keys_buffer is None:
            self.keys_buffer = torch.zeros(self.hist_cap, dim, device=self.device, dtype=torch.float32)

            self.nn_dists = torch.full((self.hist_cap,), float('inf'), device=self.device, dtype=torch.float32)

            self.nn1_idx = torch.full((self.hist_cap,), -1, device=self.device, dtype=torch.long)
            self.nn2_idx = torch.full((self.hist_cap,), -1, device=self.device, dtype=torch.long)
            self.nn1_dist = torch.full((self.hist_cap,), float('inf'), device=self.device, dtype=torch.float32)
            self.nn2_dist = torch.full((self.hist_cap,), float('inf'), device=self.device, dtype=torch.float32)
            self.delta_nn = torch.full((self.hist_cap,), float('inf'), device=self.device, dtype=torch.float32)

    def _ensure_xy_cache(self, L: int, F: int, D: int, dtype: torch.dtype):
        need_alloc = (
                self.hist_X_gpu is None or self.hist_Y_gpu is None or
                self._xy_cache_L is None or self._xy_cache_F is None or self._xy_cache_D is None or
                self._xy_cache_dtype is None
        )

        shape_mismatch = False
        if not need_alloc:
            shape_mismatch = (
                    int(self._xy_cache_L) != int(L) or
                    int(self._xy_cache_F) != int(F) or
                    int(self._xy_cache_D) != int(D) or
                    self._xy_cache_dtype != dtype
            )

        if (not need_alloc) and (not shape_mismatch):
            return
        old_hist_size = int(self.hist_size) if hasattr(self, "hist_size") else 0
        self.hist_X_gpu = torch.zeros((self.hist_cap, L, D), device=self.device, dtype=dtype)
        self.hist_Y_gpu = torch.zeros((self.hist_cap, F, D), device=self.device, dtype=dtype)
        self._xy_cache_L = int(L)
        self._xy_cache_F = int(F)
        self._xy_cache_D = int(D)
        self._xy_cache_dtype = dtype

        if old_hist_size <= 0:
            return

        for i in range(min(old_hist_size, self.hist_cap)):
            X_np = self.hist_values_X[i]
            Y_np = self.hist_values_Y[i]
            if X_np is None or Y_np is None:
                continue

            X_t = self._to_tensor(X_np)
            Y_t = self._to_tensor(Y_np)

            if X_t.ndim == 3:
                X_t = X_t.squeeze(0)
            if Y_t.ndim == 3:
                Y_t = Y_t.squeeze(0)

            Dc = X_t.shape[-1]
            if Dc > D:
                X_t = X_t[:, :D]
                Y_t = Y_t[:, :D]
            elif Dc < D:
                pad = torch.zeros((X_t.shape[0], D - Dc), device=self.device, dtype=dtype)
                X_t = torch.cat([X_t, pad], dim=1)
                pady = torch.zeros((Y_t.shape[0], D - Dc), device=self.device, dtype=dtype)
                Y_t = torch.cat([Y_t, pady], dim=1)

            Lc = X_t.shape[0]
            Fc = Y_t.shape[0]

            if Lc >= L:
                X_pad = X_t[-L:, :]
            else:
                X_pad = torch.cat([torch.zeros((L - Lc, D), device=self.device, dtype=dtype), X_t], dim=0)

            if Fc >= F:
                Y_pad = Y_t[:F, :]
            else:
                Y_pad = torch.cat([Y_t, torch.zeros((F - Fc, D), device=self.device, dtype=dtype)], dim=0)

            self.hist_X_gpu[i].copy_(X_pad)
            self.hist_Y_gpu[i].copy_(Y_pad)

    def _compute_dists(self, A, B):
        if self.dist == 'raf':
            A_dir, A_mag = A[:, :-1], A[:, -1:]
            B_dir, B_mag = B[:, :-1], B[:, -1:]

            A_dir = F.normalize(A_dir, dim=1)

            cos_sim = torch.mm(A_dir, B_dir.T)
            d_dir = 1.0 - cos_sim
            diff_mag = torch.abs(A_mag - B_mag.T)
            sum_mag = torch.abs(A_mag) + torch.abs(B_mag.T) + 1e-6
            d_mag = diff_mag / sum_mag
            return self.raf_w_dir * d_dir + self.raf_w_mag * d_mag
        else:
            return torch.cdist(A, B, p=2)

    def _refresh_nn12_delta(self):
        """刷新每个历史样本的(最近邻、次近邻)及 Δ=nn2-nn1。"""
        n = self.hist_size
        if n <= 0:
            return
        if n == 1:
            self.nn1_idx[0] = -1
            self.nn2_idx[0] = -1
            self.nn1_dist[0] = float('inf')
            self.nn2_dist[0] = float('inf')
            self.delta_nn[0] = float('inf')
            return

        keys = self.keys_buffer[:n]
        dmat = self._compute_dists(keys, keys)
        dmat.fill_diagonal_(float('inf'))

        vals, idxs = torch.topk(dmat, k=2, largest=False, dim=1)
        self.nn1_dist[:n] = vals[:, 0]
        self.nn2_dist[:n] = vals[:, 1]
        self.nn1_idx[:n] = idxs[:, 0]
        self.nn2_idx[:n] = idxs[:, 1]
        self.delta_nn[:n] = vals[:, 1] - vals[:, 0]

    def add_batch(self, X_batch: np.ndarray, Y_batch: np.ndarray):
        B = X_batch.shape[0]
        if B == 0: return

        if self.embedder is not None:
            seqs = self._pack_mem_seq(X_batch, Y_batch)
            E_batch = self.embedder(seqs)
        else:
            E_batch = None

        for i in range(B):
            E_i = E_batch[i] if E_batch is not None else None
            self.add_complete_window(X_batch[i], Y_batch[i], E=E_i)

    def _commit_to_history(self, item: dict):
        self._insert_to_history_gpu(item['X'], item['Y'], item['E'])

    def add_complete_window(self, X: np.ndarray, Y: np.ndarray, E: Optional[np.ndarray] = None):
        if E is None and self.embedder is not None:
            E = self.embedder(self._pack_mem_seq(X, Y))

        item = {'X': X, 'Y': Y, 'E': E}

        if self.pending_cap > 0:
            self.pending.append(item)
            if len(self.pending) > self.pending_cap:
                matured = self.pending.popleft()
                self._commit_to_history(matured)
        else:
            self._commit_to_history(item)

    def finalize_prefill(self):
        while len(self.pending) > 0:
            item = self.pending.popleft()
            self._commit_to_history(item)

    def _insert_to_history_gpu(self, X, Y, E):
        E_tensor = self._to_tensor(E)
        if E_tensor.ndim == 2 and E_tensor.size(0) > 1:
            E_tensor = E_tensor.mean(dim=0, keepdim=True)
        elif E_tensor.ndim == 1:
            E_tensor = E_tensor.unsqueeze(0)

        self._ensure_buffer(E_tensor.shape[1])

        if self.dist == 'raf':
            d, m = E_tensor[:, :-1], E_tensor[:, -1:]
            d = F.normalize(d, dim=1)
            E_stored = torch.cat([d, m], dim=1)
        elif self.dist == 'cos':
            E_stored = F.normalize(E_tensor, dim=1)
        else:
            E_stored = E_tensor

        idx_to_write = -1

        if self.hist_size < self.hist_cap:
            idx_to_write = self.hist_size
            self.hist_size += 1
        else:
            idx_to_write = self.hist_fifo_ptr
            self.hist_fifo_ptr = (self.hist_fifo_ptr + 1) % self.hist_cap

        if idx_to_write >= 0:
            self.keys_buffer[idx_to_write] = E_stored.squeeze(0)
            self.hist_values_X[idx_to_write] = X
            self.hist_values_Y[idx_to_write] = Y

        # ===== NEW: update GPU X/Y cache (unchanged) =====
        X_t = self._to_tensor(X)
        Y_t = self._to_tensor(Y)

        if X_t.ndim == 3: X_t = X_t.squeeze(0)
        if Y_t.ndim == 3: Y_t = Y_t.squeeze(0)

        Lc, Dc = X_t.shape[-2], X_t.shape[-1]
        Fc = Y_t.shape[-2]

        self._ensure_xy_cache(L=Lc, F=Fc, D=Dc, dtype=X_t.dtype)

        L = self._xy_cache_L
        F_cache = self._xy_cache_F
        D = self._xy_cache_D

        if Lc >= L:
            X_pad = X_t[-L:, :]
        else:
            X_pad = torch.cat([torch.zeros(L - Lc, D, device=self.device, dtype=X_t.dtype), X_t], dim=0)

        if Fc >= F_cache:
            Y_pad = Y_t[:F_cache, :]
        else:
            Y_pad = torch.cat([Y_t, torch.zeros(F_cache - Fc, D, device=self.device, dtype=Y_t.dtype)], dim=0)

        self.hist_X_gpu[idx_to_write].copy_(X_pad)
        self.hist_Y_gpu[idx_to_write].copy_(Y_pad)
        self._kv_cache = None
        self._kv_cache_n = -1
        self._kv_cache_dev = None
        self._kv_cache_dtype = None

    def retrieve_xy_topk(self, X_query: np.ndarray, topk: int = 1):
        if self.hist_size == 0: return [], []

        E_q = self.build_query_embedding(X_query)
        E_q_tensor = self._to_tensor(E_q)
        if E_q_tensor.ndim == 2 and E_q_tensor.size(0) > 1:
            E_q_tensor = E_q_tensor.mean(dim=0, keepdim=True)
        elif E_q_tensor.ndim == 1:
            E_q_tensor = E_q_tensor.unsqueeze(0)

        valid_keys = self.keys_buffer[:self.hist_size]
        dists = self._compute_dists(E_q_tensor, valid_keys)

        k_ = min(topk, self.hist_size)
        vals, indices = torch.topk(dists, k=k_, largest=False)
        indices = indices.cpu().numpy().flatten()

        Xs, Ys = [], []
        for idx in indices:
            Xs.append(self.hist_values_X[idx])
            Ys.append(self.hist_values_Y[idx])
        return Xs, Ys

    def retrieve(self, X_query: np.ndarray, topk: int = 2, **kwargs) -> List[np.ndarray]:
        if self.hist_size == 0: return []

        E_q = self.build_query_embedding(X_query)
        E_q_tensor = self._to_tensor(E_q)
        if E_q_tensor.ndim == 2:
            E_q_tensor = E_q_tensor.mean(dim=0, keepdim=True)
        else:
            E_q_tensor = E_q_tensor.unsqueeze(0)

        dists = self._compute_dists(E_q_tensor, self.keys_buffer[:self.hist_size])
        k_ = min(topk, self.hist_size)
        _, indices = torch.topk(dists, k=k_, largest=False)
        indices = indices.cpu().numpy().flatten()

        out = []
        for idx in indices:
            out.append(self.keys_buffer[idx].cpu().numpy())
        return out

    def stats(self):
        return {
            'hist_size': self.hist_size,
            'pending_size': len(self.pending),
            'sigma': self.sigma
        }

def mae_mse(pred: np.ndarray, true: np.ndarray) -> Tuple[float, float]:
    err = pred - true
    mae = np.abs(err).mean()
    mse = (err ** 2).mean()
    return float(mae), float(mse)

def evaluate(model,
             loader,
             device,
             drop_cache: bool = True,
             core_dim: Optional[int] = None,
             memory_bank=None, mem_use: bool = False, mem_topk: int = 2,
             mem_ctx_plus_fut: bool = True,
             mem_injection: str = 'kv',
             raf_impl: str = 'kv',
             return_arrays: bool = False,
             clip_nonnegative: bool = False,
             mem_shortlist: int = 32):
    if loader is None:
        if return_arrays:
            empty = np.empty((0, 0, 0))
            return 0.0, 0.0, 0.0, empty, empty
        return 0.0, 0.0, 0.0

    if drop_cache and hasattr(model, 'reset_all_caches'):
        model.reset_all_caches()

    was_training = model.training
    model.eval()

    t0 = time.perf_counter()
    preds_list, trues_list = [], []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            mem_tok_tensor, mem_mask = None, None

            if mem_use and (memory_bank is not None) and (mem_injection == 'kv'):
                mem_tok_tensor, mem_mask = model.build_retrieval_token(
                    xb, memory_bank, topk=mem_topk, shortlist=mem_shortlist
                )

            y_hat = model(
                xb,
                mem_kv_tokens=mem_tok_tensor,
                mem_mask=mem_mask,
                mem_injection=('kv' if mem_tok_tensor is not None else 'none')
            )

            preds_list.append(y_hat.detach().cpu().numpy())
            trues_list.append(yb.detach().cpu().numpy())

    elapsed = time.perf_counter() - t0

    preds = np.concatenate(preds_list, axis=0) if len(preds_list) else np.empty((0, 0, 0))
    trues = np.concatenate(trues_list, axis=0) if len(trues_list) else np.empty((0, 0, 0))

    if clip_nonnegative:
        preds = np.maximum(preds, 0.0)

    if core_dim is not None:
        preds_eval = preds[..., :core_dim]
        trues_eval = trues[..., :core_dim]
    else:
        preds_eval = preds
        trues_eval = trues

    mae, mse = mae_mse(preds_eval, trues_eval)

    if return_arrays:
        return mae, mse, elapsed, preds, trues
    return mae, mse, elapsed

def build_horizon_weights(H: int, end_w: float = 0.8, device=None, dtype=None):
    ws = torch.linspace(1.0, float(end_w), steps=H, device=device, dtype=dtype)
    ws = ws / (ws.sum() + 1e-8)
    return ws

def horizon_weighted_mse(y_hat: torch.Tensor, y: torch.Tensor, end_w: float, weights: Optional[torch.Tensor] = None):
    B, H, D = y.shape
    if weights is None:
        weights = build_horizon_weights(H, end_w=end_w, device=y.device, dtype=y.dtype)
    err2 = (y_hat - y) ** 2
    per_h = err2.mean(dim=(0, 2))
    return (per_h * weights).sum()

def fft_loss(y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    yh = y_hat.float()
    yt = y.float()
    Yh = torch.fft.rfft(yh, dim=1)
    Yt = torch.fft.rfft(yt, dim=1)
    return torch.mean((torch.abs(Yh) - torch.abs(Yt)) ** 2)

class PeriodicTeacher:
    def __init__(self, student: nn.Module, update_every: int = 16):
        self.update_every = int(update_every) if update_every is not None else 0
        self.state = None
        self.refresh(student)

    @torch.no_grad()
    def refresh(self, student: nn.Module):
        state = {}
        for n, p in student.named_parameters():
            state[n] = p.detach().clone()
        for n, b in student.named_buffers():
            state[n] = b.detach().clone()
        self.state = state

    @torch.no_grad()
    def maybe_update(self, student: nn.Module, step: int):
        if self.update_every and self.update_every > 0 and ((step + 1) % self.update_every == 0):
            self.refresh(student)

    @torch.no_grad()
    def predict(self, student: nn.Module, x: torch.Tensor, **kwargs):
        if self.state is None:
            self.refresh(student)
        with autocast('cuda', enabled=torch.cuda.is_available()):
            y_teacher = functional_call(student, self.state, (x,), kwargs)
        return y_teacher.detach()

@torch.no_grad()

def get_teacher_pred(teacher_helper: Optional[PeriodicTeacher],
                     student: nn.Module,
                     x: torch.Tensor,
                     **kwargs):
    if teacher_helper is None:
        return None
    return teacher_helper.predict(student, x, **kwargs)

@torch.no_grad()

def get_fast_teacher_pred(teacher_helper: Optional[PeriodicTeacher],
                          student: nn.Module,
                          x: torch.Tensor,
                          **kwargs):
    return get_teacher_pred(teacher_helper, student, x, **kwargs)

def build_adamw_with_proxy_groups(model: nn.Module, base_lr: float, weight_decay: float,
                                  proxy_lr_factor: float = 1.3, betas=(0.9, 0.95)):
    proxy_keywords = ('proxy', 'landmark', 'landmarks', 'B_inv', 'landmark')
    proxy_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        low = n.lower()
        if any(k in low for k in proxy_keywords):
            proxy_params.append(p)
        else:
            other_params.append(p)
    param_groups = []
    if other_params:
        param_groups.append({'params': other_params, 'lr': base_lr, 'weight_decay': weight_decay, 'betas': betas})
    if proxy_params:
        param_groups.append({'params': proxy_params, 'lr': base_lr * proxy_lr_factor,
                             'weight_decay': weight_decay, 'betas': betas})
    try:
        return torch.optim.AdamW(param_groups, fused=torch.cuda.is_available())
    except TypeError:
        return torch.optim.AdamW(param_groups)

def online_prewarm_stream(model: ROLT,
                          prewarm_loader: DataLoader,
                          val_loader: DataLoader,
                          device: torch.device,
                          prewarm_epochs: int = 6,
                          prewarm_lr: float = 1e-4,
                          prewarm_warmup_steps: int = 200,
                          grad_clip: float = 0.8,
                          val_every_steps: int = 200,
                          ckpt_path: str = './best_prewarm.pth',
                          use_ema: bool = True,
                          ema_beta: float = 0.995,
                          teacher_update_every: int = 16,
                          kd_alpha: float = 0.08,
                          kd_start_step: int = 400,
                          prewarm_kd: bool = False,
                          proxy_lr_factor: float = 1.3,
                          core_dim: Optional[int] = None,
                          memory_bank=None, mem_enable: bool = True, mem_topk: int = 2, mem_ctx_plus_fut: bool = True,
                          mem_injection: str = 'kv',
                          raf_impl: str = 'kv',
                          lookback_len: int = 0,
                          pred_len: int = 0,
                          mem_update_during_prewarm: bool = True,
                          td_alpha: float = 0.0,
                          args=None,
                          mem_shortlist=32,):
    _had_bypass = None
    try:
        if mem_enable and (memory_bank is not None):
            _had_bypass = getattr(memory_bank, 'bypass_filter', False)
            memory_bank.set_bypass_filter(True)
    except Exception:
        _had_bypass = None

    model.train()
    optimizer = build_adamw_with_proxy_groups(model, base_lr=prewarm_lr, weight_decay=0.05,
                                              proxy_lr_factor=proxy_lr_factor, betas=(0.9, 0.95))
    scaler = GradScaler(enabled=torch.cuda.is_available())

    total_steps = len(prewarm_loader) * prewarm_epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=max(100, total_steps))

    teacher = PeriodicTeacher(model, update_every=teacher_update_every) if (teacher_update_every and teacher_update_every>0) else None
    has_val = (val_loader is not None)
    best_val = float('inf')
    step = 0
    t0 = time.time()

    model._memdbg_phase = "prewarm"

    for epoch in range(prewarm_epochs):
        epoch_loss = []
        for i, (x, y) in enumerate(prewarm_loader):
            x = x.to(device)
            y = y.to(device)

            if prewarm_warmup_steps > 0 and step < prewarm_warmup_steps:
                warmup_scale = float(step + 1) / float(max(1, prewarm_warmup_steps))
                for g in optimizer.param_groups:
                    g['lr'] = prewarm_lr * warmup_scale

            mem_tok_tensor, mem_mask = None, None
            if mem_enable and (memory_bank is not None) and (mem_injection == 'kv'):
                mem_tok_tensor, mem_mask = model.build_retrieval_token(
                    x, memory_bank, topk=mem_topk, shortlist=mem_shortlist
                )

            # === 计算损失 ===
            with autocast('cuda', enabled=torch.cuda.is_available()):
                y_hat = model(
                    x,
                    mem_kv_tokens=mem_tok_tensor,
                    mem_mask=mem_mask,
                    mem_injection=('kv' if mem_tok_tensor is not None else 'none')
                )
                y_core = _take_core(y, core_dim)
                yhat_core = _take_core(y_hat, core_dim)
                loss = F.mse_loss(yhat_core, y_core)

                if hasattr(args, 'pool_col_lambda') and args.pool_col_lambda > 0:
                    fn = getattr(model, 'get_landmark_aux_loss', None)
                    if not callable(fn) and hasattr(model, 'base'):
                        fn = getattr(model.base, 'get_landmark_aux_loss', None)
                    if callable(fn):
                        loss = loss + args.pool_col_lambda * fn()

                if (kd_alpha and kd_alpha > 0 and (teacher is not None)):
                    with torch.no_grad():
                        y_teacher = get_teacher_pred(teacher, model, x, mem_kv_tokens=mem_tok_tensor, mem_mask=mem_mask,
                                                     mem_injection='kv')
                    if y_teacher is not None:
                        loss = loss + kd_alpha * F.mse_loss(yhat_core, _take_core(y_teacher, core_dim))

            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if teacher is not None:
                teacher.maybe_update(model, step)
            # --- 记忆写入 ---
            if mem_enable and (memory_bank is not None) and mem_update_during_prewarm:
                x_np = x.detach().cpu().numpy()
                y_np = y.detach().cpu().numpy() if mem_ctx_plus_fut else np.zeros(
                    (x_np.shape[0], pred_len, x_np.shape[2]), dtype=np.float32)
                memory_bank.add_batch(x_np, y_np)

            epoch_loss.append(loss.item())
            step += 1
            if not (prewarm_warmup_steps > 0 and step < prewarm_warmup_steps):
                scheduler.step()

        # === End of Epoch Validation ===

        if has_val:
            val_mae, val_mse, _ = evaluate(
                model, val_loader, device, drop_cache=True,
                memory_bank=None, mem_use=False
            )

            if val_mse < best_val:
                best_val = val_mse
                torch.save({'model': model.state_dict()}, ckpt_path)
            model.train()

    prewarm_time = time.time() - t0

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device)['model'])

    if hasattr(model, 'reset_all_caches'):
        model.reset_all_caches()

    try:
        if mem_enable and (memory_bank is not None) and (_had_bypass is not None):
            memory_bank.set_bypass_filter(_had_bypass)
    except Exception:
        pass

    return len(prewarm_loader.dataset) * prewarm_epochs, step, best_val, prewarm_time

class OnlineTrainState:
    def __init__(self, model: nn.Module, args):
        self.optimizer = build_adamw_with_proxy_groups(
            model, base_lr=args.online_lr, weight_decay=0.05,
            proxy_lr_factor=args.proxy_lr_factor, betas=(0.9, 0.95)
        )
        self.scaler = GradScaler(enabled=torch.cuda.is_available())
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1000, max(1, args.eval_every_steps if args.eval_every_steps>0 else 1000) * 20)
        )
        self.teacher = PeriodicTeacher(model, update_every=getattr(args, 'teacher_update_every', 16))
        self.global_step = 0
        self.last_refresh_step = -10 ** 9
        self.cached_w = None
        self.t_online_start = time.time()

def streaming_train_loop(model: ROLT,
                         stream_gen,
                         data_stream: DataStreamETT,
                         test_loader: DataLoader,
                         device: torch.device,
                         scaler_norm: Optional[StandardScalerTorch],
                         warmup_steps: int,
                         online_lr: float = 2e-5,
                         online_warmup_steps: int = 400,
                         grad_clip: float = 0.8,
                         ema_beta: float = 0.995,
                         min_refresh_gap: int = 48,
                         kd_alpha: float = 0.08,
                         kd_start_step: int = 400,
                         proxy_lr_factor: float = 1.3,
                         core_dim: Optional[int] = None,
                         eval_every_steps: int = 500,
                         final_flush: bool = True,
                         memory_bank=None, mem_enable: bool = True, mem_topk: int = 2, mem_ctx_plus_fut: bool = True,
                         mem_injection: str = 'kv',
                         raf_impl: str = 'kv',
                         lookback_len: int = 0,
                         pred_len: int = 0,
                         e_patch_pool: str = 'mean',
                         e_patch_tanh: bool = False,
                         slow_every: int = 400, slow_bs: int = 16, td_alpha: float = 0.05, td_chunk: int = 16,
                         state: 'OnlineTrainState' = None,
                         replay_iters: int = 1,
                         mem_shortlist=32,
                         args=None):
    model.train()
    assert state is not None, "streaming_train_loop now expects an OnlineTrainState instance"

    optimizer = state.optimizer
    scaler = state.scaler
    scheduler = state.scheduler
    teacher = state.teacher

    step = state.global_step
    last_refresh_step = state.last_refresh_step
    cached_w = state.cached_w

    seg_t0 = time.time()

    do_fast = not bool(getattr(args, 'no_fast', False)) if args is not None else True

    checkpoints_rows = []

    def _eval_checkpoint():
        model.eval()
        old = getattr(model, "_memdbg_phase", "NA")
        model._memdbg_phase = "test"

        def _eval_checkpoint():
            model.eval()
            old = getattr(model, "_memdbg_phase", "NA")
            model._memdbg_phase = "test"

            mae_norm, mse_norm, _ = evaluate(
                model, test_loader, device, drop_cache=True,
                core_dim=core_dim,
                memory_bank=memory_bank, mem_use=True, mem_topk=mem_topk,
                mem_ctx_plus_fut=mem_ctx_plus_fut, mem_injection=mem_injection,
                raf_impl=raf_impl,
                mem_shortlist=mem_shortlist,
            )

            checkpoints_rows.append({
                'step': step,
                'mae_norm': float(mae_norm),
                'mse_norm': float(mse_norm),
            })

            model._memdbg_phase = old
            model.train()

    model._memdbg_phase = "online"
    for x, y in stream_gen:
        x = x.to(device)
        y = y.to(device)

        did_backward = False
        slow_did_update = False
        loss = None

        if online_warmup_steps > 0 and step < online_warmup_steps:
            warmup_scale = float(step + 1) / float(max(1, online_warmup_steps))
            for g in optimizer.param_groups:
                g['lr'] = online_lr * warmup_scale

        # === 记忆检索 ===
        mem_tok_tensor, mem_mask = None, None
        x_input = x
        if mem_enable and (memory_bank is not None):
            if mem_injection == 'concat':
                x_input = build_input_concat_from_bank(
                    x, memory_bank, topk=mem_topk, pred_len=pred_len, concat_mode=True
                )
                mem_tok_tensor, mem_mask = None, None
            elif mem_injection == 'kv':
                mem_tok_tensor, mem_mask = model.build_retrieval_token(
                    x, memory_bank, topk=mem_topk, shortlist=mem_shortlist
                )

        B = x.shape[0]
        L = int(lookback_len)
        Fh = int(pred_len)
        Bt = torch.cat([x, y], dim=1)

        did_backward = False
        if do_fast:
            td_chunk = int(td_chunk) if td_chunk is not None else 16
            td_chunk = max(1, min(td_chunk, Fh))

            with autocast('cuda', enabled=torch.cuda.is_available()):
                loss_logged = 0.0
                yS_cur = None
                mem_tok_cur = None
                mem_mask_cur = None
                X_cur = None

                # --- NEW: sample s instead of enumerating all (sample fraction < 1/3) ---
                s_frac = float(args.s_frac)
                n_samp = max(1, int(math.floor(Fh * s_frac)))
                s_perm = torch.randperm(Fh, device=device)[:n_samp]
                s_all = s_perm.sort().values.tolist()

                core_size = int(_take_core(y, core_dim).shape[-1])
                s_tensor_all = torch.tensor(s_all, device=device, dtype=torch.long)
                total_den = float(core_size * B * torch.sum((Fh - s_tensor_all)).item())

                for p0 in range(0, len(s_all), td_chunk):
                    s_list = s_all[p0:p0 + td_chunk]

                    X_mask = torch.cat([Bt[:, s:s + L, :] for s in s_list], dim=0)

                    Y_pad = []
                    for s in s_list:
                        y_part = Bt[:, L + s:L + Fh, :]
                        if y_part.shape[1] < Fh:
                            pad = torch.zeros((B, Fh - y_part.shape[1], y_part.shape[2]),
                                              device=device, dtype=y_part.dtype)
                            y_part = torch.cat([y_part, pad], dim=1)
                        Y_pad.append(y_part)
                    Y_pad = torch.cat(Y_pad, dim=0)

                    idx_i = torch.arange(Fh, device=device)
                    s_tensor = torch.tensor(s_list, device=device, dtype=torch.long)
                    mask2d = (idx_i[None, :] < (Fh - s_tensor[:, None])).to(dtype=Y_pad.dtype)
                    mask_flat = mask2d.repeat_interleave(B, dim=0).unsqueeze(-1)

                    mem_tok_mask, mem_mask_mask = None, None
                    if mem_enable and (memory_bank is not None) and (mem_injection == 'kv'):
                        mem_tok_mask, mem_mask_mask = model.build_retrieval_token(
                            X_mask, memory_bank, topk=mem_topk, shortlist=mem_shortlist
                        )

                    y_hat_mask = model(
                        X_mask,
                        mem_kv_tokens=mem_tok_mask,
                        mem_mask=mem_mask_mask,
                        mem_injection=('kv' if mem_tok_mask is not None else 'none')
                    )

                    # ---- masked MSE for this chunk ----
                    yhat_core = _take_core(y_hat_mask, core_dim)
                    ypad_core = _take_core(Y_pad, core_dim)

                    num = (((yhat_core - ypad_core) ** 2) * mask_flat).sum()
                    den_chunk = float(mask_flat.sum().item() * core_size)
                    w = den_chunk / total_den
                    loss_chunk = (num / max(den_chunk, 1.0)) * w

                    # ---- KD: only on s == 0 block ----
                    if (teacher is not None) and (kd_alpha and kd_alpha > 0) and (0 in s_list):
                        i0 = s_list.index(0)
                        a, b = i0 * B, (i0 + 1) * B

                        X0 = X_mask[a:b]
                        mem_tok0 = mem_tok_mask[a:b] if (mem_tok_mask is not None) else None
                        mem_msk0 = mem_mask_mask[a:b] if (mem_mask_mask is not None) else None

                        with torch.no_grad():
                            yT0 = get_teacher_pred(
                                teacher, model, X0,
                                mem_kv_tokens=mem_tok0,
                                mem_mask=mem_msk0,
                                mem_injection=('kv' if (mem_tok0 is not None) else 'none')
                            )

                        if yT0 is not None:
                            yS0 = y_hat_mask[a:b]
                            loss_chunk = loss_chunk + kd_alpha * F.mse_loss(
                                _take_core(yS0, core_dim),
                                _take_core(yT0, core_dim)
                            )

                    scaler.scale(loss_chunk).backward()
                    did_backward = True

                    loss_logged += float(loss_chunk.detach().item())

                    if (yS_cur is None) and (0 in s_list):
                        i0 = s_list.index(0)
                        a, b = i0 * B, (i0 + 1) * B
                        yS_cur = y_hat_mask[a:b]
                        mem_tok_cur = mem_tok_mask[a:b] if (mem_tok_mask is not None) else None
                        mem_mask_cur = mem_mask_mask[a:b] if (mem_mask_mask is not None) else None
                        X_cur = X_mask[a:b]

                loss = torch.tensor(loss_logged, device=device, dtype=torch.float32)

                # ---- optional landmark aux loss ----
                if hasattr(args, 'pool_col_lambda') and args.pool_col_lambda > 0:
                    fn = getattr(model, 'get_landmark_aux_loss', None)
                    if not callable(fn) and hasattr(model, 'base'):
                        fn = getattr(model.base, 'get_landmark_aux_loss', None)
                    if callable(fn):
                        loss = loss + args.pool_col_lambda * fn()

            if loss.requires_grad:
                if not did_backward:
                    scaler.scale(loss).backward()
                    did_backward = True

        # === write to memory (maturity handled inside TriStageMemory via pending_cap=F) ===
        if mem_enable and (memory_bank is not None):
            x_np = x.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy() if mem_ctx_plus_fut else np.zeros(
                (x_np.shape[0], pred_len, x_np.shape[2]), dtype=np.float32
            )
            memory_bank.add_batch(x_np, y_np)

        # === optimizer step (single step per online t) ===
        if did_backward:
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        else:
            optimizer.zero_grad(set_to_none=True)

        # === Slow Stream Replay (history-only) ===
        if (slow_every > 0) and (step % slow_every == 0) and (memory_bank is not None):
            n_hist = int(getattr(memory_bank, 'hist_size', 0))
            X_hist_gpu = getattr(memory_bank, 'hist_X_gpu', None)
            Y_hist_gpu = getattr(memory_bank, 'hist_Y_gpu', None)
            if n_hist > 0 and (X_hist_gpu is not None) and (Y_hist_gpu is not None):
                for _ in range(max(1, int(replay_iters))):
                    n_hist = int(getattr(memory_bank, 'hist_size', 0))
                    if n_hist <= 0:
                        break
                    cap_take = max(1, n_hist // 4)
                    take = min(int(slow_bs), cap_take)
                    idxs = torch.randint(low=0, high=n_hist, size=(take,), device=device)

                    x_slow = X_hist_gpu.index_select(0, idxs).to(device=device, dtype=x.dtype, non_blocking=True)
                    y_slow_true = Y_hist_gpu.index_select(0, idxs).to(device=device, dtype=y.dtype, non_blocking=True)

                    mem_tok_s, mem_mask_s = None, None
                    if mem_enable and (mem_injection == 'kv'):
                        with torch.no_grad():
                            mem_tok_s, mem_mask_s = model.build_retrieval_token(
                                x_slow, memory_bank, topk=mem_topk, shortlist=mem_shortlist
                            )

                    with autocast('cuda', enabled=torch.cuda.is_available()):
                        y_slow_pred = model(
                            x_slow,
                            mem_kv_tokens=mem_tok_s,
                            mem_mask=mem_mask_s,
                            mem_injection=('kv' if mem_tok_s is not None else 'none')
                        )

                        y_slow_core = _take_core(y_slow_true, core_dim)
                        y_slowhat_core = _take_core(y_slow_pred, core_dim)
                        L_sup = F.mse_loss(y_slowhat_core, y_slow_core)

                        L_KD = torch.zeros_like(L_sup)
                        if (teacher is not None) and (kd_alpha and kd_alpha > 0):
                            with torch.no_grad():
                                yT_slow = get_teacher_pred(
                                    teacher, model, x_slow,
                                    mem_kv_tokens=mem_tok_s,
                                    mem_mask=mem_mask_s,
                                    mem_injection=('kv' if mem_tok_s is not None else 'none')
                                )
                            if yT_slow is not None:
                                L_KD = F.mse_loss(y_slowhat_core, _take_core(yT_slow, core_dim))

                        slow_loss = L_sup + kd_alpha * L_KD

                        if hasattr(args, 'pool_col_lambda') and args.pool_col_lambda > 0:
                            fn = getattr(model, 'get_landmark_aux_loss', None)
                            if not callable(fn) and hasattr(model, 'base'):
                                fn = getattr(model.base, 'get_landmark_aux_loss', None)
                            if callable(fn):
                                slow_loss = slow_loss + args.pool_col_lambda * fn()

                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(slow_loss).backward()
                    scaler.unscale_(optimizer)
                    if grad_clip and grad_clip > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), max(1.5, grad_clip))
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                    if (loss is not None) and isinstance(loss, torch.Tensor):
                        loss = loss + slow_loss.detach()
        if not (online_warmup_steps > 0 and step < online_warmup_steps):
            scheduler.step()

        step += 1
        if eval_every_steps and (step % eval_every_steps == 0):
            _eval_checkpoint()

        if teacher is not None:
            teacher.maybe_update(model, step)

    # === Final Flush (保持原样) ===
    if final_flush:
        for x, y in data_stream.flush():
            x = x.to(device)
            y = y.to(device)

            mem_tok_tensor, mem_mask = None, None
            if mem_enable and (memory_bank is not None):
                mem_tok_tensor, mem_mask = model.build_retrieval_token(
                    x, memory_bank, topk=mem_topk, shortlist=mem_shortlist
                )

            with autocast('cuda', enabled=torch.cuda.is_available()):
                y_hat = model(
                    x, mem_kv_tokens=mem_tok_tensor, mem_mask=mem_mask,
                    mem_injection=('kv' if mem_tok_tensor is not None else 'none')
                )
                loss = F.mse_loss(_take_core(y_hat, core_dim), _take_core(y, core_dim))

                if hasattr(args, 'pool_col_lambda') and args.pool_col_lambda > 0:
                    fn = getattr(model, 'get_landmark_aux_loss', None)
                    if not callable(fn) and hasattr(model, 'base'):
                        fn = getattr(model.base, 'get_landmark_aux_loss', None)
                    if callable(fn):
                        loss = loss + args.pool_col_lambda * fn()

            if not did_backward:
                scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            if teacher is not None:
                teacher.maybe_update(model, step)

            if mem_enable and (memory_bank is not None):
                x_np = x.detach().cpu().numpy()
                y_np = y.detach().cpu().numpy()
                memory_bank.add_batch(x_np, y_np)

    steps_used = step
    seg_time = time.time() - seg_t0

    state.global_step = step
    state.last_refresh_step = last_refresh_step
    state.cached_w = cached_w

    return [], checkpoints_rows, step, seg_time, state

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--debug_mem', action='store_true', default=False)
    parser.set_defaults(q_expand=False)
    parser.add_argument('--no-q-expand', dest='q_expand', action='store_false')

    parser.set_defaults(q_expand_first_layer_only=True)
    parser.add_argument('--q-expand-all-layers', dest='q_expand_first_layer_only', action='store_false',help='Apply Q-expansion to every layer (not only the first).')

    parser.add_argument('--dataset', type=str, default='ETTh2',help='Dataset name (used only for default path if --data_path is not provided). '
                             'E.g., ETTh2, ETTh1, ETTm1, ETTm2, Weather, Solar, PEMS04, CSI300, NASDAQ100')
    parser.add_argument('--data_path', type=str, default='')

    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--online_batch_size', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--val_ratio', type=float, default=0.0)
    parser.add_argument('--test_ratio', type=float, default=0.1)
    parser.add_argument('--use_calendar', action='store_true', default=True)
    parser.add_argument('--time_freq', type=str, default='H',choices=['H', '30min', '15min', '10min', 'D', 'M'])
    parser.add_argument('--time_feats', type=str, default='hod,dow,doy')
    parser.add_argument('--stream_chunk_rows', type=int, default=1024)
    parser.add_argument('--scaler_mode', type=str, default='fixed_train', choices=['fixed_train', 'running'])
    parser.add_argument('--prewarm_online', action='store_true', default=True)
    parser.add_argument('--prewarm_pct', type=float, default=0.20)
    parser.set_defaults(val_ratio=0.0, test_ratio=0.10)
    parser.add_argument('--prewarm_lr', type=float, default=1e-3)
    parser.add_argument('--prewarm_warmup_steps', type=int, default=100)
    parser.add_argument('--prewarm_val_every_steps', type=int, default=300)
    parser.add_argument('--skip_seen_after_prewarm', action='store_true', default=True)
    # 在线训练
    parser.add_argument('--online_train', action='store_true', default=True)
    parser.add_argument('--online_lr', type=float, default=1e-5)
    parser.add_argument('--online_warmup_steps', type=int, default=100)
    parser.add_argument('--grad_clip', type=float, default=0.8)
    parser.add_argument('--use_ema', action='store_true', default=False)
    parser.add_argument('--teacher_update_every', type=int, default=16)
    parser.add_argument('--ema_beta', type=float, default=0.996)
    parser.add_argument('--eval_every_steps', type=int, default=600)
    parser.add_argument('--result_dir', type=str, default='./results')

    # 模型与序列长度（ETTh2 默认 pred_len=96）
    parser.add_argument('--lookback_len', type=int, default=96)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--depth', type=int, default=4)
    parser.add_argument('--dim', type=int, default=192)
    parser.add_argument('--dim_head', type=int, default=32)
    parser.add_argument('--heads', type=int, default=6)
    parser.add_argument('--attn_dropout', type=float, default=0.05)
    parser.add_argument('--ff_mult', type=float, default=4.0)
    parser.add_argument('--ff_dropout', type=float, default=0.05)
    parser.add_argument('--num_mem_tokens', type=int, default=0)
    parser.add_argument('--num_residual_streams', type=int, default=4)
    parser.add_argument('--num_landmarks', type=int, default=18)
    parser.add_argument('--pinv_iterations', type=int, default=6)
    parser.add_argument('--residual_conv_kernel', type=int, default=33)
    parser.add_argument('--proxy_ema', type=float, default=0.995)
    parser.add_argument('--learned_value_residual_mix', action='store_true', default=False)
    parser.add_argument('--use_revin', action='store_true', default=False)
    parser.add_argument('--use_patching', action='store_true', default=True)
    parser.add_argument('--patch_len', type=int, default=24)
    parser.add_argument('--patch_stride', type=int, default=12)
    parser.add_argument('--temperature', type=float, default=1.5)
    parser.add_argument('--linear_former', type=str, default='ours',choices=['ours', 'lola'])
    parser.add_argument('--ridge_lambda', type=float, default=1e-4)
    parser.add_argument('--landmark_no_pinv', action='store_true', default=True)
    parser.add_argument('--diverseize_proxies', action='store_true', default=True)
    parser.add_argument('--learned_landmarks', action='store_true', default=False)

    # ===== NEW: token-gated pooling (WZ) for landmarks =====
    parser.add_argument('--landmark_pool', type=str, default='softmax_procrustes',choices=['procrustes', 'softmax_procrustes', 'gated', 'token_gate', 'uniform'],)
    parser.add_argument('--pool_orth', action='store_true', default=True)
    parser.add_argument('--pool_orth_method', type=str, default='ns', choices=['qr', 'ns', 'cayley'])
    parser.add_argument('--pool_orth_ns_iters', type=int, default=6)
    parser.add_argument('--pool_col_lambda', type=float, default=0.1)
    parser.add_argument('--pool_col_rho', type=float, default=2.0)
    parser.add_argument('--pool_col_kappa', type=float, default=0.0)
    parser.add_argument('--pool_l1_lambda', type=float, default=0.0)
    parser.add_argument('--warmup_steps', type=int, default=0)
    parser.add_argument('--eval_drop_cache', action='store_true', default=True)
    parser.add_argument('--kd_alpha', type=float, default=0.1)
    parser.add_argument('--kd_start_step', type=int, default=400)
    parser.add_argument('--prewarm_kd', action='store_true', default=False)
    parser.add_argument('--proxy_lr_factor', type=float, default=1.3)
    parser.add_argument('--mem_enable', action='store_true', default=True)
    parser.add_argument('--mem_topk', type=int, default=1)
    parser.add_argument('--mem_hist_cap', type=int, default=300)
    parser.add_argument('--replay_iters', type=int, default=1)
    parser.add_argument('--mem_sigma_init', type=float, default=0.5)
    parser.add_argument('--mem_ctx_plus_fut', action='store_true', default=True)
    parser.add_argument('--mem_use_in_test', action='store_true', default=True)
    parser.add_argument('--concat_mem_keep', type=int, default=32)
    parser.add_argument("--mem_shortlist", type=int, default=32)
    parser.add_argument('--slow_every', type=int, default=1)
    parser.add_argument('--slow_bs', type=int, default=16)
    parser.add_argument('--td_alpha', type=float, default=0.03)
    parser.add_argument('--s_frac', type=float, default=0.05)
    parser.add_argument('--td_chunk', type=int, default=16)
    parser.add_argument('--mem_prefill_stride', type=int, default=16)
    parser.add_argument('--mem_dist', type=str, default='raf', choices=['raf', 'l2', 'cos'])
    parser.add_argument('--mem_injection', type=str, default='kv', choices=['kv', 'concat'])
    parser.add_argument('--raf_impl', type=str, default='kv', choices=['kv'])
    parser.add_argument('--raf_w_dir', type=float, default=1.0)
    parser.add_argument('--raf_w_mag', type=float, default=1.0)
    parser.add_argument('--raf_max_shift', type=int, default=0)
    parser.add_argument('--e_patch_pool', type=str, default='mean', choices=['mean', 'last', 'max'])
    parser.add_argument('--e_patch_tanh', action='store_true', default=False)
    parser.add_argument('--online_segments', type=int, default=10)
    parser.add_argument('--plot_online_curves', action='store_true', default=True)
    parser.add_argument('--lambda_fast', type=float, default=0.3)
    args = parser.parse_args()

    args.data_path = resolve_data_path(args.dataset, args.data_path)
    if not os.path.exists(args.data_path):
        raise FileNotFoundError(f"[DATA] data_path not found: {args.data_path}")
    # === linear-former (ours only) ===
    if str(args.linear_former).lower() not in ('ours','lola'):
        raise ValueError("Only --linear_former ours/lola are supported.")
        if DEBUG_MEM and not __dbg_once_flags.get(tag, False):
            __dbg_once_flags[tag] = True

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    root_dir = os.path.abspath(args.result_dir)
    run_dir = os.path.join(root_dir, f'ETTh2_pred{args.pred_len}_{args.linear_former}_{now_str()}')
    ensure_dir(run_dir)

    t_all0 = time.time()
    args.data_path = _check_data_path(args.data_path)
    train_raw, val_raw, test_raw, num_variates, core_dim = load_ETTh2_splits(
        args.data_path, args.val_ratio, args.test_ratio, use_calendar_ignored=args.use_calendar
    )

    if args.use_calendar:
        orig_D = int(num_variates)
        train_raw, val_raw, test_raw, add_dim = attach_time_features(
            train_raw, val_raw, test_raw,
            time_feats=args.time_feats,
            time_freq=args.time_freq
        )
        num_variates = int(train_raw.shape[1])
        core_dim = orig_D

    if args.use_patching:
        assert args.lookback_len >= args.patch_len, "lookback_len 必须 >= patch_len"
        npv = (args.lookback_len - args.patch_len) // args.patch_stride + 1
    else:
        npv = 1
    N_tokens = num_variates * npv + (args.num_mem_tokens if args.num_mem_tokens > 0 else 0)
    recommended_m = max(16, min(64, max(1, N_tokens // 4)))

    m_user = args.num_landmarks
    if m_user <= 0 or m_user >= N_tokens:
        m_user = min(recommended_m, max(1, N_tokens - 1))
    if args.landmark_no_pinv and (m_user > args.dim_head):
        m_user = args.dim_head
    args.num_landmarks = m_user

    L_eff = (2 * args.lookback_len + args.pred_len) if (args.raf_impl == 'concat') else args.lookback_len

    base_model = ROLT(
        num_variates=num_variates,
        lookback_len=L_eff,
        depth=args.depth,
        dim=args.dim,
        num_tokens_per_variate=1,
        pred_length=args.pred_len,
        dim_head=args.dim_head,
        heads=args.heads,
        attn_dropout=args.attn_dropout,
        ff_mult=args.ff_mult,
        ff_dropout=args.ff_dropout,
        num_mem_tokens=args.num_mem_tokens,
        num_residual_streams=args.num_residual_streams,
        flash_attn=False,
        num_landmarks=args.num_landmarks,
        learned_landmarks=args.learned_landmarks,
        landmark_pool=args.landmark_pool,
        pool_orth=args.pool_orth,
        pool_orth_method=args.pool_orth_method,
        pool_orth_ns_iters=args.pool_orth_ns_iters,
        pool_col_lambda=args.pool_col_lambda,
        pool_col_rho=args.pool_col_rho,
        pool_col_kappa=args.pool_col_kappa,
        pool_l1_lambda=args.pool_l1_lambda,
        pinv_iterations=args.pinv_iterations,
        residual_conv_kernel=args.residual_conv_kernel,
        proxy_ema=args.proxy_ema,
        learned_value_residual_mix=args.learned_value_residual_mix,
        use_reversible_instance_norm=args.use_revin,
        use_patching=args.use_patching,
        patch_len=args.patch_len,
        patch_stride=args.patch_stride,
        temperature=args.temperature,
        ridge_lambda=args.ridge_lambda,
        landmark_no_pinv=args.landmark_no_pinv,
        diverseize_proxies=args.diverseize_proxies,
        q_expand=args.q_expand,
        q_expand_first_layer_only=args.q_expand_first_layer_only,

        linear_former=args.linear_former,

    ).to(device)

    class ModelWithReturnPred(nn.Module):
        def __init__(self, base, mem_kv_in_dim=None, model_dim=None):
            super().__init__()
            self.base = base
            self._model_dim = model_dim or getattr(base, 'dim', None)
            if mem_kv_in_dim is not None and self._model_dim is not None:
                self.mem_adapter = nn.Linear(mem_kv_in_dim, self._model_dim, bias=False)
                nn.init.xavier_uniform_(self.mem_adapter.weight)
                self.mem_adapter.to(next(base.parameters()).device)
            else:
                self.mem_adapter = None

            self.lookback_len = int(getattr(base, 'lookback_len', None))
            self.pred_length = getattr(base, 'pred_length', None)
            self.num_variates = int(getattr(base, 'num_variates', None))

            _pl = self.pred_length
            if isinstance(_pl, (list, tuple)):
                _pl = _pl[0]
            import numpy as _np
            import torch as _torch
            if _torch.is_tensor(_pl):
                _pl = int(_pl.item())
            elif isinstance(_pl, _np.generic):
                _pl = int(_pl.item())
            else:
                _pl = int(_pl)
            self.pred_length = _pl
            pred_steps = _pl

            L = int(self.lookback_len)
            D = int(self.num_variates)
            dm = int(self._model_dim)

            self.Wq = nn.Linear(L * D, dm, bias=False)
            self.Wk = nn.Linear(L * D, dm, bias=False)
            self.Wv = nn.Linear(pred_steps * D, dm, bias=False)
            nn.init.xavier_uniform_(self.Wq.weight)
            nn.init.xavier_uniform_(self.Wk.weight)
            nn.init.xavier_uniform_(self.Wv.weight)

            # ---- Memory retrieval debug stats (NO behavior change; gated by env vars) ----
            self._memdbg_enabled = os.environ.get("MEMDBG", "1") == "1"
            try:
                self._memdbg_every = int(os.environ.get("MEMDBG_EVERY", "200"))
            except Exception:
                self._memdbg_every = 500
            self._memdbg_step = 0
            self._memdbg_state = {
                'calls': 0,
                'top1_hist': 0,
                'top1_none': 0,
                'top1_changed': 0,
                'topk_changed': 0,
                'prev_top1': None,
                'prev_topk': None,
                'last_print': 0,
            }


        @torch.no_grad()
        def build_retrieval_token(self, x: torch.Tensor, memory_bank, topk: int = 3, shortlist: int = 64):
            device = x.device
            dtype = x.dtype
            B, L, D = x.shape
            dm = int(self._model_dim)

            if getattr(self, '_memdbg_enabled', False):
                self._memdbg_step += 1

            q = self.Wq(x.reshape(B, L * D))
            q = F.normalize(q, dim=-1)

            n_hist = int(getattr(memory_bank, 'hist_size', 0))
            if n_hist > 0 and getattr(memory_bank, 'hist_X_gpu', None) is not None:
                X_hist = memory_bank.hist_X_gpu[:n_hist].to(device=device, dtype=dtype, non_blocking=True)
                Y_hist = memory_bank.hist_Y_gpu[:n_hist].to(device=device, dtype=dtype, non_blocking=True)
            else:
                X_hist, Y_hist = None, None

            if X_hist is None:
                mem_tok = torch.zeros(B, 1, dm, device=device, dtype=dtype)
                mem_mask = torch.zeros(B, 1, device=device, dtype=torch.bool)
                return mem_tok, mem_mask

            X_all = X_hist
            Y_all = Y_hist

            cache = getattr(memory_bank, "_kv_cache", None)
            cache_n = getattr(memory_bank, "_kv_cache_n", -1)
            cache_dev = getattr(memory_bank, "_kv_cache_dev", None)
            cache_dtype = getattr(memory_bank, "_kv_cache_dtype", None)

            need_rebuild = (
                    cache is None
                    or int(cache_n) != int(X_all.size(0))
                    or cache_dev != str(device)
                    or cache_dtype != str(dtype)
            )

            if need_rebuild:
                K_all = self.Wk(X_all.reshape(X_all.size(0), -1))
                V_all = self.Wv(Y_all.reshape(Y_all.size(0), -1))
                K_all = F.normalize(K_all, dim=-1)

                memory_bank._kv_cache = (K_all.detach(), V_all.detach())
                memory_bank._kv_cache_n = int(X_all.size(0))
                memory_bank._kv_cache_dev = str(device)
                memory_bank._kv_cache_dtype = str(dtype)
            else:
                K_all, V_all = cache

            mem_tok = torch.zeros(B, 1, dm, device=device, dtype=dtype)
            mem_mask = torch.ones(B, 1, device=device, dtype=torch.bool)
            scale = float(dm) ** -0.5

            for b in range(B):
                sim = (K_all @ q[b].unsqueeze(-1)).squeeze(-1) * scale

                if shortlist and 0 < shortlist < sim.numel():
                    idxS = torch.topk(sim, k=shortlist).indices
                    sim_s, V_s = sim[idxS], V_all[idxS]
                else:
                    sim_s, V_s = sim, V_all

                k_take = min(topk, sim_s.numel())
                if k_take == 0:
                    mem_mask[b, 0] = False
                    continue

                idx = torch.topk(sim_s, k=k_take).indices

                if getattr(self, '_memdbg_enabled', False) and b == 0:
                    try:
                        st = self._memdbg_state
                        st['calls'] += 1
                        if shortlist and 0 < shortlist < sim.numel():
                            topk_global = idxS[idx].detach().cpu().tolist()
                            top1_global = int(topk_global[0]) if len(topk_global) > 0 else None
                        else:
                            topk_global = idx.detach().cpu().tolist()
                            top1_global = int(topk_global[0]) if len(topk_global) > 0 else None

                        if top1_global is None:
                            st['top1_none'] += 1
                        else:
                            st['top1_hist'] += 1

                        if st.get('prev_top1', None) is not None and top1_global is not None:
                            if int(top1_global) != int(st['prev_top1']):
                                st['top1_changed'] += 1
                        if st.get('prev_topk', None) is not None and topk_global is not None:
                            if set(topk_global) != set(st['prev_topk']):
                                st['topk_changed'] += 1

                        st['prev_top1'] = top1_global
                        st['prev_topk'] = topk_global

                        every = int(getattr(self, '_memdbg_every', 500))
                        step_i = int(getattr(self, '_memdbg_step', 0))
                        if every > 0 and step_i % every == 0 and st.get('last_print', -1) != step_i:
                            st['last_print'] = step_i
                            n_cand = int(X_all.size(0)) if hasattr(X_all, 'size') else int(n_hist)
                            pending_sz = len(getattr(memory_bank, 'pending', []))
                            hist_sz = int(n_hist)
                            calls = max(1, int(st['calls']))
                            p_hist = 100.0 * float(st['top1_hist']) / calls
                            p_chg = 100.0 * float(st['top1_changed']) / max(1, (calls - 1))
                            p_topk = 100.0 * float(st['topk_changed']) / max(1, (calls - 1))
                    except Exception as _e:
                        pass
                a = F.softmax(sim_s[idx], dim=0).unsqueeze(-1)
                r = (a * V_s[idx]).sum(dim=0)
                mem_tok[b, 0, :] = r

            return mem_tok, mem_mask

        # ========= 必须保留 forward 函数！(这是之前报错缺失的部分) =========
        def forward(self, x, targets=None, return_pred=False, **kwargs):
            mem_kv_tokens = kwargs.pop('mem_kv_tokens', None)
            mem_kv = kwargs.pop('mem_kv', None)
            mem_mask = kwargs.pop('mem_mask', None)
            inj_mode = kwargs.pop('mem_injection', 'kv')

            if inj_mode == 'kv':
                if mem_kv_tokens is not None:
                    if mem_kv_tokens.size(-1) != self._model_dim and self.mem_adapter is not None:
                        mem_kv_proj = self.mem_adapter(mem_kv_tokens)
                    else:
                        mem_kv_proj = mem_kv_tokens
                    kwargs['mem_kv'] = mem_kv_proj
                    kwargs['mem_mask'] = mem_mask

                elif mem_kv is not None:
                    if mem_kv.size(-1) != self._model_dim and self.mem_adapter is not None:
                        kwargs['mem_kv'] = self.mem_adapter(mem_kv)
                    else:
                        kwargs['mem_kv'] = mem_kv
                    kwargs['mem_mask'] = mem_mask

            return self.base(x, targets=targets, return_pred=return_pred, **kwargs)

        @torch.no_grad()
        def embed_seq(self, x: torch.Tensor, window: Optional[int] = None, pool: str = 'mean') -> torch.Tensor:
            assert x.dim() == 3, "embed_seq expects [B, L, D]"
            L = int(x.shape[1])
            W = min(L, int(window or getattr(self.base, 'lookback_len', L)))
            k_chunk = self.base.get_first_layer_k_chunk(x, window=W)
            if pool == 'last':
                E = k_chunk[:, -1, :, :]
            elif pool == 'max':
                E = k_chunk.amax(dim=1)
            else:
                E = k_chunk.mean(dim=1)
            return E

        @torch.no_grad()
        def encode_e_patch(self, x: torch.Tensor, pool: str = 'mean', apply_tanh: bool = True) -> torch.Tensor:
            k_chunk = self.base.get_first_layer_k_chunk(x, window=min(x.size(1),
                                                                      getattr(self.base, 'lookback_len', x.size(1))))
            if apply_tanh:
                k_chunk = k_chunk.tanh()
            if pool == 'last':
                E = k_chunk[:, -1, :, :]
            elif pool == 'max':
                E = k_chunk.amax(dim=1)
            else:
                E = k_chunk.mean(dim=1)
            return E

        @torch.no_grad()
        def encode_e_var(self, x: torch.Tensor) -> torch.Tensor:
            B, L, M = x.shape
            eps = 1e-6
            u = x / x.norm(dim=1, keepdim=True).clamp_min(eps)
            v_dir = u.mean(dim=1).abs()
            v_mag = (x.pow(2).sum(dim=1).sqrt().log1p())
            return torch.stack([v_dir, v_mag], dim=-1)

        def get_first_layer_k_chunk(self, *a, **kw):
            return self.base.get_first_layer_k_chunk(*a, **kw)

        def attn_modules(self, *a, **kw):
            return self.base.attn_modules(*a, **kw)

        def reset_all_caches(self, *a, **kw):
            fn = getattr(self.base, "reset_all_caches", None)
            if callable(fn):
                return fn(*a, **kw)

        def __getattr__(self, name):
            try:
                return super().__getattr__(name)
            except AttributeError:
                return getattr(self.base, name)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = ModelWithReturnPred(base_model, mem_kv_in_dim=None, model_dim=args.dim)
    model = model.to(device)

    setattr(model, 'lookback_len', args.lookback_len)
    setattr(model, 'pred_length', args.pred_len)
    setattr(model, 'num_variates', num_variates)

    # 让模型及其子模块都能读到 debug flag
    try:
        setattr(model, 'debug_mem', DEBUG_MEM)
        if hasattr(model, 'base'):
            setattr(model.base, 'debug_mem', DEBUG_MEM)
    except Exception:
        pass

    if args.concat_mem_keep is None or args.concat_mem_keep < 0:
        concat_mem_keep = max(8, int(round(0.25 * args.lookback_len)))
    else:
        concat_mem_keep = min(args.concat_mem_keep, args.lookback_len)
    setattr(model, 'concat_mem_keep', int(concat_mem_keep))

    scaler_data = StandardScalerTorch()
    scaler_eval = StandardScalerTorch()
    model.scaler_eval = scaler_eval
    try:
        npz_stats = np.load(args.data_path, allow_pickle=True)
        has_stats = {'mean', 'std'}.issubset(set(npz_stats.files))
    except Exception:
        has_stats = False

    if has_stats:
        provided_mean = np.array(npz_stats['mean']).astype(np.float32).reshape(1, -1)
        provided_std = np.array(npz_stats['std']).astype(np.float32).reshape(1, -1) + 1e-8

        m_check = train_raw.mean(axis=0)
        s_check = train_raw.std(axis=0)
        already_std = (np.all(np.abs(m_check) < 0.1) and np.all(np.abs(s_check - 1.0) < 0.2))

        if already_std:
            scaler_data.mean = np.zeros_like(provided_mean)
            scaler_data.std = np.ones_like(provided_std)
            scaler_eval.mean = provided_mean
            scaler_eval.std = provided_std
        else:
            scaler_data.mean = provided_mean
            scaler_data.std = provided_std
            scaler_eval.mean = provided_mean
            scaler_eval.std = provided_std
    else:
        scaler_data.fit(train_raw)
        scaler_eval.mean = scaler_data.mean
        scaler_eval.std = scaler_data.std

    # DataLoader 使用“训练用 scaler”
    val_loader, test_loader = make_val_test_loaders(
        val_raw, test_raw,
        args.lookback_len, args.pred_len,
        args.batch_size, args.num_workers,
        scaler_data
    )

    running_std = RunningStandardizer(dim=num_variates) if args.scaler_mode == 'running' else None
    fixed_scaler = scaler_data if args.scaler_mode == 'fixed_train' else None

    memory_bank = TriStageMemory(
        hist_cap=args.mem_hist_cap,
        F=args.pred_len,
        sigma_init=args.mem_sigma_init,
        dist=args.mem_dist,
        use_ctx_plus_fut=args.mem_ctx_plus_fut,
        pending_cap=args.pred_len,
        use_embedding=True,
        raf_w_dir=args.raf_w_dir,
        raf_w_mag=args.raf_w_mag,
        raf_max_shift=args.raf_max_shift
    )

    memory_bank.set_embedder(_raf_token_on_raw_np)

    best_ckpt_prewarm = os.path.join(run_dir, 'best_itransformer_ETTh2_prewarm.pth')
    train_time = 0.0

    data_stream = DataStreamETT(
        lookback_len=args.lookback_len,
        pred_len=args.pred_len,
        batch_size=args.online_batch_size,
        standardize_mode=args.scaler_mode,
        fixed_scaler=fixed_scaler,
        running_std=running_std,
        device=device,
        max_rows_kept=args.lookback_len + args.pred_len + 512
    )

    def stream_rows_generator(rows: np.ndarray, chunk: int):
        for i in range(0, len(rows), max(1, chunk)):
            yield rows[i:i + chunk]

    rows_iter = stream_rows_generator(train_raw, args.stream_chunk_rows)

    def make_stream_batch_iter(_rows_iter, include_final_flush: bool):
        def _gen():
            for new_rows in _rows_iter:
                for xb, yb in data_stream.feed(new_rows):
                    yield xb, yb
            if include_final_flush:
                for xb, yb in data_stream.flush():
                    yield xb, yb

        return _gen()

    L, H = args.lookback_len, args.pred_len
    train_windows = max(0, len(train_raw) - L - H + 1)
    prewarm_windows_limit = int(round(train_windows * (args.prewarm_pct / max(1e-6, 1.0 - args.test_ratio))))

    online_windows_limit = max(0, train_windows - prewarm_windows_limit)
    S_pre = max(0, prewarm_windows_limit + L + H - 1)
    S_pre = min(S_pre, len(train_raw))
    S_on = max(0, online_windows_limit + L + H - 1)

    N = max(1, int(args.online_segments))
    online_rows_full = train_raw[S_pre:S_pre + S_on]
    if N > len(online_rows_full):
        N = max(1, min(len(online_rows_full), 10))
    segments_rows = np.array_split(online_rows_full, N)

    if args.mem_enable:
        L, F_ = args.lookback_len, args.pred_len
        train_std = scaler_data.transform(train_raw)
        stride = max(1, int(args.mem_prefill_stride))

        prefill_rows = train_std[:S_pre]
        for s in range(0, len(prefill_rows) - L - F_ + 1, stride):
            Xs = prefill_rows[s:s + L]
            Ys = prefill_rows[s + L:s + L + F_] if args.mem_ctx_plus_fut else np.zeros((F_, train_std.shape[1]),
                                                                                       np.float32)
            memory_bank.add_complete_window(Xs, Ys)
        memory_bank.finalize_prefill()

    total_windows = max(0, len(train_raw) - L - H + 1)

    rows_iter_prewarm = stream_rows_generator(train_raw[:S_pre], args.stream_chunk_rows)
    rows_iter_online  = stream_rows_generator(train_raw[S_pre:S_pre + S_on], args.stream_chunk_rows)

    t_prewarm_total = 0.0
    t_online_total = 0.0
    train_time = 0.0
    ema_helper = None

    prewarm_data_raw = train_raw[:S_pre]

    if args.prewarm_online and (len(prewarm_data_raw) > args.lookback_len + args.pred_len):

        prewarm_data_norm = scaler_data.transform(prewarm_data_raw)

        prewarm_ds = ETTHWindowDataset(prewarm_data_norm, args.lookback_len, args.pred_len)

        prewarm_loader = DataLoader(prewarm_ds, batch_size=args.batch_size,
                                    shuffle=True, num_workers=args.num_workers, drop_last=True)

        consumed_windows, steps_used, best_val_mse, t_prewarm = online_prewarm_stream(
            model=model,
            prewarm_loader=prewarm_loader,
            val_loader=val_loader,
            device=device,
            prewarm_epochs=6,
            prewarm_lr=args.prewarm_lr,
            prewarm_warmup_steps=args.prewarm_warmup_steps,
            grad_clip=args.grad_clip,
            ckpt_path=best_ckpt_prewarm,
            use_ema=args.use_ema,
            ema_beta=args.ema_beta,
            teacher_update_every=args.teacher_update_every,
            kd_alpha=args.kd_alpha,
            kd_start_step=args.kd_start_step,
            prewarm_kd=args.prewarm_kd,
            proxy_lr_factor=args.proxy_lr_factor,
            core_dim=core_dim,
            memory_bank=memory_bank,
            mem_enable=args.mem_enable,
            mem_topk=args.mem_topk,
            mem_shortlist=args.mem_shortlist,
            mem_ctx_plus_fut=args.mem_ctx_plus_fut,
            mem_injection=args.mem_injection,
            raf_impl=args.raf_impl,
            lookback_len=args.lookback_len,
            pred_len=args.pred_len,
            mem_update_during_prewarm=True,
            td_alpha=args.td_alpha,
            args=args,
        )
        t_prewarm_total = t_prewarm
        train_time += t_prewarm

        # 5. 关键：预热后，如果需要在在线阶段“跳过”这些数据，这里要重置 data_stream

        data_stream = DataStreamETT(
            lookback_len=args.lookback_len,
            pred_len=args.pred_len,
            batch_size=args.batch_size,
            standardize_mode=args.scaler_mode,
            fixed_scaler=fixed_scaler,
            running_std=running_std,
            device=device,
            max_rows_kept=args.lookback_len + args.pred_len + 512
        )

    online_seg_metrics = []

    ema_helper = None
    online_state = OnlineTrainState(model, args)

    if args.online_train:
        for seg_idx, seg_rows in enumerate(segments_rows):
            # 本段数据的行迭代器
            rows_iter_seg = stream_rows_generator(seg_rows, args.stream_chunk_rows)

            include_final_flush = (seg_idx == len(segments_rows) - 1)

            # —— 训练本段 ——
            _, _, _, t_seg, online_state = streaming_train_loop(
                model=model,
                stream_gen=make_stream_batch_iter(rows_iter_seg, include_final_flush=include_final_flush),
                data_stream=data_stream,
                test_loader=test_loader,
                device=device,
                scaler_norm=scaler_eval,
                warmup_steps=args.warmup_steps,
                online_lr=args.online_lr,
                online_warmup_steps=args.online_warmup_steps,
                grad_clip=args.grad_clip,
                ema_beta=(args.ema_beta if args.use_ema else 0.0),
                kd_alpha=args.kd_alpha,
                kd_start_step=args.kd_start_step,
                proxy_lr_factor=args.proxy_lr_factor,
                core_dim=core_dim,
                eval_every_steps=0,
                final_flush=include_final_flush,
                memory_bank=memory_bank,
                mem_enable=args.mem_enable,
                mem_topk=args.mem_topk,
                mem_ctx_plus_fut=args.mem_ctx_plus_fut,
                mem_injection=args.mem_injection,
                raf_impl=args.raf_impl,
                lookback_len=args.lookback_len,
                pred_len=args.pred_len,
                slow_every=args.slow_every,
                replay_iters=args.replay_iters,
                slow_bs=args.slow_bs,
                td_alpha=args.td_alpha,
                td_chunk=args.td_chunk,
                e_patch_pool=args.e_patch_pool,
                e_patch_tanh=args.e_patch_tanh,
                state=online_state,  # <<< 关键：传入同一个 state
                args=args,
                mem_shortlist=args.mem_shortlist,
            )
            t_online_total += t_seg
            train_time += t_seg

            mae_n, mse_n, _ = evaluate(
                model, test_loader, device, drop_cache=True, core_dim=core_dim,
                memory_bank=memory_bank, mem_use=args.mem_use_in_test,
                mem_topk=args.mem_topk,mem_shortlist=args.mem_shortlist, mem_ctx_plus_fut=args.mem_ctx_plus_fut,
                mem_injection=args.mem_injection, raf_impl=args.raf_impl
            )

            online_seg_metrics.append({
                'seg': seg_idx + 1,
                'mae_norm': float(mae_n),
                'mse_norm': float(mse_n),
            })

        model._memdbg_phase = "test"

        test_mae_norm, test_mse_norm, _, preds_norm, trues_norm = evaluate(
            model, test_loader, device, drop_cache=args.eval_drop_cache,
            return_arrays=True, core_dim=core_dim,
            memory_bank=memory_bank, mem_use=args.mem_use_in_test, mem_topk=args.mem_topk,
            mem_ctx_plus_fut=args.mem_ctx_plus_fut, mem_injection=args.mem_injection, raf_impl=args.raf_impl
        )

        np.save(os.path.join(run_dir, 'preds_norm.npy'), preds_norm)
        np.save(os.path.join(run_dir, 'trues_norm.npy'), trues_norm)

        # === 导出“在线分段指标”并画曲线（MAE/MSE） ===
        import csv
        csv_path = os.path.join(run_dir, 'online_segment_metrics.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8') as fcsv:
            writer = csv.DictWriter(fcsv, fieldnames=['seg', 'mae_norm', 'mse_norm'])
            writer.writeheader()
            for row in online_seg_metrics:
                writer.writerow(row)

        if args.plot_online_curves and len(online_seg_metrics) > 0:
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                seg_ids = [r['seg'] for r in online_seg_metrics]
                mae_vals = [r['mae_norm'] for r in online_seg_metrics]
                mse_vals = [r['mse_norm'] for r in online_seg_metrics]

                plt.figure(figsize=(7.5, 4.5))
                plt.plot(seg_ids, mae_vals, marker='o', label='MAE (norm)')
                plt.plot(seg_ids, mse_vals, marker='s', label='MSE (norm)')
                plt.xlabel('Online segment index (1 → N)')
                plt.ylabel('Metric')
                plt.title('Online Learning Curves (per segment)')
                plt.grid(True, alpha=0.3)
                plt.legend()
                fig_path = os.path.join(run_dir, 'online_mae_mse.png')
                plt.tight_layout()
                plt.savefig(fig_path, dpi=150)
                plt.close()
            except Exception as e:
                pass
        if args.online_train and args.use_ema and (ema_helper is not None):
            ema_helper.restore(model)

        np.save(os.path.join(run_dir, 'preds_norm.npy'), preds_norm)
        np.save(os.path.join(run_dir, 'trues_norm.npy'), trues_norm)

        # === (可选) 导出少量批次的 E^{patch}/E^{var} 用于论文可视化 ===
        if getattr(args, 'dump_encodings', True):
            try:
                model.eval()
                xb_vis, yb_vis = next(iter(test_loader))
                xb_vis = xb_vis.to(device)
                Epatch_vis = model.encode_e_patch(
                    xb_vis,
                    pool=getattr(args, 'e_patch_pool', 'mean'),
                    apply_tanh=getattr(args, 'e_patch_tanh', True)
                ).detach().cpu().numpy()
                Evar_vis = model.encode_e_var(xb_vis).detach().cpu().numpy()
                np.save(os.path.join(run_dir, 'Epatch_vis.npy'), Epatch_vis)
                np.save(os.path.join(run_dir, 'Evar_vis.npy'), Evar_vis)
            except Exception as e:
                pass
            finally:
                model.train()

        total_time = time.time() - t_all0
        with open(os.path.join(run_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
            f.write(f"MAE_norm: {test_mae_norm:.6f} | MSE_norm: {test_mse_norm:.6f}\n")
            f.write(f"Online train time: {t_online_total:.2f}s\n")
            f.write(f"Script total time: {total_time:.2f}s\n")


def parse_refresh_layers(s: str, depth: int) -> Union[str, List[int]]:
    s = (s or '').strip().lower()
    if s in ('', 'all', '*'):
        return 'all'
    ids = []
    for token in s.split(','):
        token = token.strip()
        if not token:
            continue
        if '-' in token:
            a, b = token.split('-', 1)
            try:
                a = int(a);
                b = int(b)
            except ValueError:
                continue
            a = max(0, a);
            b = min(depth - 1, b)
            if a <= b:
                ids.extend(range(a, b + 1))
        else:
            try:
                i = int(token)
            except ValueError:
                continue
            if 0 <= i < depth:
                ids.append(i)
    ids = sorted(set(ids))
    return ids if ids else 'all'

if __name__ == '__main__':
    main()
