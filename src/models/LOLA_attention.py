from __future__ import annotations
import math
from typing import Optional, Dict, Any, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

def _shape_heads(x: torch.Tensor, heads: int, dim_head: int) -> torch.Tensor:
    B, T, _ = x.shape
    return x.view(B, T, heads, dim_head)

def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.size(0), x.size(1), x.size(2) * x.size(3))

def _cosine_offdiag_mean(Qt: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    B, H, R, D = Qt.shape
    qn = Qt / (Qt.norm(dim=-1, keepdim=True).clamp_min(eps))
    G = torch.matmul(qn, qn.transpose(-1, -2))
    off_sum = G.sum(dim=(-2, -1)) - torch.diagonal(G, dim1=-2, dim2=-1).sum(dim=-1)
    denom = float(R * (R - 1)) if R > 1 else 1.0
    return (off_sum / denom).mean()

def _stable_rank_approx(Qt: torch.Tensor, iters: int = 8, eps: float = 1e-8) -> torch.Tensor:
    B, H, R, D = Qt.shape
    X = Qt.reshape(B * H, R, D)
    X = X.float() if X.dtype in (torch.float16, torch.bfloat16) else X

    fro2 = (X * X).sum(dim=(-2, -1))

    v = torch.randn((B * H, R, 1), device=X.device, dtype=X.dtype)
    v = v / (v.norm(dim=1, keepdim=True).clamp_min(eps))
    for _ in range(int(iters)):
        v = X @ (X.transpose(-1, -2) @ v)
        v = v / (v.norm(dim=1, keepdim=True).clamp_min(eps))

    Xv = X.transpose(-1, -2) @ v
    sigma2 = (Xv * Xv).sum(dim=(1, 2)).clamp_min(eps)
    sr = fro2 / sigma2
    return sr.mean()
_EYE_CACHE = {}

def _get_eye(n, device, dtype):
    key = (n, device, dtype)
    I = _EYE_CACHE.get(key, None)
    if I is None:
        I = torch.eye(n, device=device, dtype=dtype)
        _EYE_CACHE[key] = I
    return I

def _inv_sqrt_newton_schulz_spd(
    A: torch.Tensor,
    iters: int = 6,
    eps: float = 1e-6,
) -> torch.Tensor:
    assert A.dim() == 3 and A.size(-1) == A.size(-2)
    N, R, _ = A.shape
    dtype_out = A.dtype
    A = A.float() if A.dtype in (torch.float16, torch.bfloat16) else A

    I0 = _get_eye(R, A.device, A.dtype)
    I = I0.unsqueeze(0).expand(N, R, R)
    A = A + eps * I

    alpha = A.norm(dim=(-2, -1), keepdim=True).clamp_min(eps)
    A0 = A / alpha

    X = I.clone()
    for _ in range(int(iters)):
        XX = torch.bmm(X, X)
        A0_XX = torch.bmm(A0, XX)
        inner = 3.0 * I - A0_XX
        X = 0.5 * torch.bmm(X, inner)

    inv_sqrt = X / torch.sqrt(alpha)
    return inv_sqrt.to(dtype_out)

def _normalizedize_rows_ns(
    X: torch.Tensor,
    iters: int = 6,
    eps: float = 1e-6,
) -> torch.Tensor:
    B, H, R, Dh = X.shape
    out_dtype = X.dtype
    Xf = X.float() if X.dtype in (torch.float16, torch.bfloat16) else X
    Xf2 = Xf.reshape(B * H, R, Dh)

    G = torch.bmm(Xf2, Xf2.transpose(1, 2))
    inv_sqrt = _inv_sqrt_newton_schulz_spd(G, iters=iters, eps=eps)

    Xo = torch.bmm(inv_sqrt, Xf2)
    return Xo.reshape(B, H, R, Dh).to(dtype=out_dtype)


class LOLA(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        num_landmarks: int = 64,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
        temperature: float = 1.0,
        use_bias: bool = True,
        normalize_qk: bool = False,
        ns_iters: int = 6,
        ns_eps: float = 1e-6,
        landmark_mode: str = "shared_ns",
        fuse_lam: float = 0.5,
        fuse_mode: str = "const",
        weight_act: str = "softplus",
        weight_eps: float = 1e-6,
        weight_tau: float = 1.0,
        weight_max: Optional[float] = None,
        debug_landmarks: bool = True,
        debug_print_every: int = 200,
        **kwargs,
    ) -> None:
        super().__init__()
        assert dim_head > 0 and heads > 0 and num_landmarks > 0
        self.dim = int(dim)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.inner_dim = self.heads * self.dim_head
        self.num_landmarks = int(num_landmarks)
        self.normalize_qk = bool(normalize_qk)
        self.temperature = float(temperature)
        self.scale = 1.0 / math.sqrt(self.dim_head)
        self.ns_iters = int(ns_iters)
        self.ns_eps = float(ns_eps)
        self.landmark_mode = str(landmark_mode).lower()
        if self.landmark_mode not in ("separate_ns", "shared_ns"):
            raise ValueError("landmark_mode must be one of: separate_ns, shared_ns")

        self.fuse_lam = float(fuse_lam)
        self.fuse_mode = str(fuse_mode).lower()
        if self.fuse_mode not in ("const", "gate"):
            raise ValueError("fuse_mode must be one of: const, gate")
        self.weight_act = str(weight_act).lower()
        self.weight_eps = float(weight_eps)
        self.weight_tau = float(weight_tau)
        self.weight_max = None if weight_max is None else float(weight_max)
        self.to_q = nn.Linear(self.dim, self.inner_dim, bias=use_bias)
        self.to_k = nn.Linear(self.dim, self.inner_dim, bias=use_bias)
        self.to_v = nn.Linear(self.dim, self.inner_dim, bias=use_bias)
        self.router_q = nn.Linear(self.dim, self.num_landmarks, bias=True)
        self.router_k = nn.Linear(self.dim, self.num_landmarks, bias=True)
        self.fuse_gate = nn.Sequential(
            nn.Linear(3, 32, bias=True),
            nn.GELU(),
            nn.Linear(32, 1, bias=True),
        )
        self.to_out = nn.Linear(self.inner_dim, self.dim, bias=use_bias)
        self.attn_drop = nn.Dropout(attn_dropout)
        self.proj_drop = nn.Dropout(proj_dropout)
        self.last_router: Optional[Dict[str, Any]] = None
        self.debug_landmarks = bool(debug_landmarks)
        self.debug_print_every = int(debug_print_every)
        self._debug_step = 0

    def _weights_from_logits(self, logits: torch.Tensor) -> torch.Tensor:
        logits_f = logits
        act = self.weight_act
        tau = max(1e-6, self.weight_tau)

        if act == "softplus":
            W = F.softplus(logits_f).clamp_min(self.weight_eps)
        elif act == "sigmoid":
            W = torch.sigmoid(logits_f).clamp_min(self.weight_eps)
        elif act == "relu":
            W = F.relu(logits_f).clamp_min(self.weight_eps)
        elif act == "relu2":
            W = (F.relu(logits_f) ** 2).clamp_min(self.weight_eps)
        elif act in ("silu", "swish"):
            W = F.silu(logits_f).clamp_min(self.weight_eps)
        elif act == "gelu":
            W = F.relu(F.gelu(logits_f)).clamp_min(self.weight_eps)
        elif act == "elu1":
            W = (F.elu(logits_f) + 1.0).clamp_min(self.weight_eps)
        elif act == "softsign01":
            ss = logits_f / (1.0 + logits_f.abs())
            W = (0.5 * (ss + 1.0)).clamp_min(self.weight_eps)
        elif act == "tanh01":
            W = (0.5 * (torch.tanh(logits_f) + 1.0)).clamp_min(self.weight_eps)
        elif act == "exp":
            lf = logits_f.float() if logits_f.dtype in (torch.float16, torch.bfloat16) else logits_f
            W = torch.exp(lf / tau).clamp_min(self.weight_eps).to(dtype=logits.dtype)
        elif act == "softmax_tok":
            W = F.softmax(logits_f / tau, dim=1).clamp_min(self.weight_eps)
        elif act == "softmax_lmk":
            W = F.softmax(logits_f / tau, dim=2).clamp_min(self.weight_eps)
        else:
            raise ValueError(
                f"Unknown weight_act={self.weight_act}. "
                "Use: softplus/sigmoid/relu/relu2/silu/gelu/elu1/softsign01/exp/softmax_tok/softmax_lmk/tanh01"
            )

        if self.weight_max is not None:
            W = W.clamp_max(self.weight_max)
        return W.transpose(1, 2).to(dtype=logits.dtype)

    def _orth_landmarks_separate_ns(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        x_q_src: torch.Tensor,
        x_k_src: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        B, H, T, Dh = q.shape
        S = k.size(2)
        R = self.num_landmarks

        logits_q = self.router_q(x_q_src)
        logits_k = self.router_k(x_k_src)
        Wq = self._weights_from_logits(logits_q)
        Wk = self._weights_from_logits(logits_k)
        Qt = torch.einsum("b r t, b h t d -> b h r d", Wq, q)
        Kt = torch.einsum("b r s, b h s d -> b h r d", Wk, k)
        Qt = F.normalize(Qt, p=2, dim=-1, eps=1e-6)
        Kt = F.normalize(Kt, p=2, dim=-1, eps=1e-6)
        Qp = _normalizedize_rows_ns(Qt, iters=self.ns_iters, eps=self.ns_eps)
        Kp = _normalizedize_rows_ns(Kt, iters=self.ns_iters, eps=self.ns_eps)

        info = {
            "mode": "separate_ns",
            "R": int(R), "T": int(T), "S": int(S),
            "ns_iters": int(self.ns_iters), "ns_eps": float(self.ns_eps),
            "W_act": self.weight_act, "W_tau": float(self.weight_tau),
            "W_eps": float(self.weight_eps), "W_max": (None if self.weight_max is None else float(self.weight_max)),
            "normalize_landmarks": "l2_over_Dh",
            "note": "QpQp^T≈I, KpKp^T≈I (no bi-orth QpKp^T)",
        }
        return Qp, Kp, info

    def _orth_landmarks_shared_ns(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        x_q_src: torch.Tensor,
        x_k_src: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        B, H, T, Dh = q.shape
        S = k.size(2)
        R = self.num_landmarks

        logits_q = self.router_q(x_q_src)
        logits_k = self.router_k(x_k_src)

        Wq = self._weights_from_logits(logits_q)
        Wk = self._weights_from_logits(logits_k)

        QL = torch.einsum("b r t, b h t d -> b h r d", Wq, q)
        KL = torch.einsum("b r s, b h s d -> b h r d", Wk, k)

        QL = F.normalize(QL, p=2, dim=-1, eps=1e-6)
        KL = F.normalize(KL, p=2, dim=-1, eps=1e-6)

        if self.fuse_mode == "const":
            lam = float(self.fuse_lam)
            A = lam * QL + (1.0 - lam) * KL
        else:
            q_m = QL.mean(dim=-1, keepdim=False)
            k_m = KL.mean(dim=-1, keepdim=False)
            d_m = (QL - KL).abs().mean(dim=-1, keepdim=False)
            feat = torch.stack([q_m, k_m, d_m], dim=-1)
            feat2 = feat.reshape(B * H * R, 3)
            g = torch.sigmoid(self.fuse_gate(feat2)).reshape(B, H, R, 1)
            A = g * QL + (1.0 - g) * KL

        A = F.normalize(A, p=2, dim=-1, eps=1e-6)
        L = _normalizedize_rows_ns(A, iters=self.ns_iters, eps=self.ns_eps)
        Qp = L
        Kp = L

        info = {
            "mode": "shared_ns_fuse",
            "R": int(R), "T": int(T), "S": int(S),
            "ns_iters": int(self.ns_iters), "ns_eps": float(self.ns_eps),
            "fuse_mode": self.fuse_mode,
            "fuse_lam": float(self.fuse_lam),
            "W_act": self.weight_act, "W_tau": float(self.weight_tau),
            "W_eps": float(self.weight_eps), "W_max": (None if self.weight_max is None else float(self.weight_max)),
            "normalize_landmarks": "l2_over_Dh",
            "note": "QL=WqQ, KL=WkK; fuse->A; L=NS_row_orth(A); Qp=Kp=L => QpKp^T≈I",
        }
        return Qp, Kp, info

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        *,
        mem_kv: Optional[torch.Tensor] = None,
        mem_mask: Optional[torch.Tensor] = None,
        landmark_source: Optional[torch.Tensor] = None,
        return_router: bool = False,
    ):
        B, T, D = x.shape
        H, Dh = self.heads, self.dim_head

        q = _shape_heads(self.to_q(x), H, Dh)
        k = _shape_heads(self.to_k(x), H, Dh)
        v = _shape_heads(self.to_v(x), H, Dh)

        if mem_kv is not None:
            k_mem = _shape_heads(self.to_k(mem_kv), H, Dh)
            v_mem = _shape_heads(self.to_v(mem_kv), H, Dh)
            k = torch.cat([k, k_mem], dim=1)
            v = torch.cat([v, v_mem], dim=1)

        x_q_src = landmark_source if landmark_source is not None else x
        x_k_src = x
        if mem_kv is not None:
            x_k_src = torch.cat([x_k_src, mem_kv], dim=1)

        if self.normalize_qk:
            q = F.normalize(q, dim=-1)
            k = F.normalize(k, dim=-1)

        scale = (self.scale / max(1e-6, self.temperature))

        q_h = q.permute(0, 2, 1, 3)
        k_h = k.permute(0, 2, 1, 3)
        v_h = v.permute(0, 2, 1, 3)

        if self.landmark_mode == "shared_ns":
            Qp, Kp, info = self._orth_landmarks_shared_ns(q_h, k_h, x_q_src, x_k_src)
        else:
            Qp, Kp, info = self._orth_landmarks_separate_ns(q_h, k_h, x_q_src, x_k_src)

        omega1 = torch.matmul(q_h, Kp.transpose(-1, -2)) * scale
        omega1 = self.attn_drop(F.softmax(omega1, dim=-1))
        omega2 = torch.matmul(Qp, k_h.transpose(-1, -2)) * scale
        omega2 = self.attn_drop(F.softmax(omega2, dim=-1))

        Z = torch.matmul(omega2, v_h)
        out_h = torch.matmul(omega1, Z)
        out = _merge_heads(out_h.permute(0, 2, 1, 3))
        out = self.to_out(out)
        out = self.proj_drop(out)

        self.last_router = info
        router = self.last_router if return_router else None
        return out, router

    def get_k_chunk(self, x: torch.Tensor) -> torch.Tensor:
        H, Dh = self.heads, self.dim_head
        k = _shape_heads(self.to_k(x), H, Dh)
        if self.normalize_qk:
            k = F.normalize(k, dim=-1)
        return k
