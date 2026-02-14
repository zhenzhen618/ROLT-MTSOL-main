"""
ROLT_Transformer.py
"""
from __future__ import annotations
import inspect
import math
from typing import Optional as _Opt
import torch
from torch import nn, Tensor
from torch.nn import Module, ModuleList
import torch.nn.functional as F
from beartype import beartype
from beartype.typing import Optional, Union, Tuple, List
from einops import rearrange
from einops.layers.torch import Rearrange
from .revin import RevIN

try:
    from .hyper_connections import HyperConnections
except Exception:
    class _Wrap(nn.Module):
        def __init__(self, dim, branch):
            super().__init__()
            self.fn = branch
        def forward(self, x):
            return self.fn(x)
    class HyperConnections:
        @staticmethod
        def get_init_and_expand_reduce_stream_functions(num_residual_streams, disable=False):
            def init_hyper_conn(dim, branch):
                return _Wrap(dim, branch)
            def expand(x):
                return x
            def reduce(x):
                return x
            return init_hyper_conn, expand, reduce

try:
    from .LOLA_attention import LOLA as LOLAAttention
except Exception:
    from .LOLA_attention import LOLA as LOLAAttention

def exists(v):
    return v is not None

def cast_tuple(t):
    return (t,) if not isinstance(t, tuple) else t

def clamp_num_landmarks(num_landmarks: int, dim_head: int) -> int:
    """Clamp requested landmarks to [1, dim_head]."""
    m_req = int(num_landmarks)
    m = max(1, min(m_req, int(dim_head)))
    return m

def _filter_kwargs_by_signature(fn, kwargs: dict) -> dict:
    try:
        sig = inspect.signature(fn)
        params = sig.parameters
        return {k: v for k, v in kwargs.items() if k in params}
    except Exception:
        return kwargs

def _unwrap_branch_module(m: Module) -> Module:
    for attr in ("fn", "branch", "module", "net", "inner", "attn", "core"):
        if hasattr(m, attr):
            try:
                v = getattr(m, attr)
                if isinstance(v, Module):
                    return v
            except Exception:
                pass
    return m

class GEGLU(Module):
    def forward(self, x):
        x, gate = rearrange(x, '... (r d) -> r ... d', r=2)
        return x * F.gelu(gate)

def FeedForward(dim, mult=4, dropout=0.):
    dim_inner = int(dim * mult * 2 / 3)
    return nn.Sequential(
        nn.LayerNorm(dim, elementwise_affine=False),
        nn.Linear(dim, dim_inner * 2),
        GEGLU(),
        nn.Dropout(dropout),
        nn.Linear(dim_inner, dim)
    )

class PatchTokenizer(Module):
    def __init__(self, patch_len: int, stride: int):
        super().__init__()
        assert patch_len > 0 and stride > 0
        self.P = patch_len
        self.S = stride

    def forward(self, x: Tensor) -> Tensor:
        xv = x.transpose(1, 2)
        patches = xv.unfold(dimension=2, size=self.P, step=self.S)
        return patches.contiguous()

class LOLABlock(Module):
    """Your aligned Stablelandmark (kept as-is)."""
    def __init__(
        self,
        dim,
        dim_head: int = 32,
        heads: int = 4,
        dropout: float = 0.,
        num_landmarks: int = 64,
        temperature: float = 1.5,
        learned_landmarks: bool = True,
        landmark_cond: bool = True,
        landmark_init_scale: float = 0.02,
        landmark_delta_scale: float = 0.10,
        landmark_post_orth: bool = True,
        delta_pre_orth: bool = False,
        landmark_pool_mode: str = "softmax_procrustes",
        gate_tau: float = 0.25,
        gate_eps: float = 1e-6,
        col_rho: float = 3.0,
        col_power: float = 2.0,
        pool_orth_method: str = 'ns',
        pool_orth: bool = True,
        pool_orth_ns_iters: int = 6,
        pool_col_lambda: float = 0.0,
        pool_col_kappa: float = 0.0,
        pool_l1_lambda: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.dim_head = int(dim_head)
        self.heads = int(heads)
        self.num_landmarks = clamp_num_landmarks(num_landmarks, self.dim_head)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        base_kwargs = dict(
            dim=dim,
            heads=self.heads,
            dim_head=self.dim_head,
            num_landmarks=self.num_landmarks,
            attn_dropout=dropout,
            proj_dropout=dropout,
            temperature=temperature,
            svd_eps=1e-6,
            weight_act=kwargs.get("weight_act", "softplus"),
            weight_tau=kwargs.get("weight_tau", 1.0),
            weight_eps=kwargs.get("weight_eps", 1e-6),
            weight_max=kwargs.get("weight_max", None),
            normalize_qk=kwargs.get("normalize_qk", False),
            debug_landmarks=False,
            debug_print_every=10 ** 9,
        )
        base_kwargs = _filter_kwargs_by_signature(LOLAAttention, base_kwargs)
        self.base = LOLAAttention(**base_kwargs)
        self.last_router = None

    @torch.no_grad()
    def reset_cache(self):
        return

    def forward(
        self,
        x: Tensor,
        targets: Optional[Union[Tensor, Tuple[Tensor, ...]]] = None,
        *,
        return_pred: bool = False,
        mem_kv: Optional[Tensor] = None,
        mem_mask: Optional[Tensor] = None,
        landmark_source: Optional[Tensor] = None,
        value_residual: Optional[Tensor] = None,
    ):
        x_tokens = self.norm(x)
        mem_kv_tokens = None
        if exists(mem_kv):
            mem_kv_tokens = self.norm(mem_kv)

        orig_dtype = x_tokens.dtype

        with torch.cuda.amp.autocast(enabled=True):
            out_f, router = self.base(
                x_tokens,
                mask=None,
                mem_kv=mem_kv_tokens,
                mem_mask=mem_mask,
                landmark_source=landmark_source,
                return_router=True,
            )

            if not torch.isfinite(out_f).all():

                out_f = torch.nan_to_num(out_f, nan=0.0, posinf=0.0, neginf=0.0)

        out = out_f.to(dtype=orig_dtype)
        self.last_router = router
        return out, None

def build_linearformer_attention(
    *,
    linear_former: str,
    dim: int,
    dim_head: int,
    heads: int,
    attn_dropout: float,
    num_landmarks: int,
    temperature: float,
    gate_tau: float,
    gate_eps: float,
    col_rho: float,
    col_power: float,
    pool_orth_method: str,
    pool_orth: bool,
    pool_orth_ns_iters: int,
    pool_col_lambda: float,
    pool_col_kappa: float,
    pool_l1_lambda: float,
    pinv_iterations: int,
    diverseize_proxies: bool,
    **kwargs,
) -> Module:
    """Factory for ablation."""
    lf = str(linear_former).lower()

    if lf in ("lola", "ours"):
        return LOLABlock(
            dim=dim, dim_head=dim_head, heads=heads, dropout=attn_dropout,
            num_landmarks=num_landmarks, temperature=temperature,
            gate_tau=gate_tau, gate_eps=gate_eps, col_rho=col_rho, col_power=col_power,
            pool_orth_method=pool_orth_method, pool_orth=pool_orth, pool_orth_ns_iters=pool_orth_ns_iters,
            pool_col_lambda=pool_col_lambda, pool_col_kappa=pool_col_kappa, pool_l1_lambda=pool_l1_lambda,
        )

    raise ValueError(f"Unknown linear_former: {linear_former}")

class VarPatchAggregator(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, x_tokens: Tensor, V: int, Np: int) -> Tensor:
        B, VN, d = x_tokens.shape
        assert VN == V * Np, f"token 数不匹配：{VN} != {V}*{Np}"
        x = x_tokens.view(B, V, Np, d)
        logits = self.score(x).squeeze(-1)
        attn = torch.softmax(logits, dim=2)
        var_vec = (attn[..., None] * x).sum(dim=2)
        return var_vec

class ROLT(Module):
    @beartype
    def __init__(
        self,
        *,
        num_variates: int,
        lookback_len: int,
        depth: int,
        dim: int,
        num_tokens_per_variate=1,
        pred_length: Union[int, Tuple[int, ...]],
        dim_head=32,
        heads=4,
        attn_dropout=0.,
        ff_mult=4,
        ff_dropout=0.,
        num_mem_tokens=4,
        num_residual_streams=4,
        use_reversible_instance_norm=False,
        reversible_instance_norm_affine=False,
        flash_attn=True,
        linear_former: str = "lola",
        num_landmarks: int = 64,
        temperature: float = 1.5,
        use_patching: bool = False,
        patch_len: int = 16,
        patch_stride: int = 8,
        landmark_pool_mode: str = "softmax_procrustes",
        landmark_pool: _Opt[str] = None,
        gate_tau: float = 0.25,
        gate_eps: float = 1e-6,
        col_rho: float = 3.0,
        col_power: float = 2.0,
        pool_orth_method: str = 'ns',
        pool_orth: bool = True,
        pool_orth_ns_iters: int = 6,
        pool_col_lambda: float = 0.0,
        pool_col_kappa: float = 0.0,
        pool_l1_lambda: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.num_variates = int(num_variates)
        self.lookback_len = int(lookback_len)
        self.depth = int(depth)
        self.heads = int(heads)
        self.dim_head = int(dim_head)
        self.reversible_instance_norm = RevIN(
            self.num_variates,
            affine=reversible_instance_norm_affine
        ) if use_reversible_instance_norm else None
        self.use_patching = bool(use_patching)
        self.patch_len = int(patch_len)
        self.patch_stride = int(patch_stride)
        if self.use_patching:
            assert self.lookback_len >= self.patch_len
            self.base_num_tokens = (self.lookback_len - self.patch_len) // self.patch_stride + 1
        else:
            self.base_num_tokens = int(num_tokens_per_variate)
        self.num_tokens_per_variate = self.base_num_tokens
        max_expected_tokens = max(2048, self.base_num_tokens * 16)
        self.var_emb = nn.Embedding(self.num_variates, dim)
        self.patch_emb = nn.Embedding(max_expected_tokens, dim)
        self.mem_tokens = nn.Parameter(torch.randn(num_mem_tokens, dim)) if num_mem_tokens > 0 else None
        self.pred_length = cast_tuple(pred_length)
        init_hyper_conn, self.expand_streams, self.reduce_streams = \
            HyperConnections.get_init_and_expand_reduce_stream_functions(
                num_residual_streams, disable=(num_residual_streams == 1)
            )

        if landmark_pool is not None:
            landmark_pool_mode = str(landmark_pool)

        self.landmark_pool_mode = str(landmark_pool_mode).lower()
        if self.landmark_pool_mode in ("token_gate", "token-gate", "gate", "gated", "uniform"):

            self.landmark_pool_mode = "softmax_procrustes"

        self.gate_tau = float(gate_tau)
        self.gate_eps = float(gate_eps)
        self.col_rho = float(col_rho)
        self.col_power = float(col_power)
        self.pool_orth_method = str(pool_orth_method).lower()
        self.pool_orth = bool(pool_orth)
        self.pool_orth_ns_iters = int(pool_orth_ns_iters)
        self.pool_col_lambda = float(pool_col_lambda)
        self.pool_col_kappa = float(pool_col_kappa)
        self.pool_l1_lambda = float(pool_l1_lambda)
        self.linear_former = str(linear_former).lower()
        self.layers = ModuleList([])
        self.pinv_iterations = int(kwargs.pop('pinv_iterations', 6))
        self.diverseize_proxies = bool(kwargs.pop('diverseize_proxies', False))
        self.num_landmarks = clamp_num_landmarks(int(num_landmarks), self.dim_head)

        for _ in range(depth):
            attn_branch = build_linearformer_attention(
                linear_former=self.linear_former,
                dim=dim,
                dim_head=dim_head,
                heads=heads,
                attn_dropout=attn_dropout,
                num_landmarks=num_landmarks,
                temperature=temperature,
                gate_tau=self.gate_tau,
                gate_eps=self.gate_eps,
                col_rho=self.col_rho,
                col_power=self.col_power,
                pool_orth_method=self.pool_orth_method,
                pool_orth=self.pool_orth,
                pool_orth_ns_iters=self.pool_orth_ns_iters,
                pool_col_lambda=self.pool_col_lambda,
                pool_col_kappa=self.pool_col_kappa,
                pool_l1_lambda=self.pool_l1_lambda,
                pinv_iterations=self.pinv_iterations,
                diverseize_proxies=self.diverseize_proxies,
                **kwargs,
            )

            self.layers.append(ModuleList([
                init_hyper_conn(dim=dim, branch=attn_branch),
                init_hyper_conn(dim=dim, branch=FeedForward(dim, mult=ff_mult, dropout=ff_dropout)),
            ]))

        if self.use_patching:
            self.patch = PatchTokenizer(patch_len=self.patch_len, stride=self.patch_stride)
            self.patch_proj = nn.Linear(self.patch_len, dim)
            self.input_norm = nn.LayerNorm(dim, elementwise_affine=False)
        else:
            self.mlp_in = nn.Sequential(
                nn.Linear(self.lookback_len, dim * self.base_num_tokens),
                Rearrange('b v (n d) -> b (v n) d', n=self.base_num_tokens),
                nn.LayerNorm(dim, elementwise_affine=False)
            )

        self.aggregator = VarPatchAggregator(dim)

        self.pred_heads = ModuleList([])
        for one_pred_length in self.pred_length:
            self.pred_heads.append(nn.Sequential(nn.Linear(dim, one_pred_length)))

    def attn_modules(self) -> List[Module]:
        out = []
        for attn, _ in self.layers:
            mod = getattr(attn, 'fn', attn)
            out.append(mod)
        return out

    def get_landmark_aux_loss(self) -> Tensor:
        device = next(self.parameters()).device
        total = None
        count = 0
        for attn in self.attn_modules():
            if hasattr(attn, 'base') and hasattr(attn.base, 'last_router'):
                info = attn.base.last_router
                if isinstance(info, dict) and ('L_col' in info):
                    l_col = info['L_col']
                    if not torch.is_tensor(l_col):
                        l_col = torch.tensor(float(l_col), device=device)
                    total = l_col if total is None else (total + l_col)
                    count += 1
        if count == 0 or total is None:
            return torch.tensor(0.0, device=device)
        return total / count

    def get_proxy_contrastive_loss(self) -> Tensor:
        device = next(self.parameters()).device
        total = None
        count = 0
        for attn in self.attn_modules():
            if hasattr(attn, 'last_router') and isinstance(attn.last_router, dict) and ('L_contrastive' in attn.last_router):
                lc = attn.last_router['L_contrastive']
                if not torch.is_tensor(lc):
                    lc = torch.tensor(float(lc), device=device)
                total = lc if total is None else (total + lc)
                count += 1
        if count == 0 or total is None:
            return torch.tensor(0.0, device=device)
        return total / count

    def _add_index_embeddings(self, x_tokens: Tensor, num_patch_tokens: int) -> Tensor:
        B, VN, d = x_tokens.shape
        V = self.num_variates
        Np = num_patch_tokens
        device = x_tokens.device

        var_ids = torch.arange(V, device=device).repeat_interleave(Np)
        patch_ids = torch.arange(Np, device=device).repeat(V)

        Evar = self.var_emb(var_ids)
        Epatch = self.patch_emb(patch_ids)
        Esum = (Evar + Epatch).unsqueeze(0)
        return x_tokens + Esum

    def _process_segment(self, x_segment: Tensor) -> Tuple[Tensor, int]:
        curr_t = x_segment.shape[1]
        if curr_t < self.patch_len:
            pad_len = self.patch_len - curr_t
            x_segment = F.pad(x_segment, (0, 0, 0, pad_len))

        x_vn = rearrange(x_segment, 'b n v -> b v n')
        x_nv = rearrange(x_vn, 'b v n -> b n v')

        patches = self.patch(x_nv)
        emb = self.patch_proj(patches)
        emb = self.input_norm(emb)

        Np = emb.shape[2]
        return emb, Np

    def _proxy_injection(self, P: Tensor, X: Tensor) -> Tensor:
        if (not self.proxy_inject) or (P is None):
            return P
        d = P.shape[-1]
        scale = 1.0 / math.sqrt(d) / max(1e-6, self.proxy_inject_tau)
        attn = torch.matmul(P, X.transpose(-1, -2)) * scale
        attn = torch.softmax(attn, dim=-1)
        ctx = torch.matmul(attn, X)
        return P + ctx

    @beartype
    def forward(
        self,
        x: Tensor,
        targets: Optional[Union[Tensor, Tuple[Tensor, ...]]] = None,
        *,
        return_pred: bool = False,
        mem_kv: Optional[Tensor] = None,
        mem_mask: Optional[Tensor] = None,
        mem_q: Optional[Tensor] = None,
        mem_q_mask: Optional[Tensor] = None,
    ):
        # ---- tokenize to x_tokens: [B, V*Np, D] ----
        if self.use_patching and x.shape[1] > self.lookback_len:
            x_curr = x[:, :self.lookback_len, :]
            x_hist = x[:, self.lookback_len:, :]

            reverse_fn = None
            if exists(self.reversible_instance_norm):
                x_curr_vn = rearrange(x_curr, 'b n v -> b v n')
                x_curr_vn, reverse_fn = self.reversible_instance_norm(x_curr_vn)
                x_curr = rearrange(x_curr_vn, 'b v n -> b n v')

                x_hist_vn = rearrange(x_hist, 'b n v -> b v n')
                x_hist_vn, _ = self.reversible_instance_norm(x_hist_vn)
                x_hist = rearrange(x_hist_vn, 'b v n -> b n v')

            emb_curr, n_curr = self._process_segment(x_curr)
            emb_hist, n_hist = self._process_segment(x_hist)

            emb = torch.cat([emb_curr, emb_hist], dim=2)
            total_t = n_curr + n_hist
            x_tokens = emb.reshape(x.shape[0], self.num_variates * total_t, -1)
            x_tokens = self._add_index_embeddings(x_tokens, total_t)
            lm_source = None
        else:
            x_vn = rearrange(x, 'b n v -> b v n')
            reverse_fn = None
            if exists(self.reversible_instance_norm):
                x_vn, reverse_fn = self.reversible_instance_norm(x_vn)
                x = rearrange(x_vn, 'b v n -> b n v')

            if self.use_patching:
                emb, n_curr = self._process_segment(x)
                x_tokens = emb.reshape(x.shape[0], self.num_variates * n_curr, -1)
                total_t = n_curr
            else:
                x_tokens = self.mlp_in(x_vn)
                total_t = self.base_num_tokens

            x_tokens = self._add_index_embeddings(x_tokens, total_t)
            lm_source = None
        proxy_len = 0

        first_values = None
        x_tokens = self.expand_streams(x_tokens)

        for _, (attn, ff) in enumerate(self.layers):
            attn_impl = _unwrap_branch_module(attn)
            ff_impl = _unwrap_branch_module(ff)

            _attn_kwargs = dict(
                value_residual=first_values,
                mem_kv=mem_kv,
                mem_mask=mem_mask,
                landmark_source=lm_source,
            )
            _attn_kwargs = _filter_kwargs_by_signature(getattr(attn_impl, "forward", attn_impl), _attn_kwargs)

            attn_out, values = attn_impl(x_tokens, **_attn_kwargs)

            if first_values is None:
                first_values = values

            x_tokens = x_tokens + attn_out
            x_tokens = ff_impl(x_tokens) + x_tokens

        x_tokens = self.reduce_streams(x_tokens)

        # ---- remove proxy tokens before aggregator ----
        if proxy_len > 0:
            x_tokens = x_tokens[:, proxy_len:, :]

        if reverse_fn is not None:
            x_tokens = rearrange(x_tokens, 'b (v t) d -> t b v d', v=self.num_variates, t=total_t)
            x_tokens = reverse_fn(x_tokens)
            x_tokens = rearrange(x_tokens, 't b v d -> b (v t) d', v=self.num_variates, t=total_t)

        var_vec = self.aggregator(x_tokens, V=self.num_variates, Np=total_t)

        pred_list = []
        for head in self.pred_heads:
            pred_vf = head(var_vec)
            pred = rearrange(pred_vf, 'b v f -> b f v')
            pred_list.append(pred)

        if exists(targets):
            targets = cast_tuple(targets)
            assert len(targets) == len(pred_list)
            assert self.training
            mse_loss = 0.
            for target, pred in zip(targets, pred_list):
                assert target.shape == pred.shape
                mse_loss = mse_loss + F.mse_loss(target, pred)
            if return_pred:
                return mse_loss, (pred_list[0] if len(pred_list) == 1 else dict(zip(self.pred_length, pred_list)))
            return mse_loss

        if len(pred_list) == 1:
            return pred_list[0]
        return dict(zip(self.pred_length, pred_list))
