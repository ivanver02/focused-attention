# Focused attention compatible with FlashAttention, generalized
# standard scaling, and the RMSNorm-QK / Implicit Kernel Attention baselines

"""
Focused attention is SDPA on Q,K normalized with the Lp norm (QK family),
or plain SDPA with the scale d_k^{-1/p} (std family). In both cases the fused
kernel runs for every p:

    QK:   softmax(alpha * Qhat Khat^T) V  ==  SDPA(alpha*Qhat, Khat, V, scale=1)
    std:  softmax(QK^T / d_k^{1/p}) V     ==  SDPA(Q, K, V, scale=d_k^{-1/p})

The learnable gain alpha is folded into the query, so gradients still flow
through the fused kernel. Requires PyTorch 2.1 or newer, for the scale
argument of SDPA.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


# Bump this whenever the attention math changes. Run records store the version
# they were produced with, and the trainers archive (never delete) a record
# whose version is older before retraining it, so a code fix cannot be masked
# by the run cache.
ATTN_IMPL_VERSION = 1

# The IKA baseline had inverted magnitude sign and a wrong length-scale until
# v2 (logits computed in bfloat16 until v3); its records carry ika_version so
# only IKA is invalidated by these fixes.
IKA_IMPL_VERSION = 3

INIT_MODE = os.environ.get("LP_INIT_MODE", "dk")
ATTN_INIT_VERSION = 2 if INIT_MODE == "EqualStart" else 1


def lp_normalize(x: torch.Tensor, p: float, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Lp normalization of each row, stable for large p and for p = inf"""

    # Factored by the row max: ||x||_p = m * (sum (|x|/m)^p)^{1/p}, so |x|^p never overflows
    m = x.abs().amax(dim=dim, keepdim=True).clamp_min(eps)
    if math.isinf(p):
        return x / m
    norm = m * x.abs().div(m).pow(p).sum(dim=dim, keepdim=True).pow(1.0 / p)
    return x / norm.clamp_min(eps)


_LOGIT_STD_CACHE = {}


def _logit_std(p, d_k, n=100_000, seed=1234):
    key = (float(p), int(d_k))
    if key not in _LOGIT_STD_CACHE:
        g = torch.Generator().manual_seed(seed)
        q = lp_normalize(torch.randn(n, d_k, generator=g), p)
        k = lp_normalize(torch.randn(n, d_k, generator=g), p)
        _LOGIT_STD_CACHE[key] = float((q * k).sum(-1).std())
    return _LOGIT_STD_CACHE[key]


def equal_start_alpha_init(d_k, p):
    return math.sqrt(d_k) * _logit_std(2.0, d_k) / _logit_std(p, d_k)


class LpCausalSelfAttention(nn.Module):
    """
    Causal multi-head self-attention with Lp normalization

    d_model: embedding dimension
    n_head: number of heads, d_model must be divisible by it
    p: the Lp exponent, float('inf') for the max metric
    mode: "qk" runs focused attention, which is Lp-QKNorm, the proposal, "std" runs
        the generalized standard scaling d_k^{-1/p}
    dropout: attention and residual dropout
    learnable_alpha: whether the per-head gain is trained, qk mode only
    alpha_init: initial value of the softplus gain
    """

    def __init__(self, d_model, n_head, p=2.0, mode="qk", dropout=0.0,
                 learnable_alpha=True, alpha_init=None):
        super().__init__()
        assert d_model % n_head == 0
        assert mode in ("qk", "std")

        self.d_model, self.n_head = d_model, n_head
        self.d_k = d_model // n_head
        self.p = float(p)
        self.mode = mode
        self.family = mode
        self.init_version = ATTN_INIT_VERSION
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        if mode == "qk":
            if alpha_init is not None:
                target = alpha_init
            elif INIT_MODE == "EqualStart":
                target = equal_start_alpha_init(self.d_k, self.p)
            else:
                target = self.d_k ** (1.0 / self.p)
            raw0 = math.log(math.expm1(target))
            self.alpha_raw = nn.Parameter(torch.full((n_head,), raw0),
                                          requires_grad=learnable_alpha)
        else:
            self.register_parameter("alpha_raw", None)
            self._std_scale = self.d_k ** (-1.0 / self.p)

    def alpha(self):
        return F.softplus(self.alpha_raw)  # (n_head,) positive

    def forward(self, x):
        B, T, C = x.shape

        # Project and split into heads
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)  # Dimension (B, H, T, d_k)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        # QK family: normalize rows and fold the gain into the query, so the
        # fused kernel sees plain SDPA with scale 1
        if self.mode == "qk":
            q = lp_normalize(q, self.p)
            k = lp_normalize(k, self.p)
            q = q * self.alpha().view(1, self.n_head, 1, 1)
            scale = 1.0
        # std family: the dependence of p reduces to a scalar softmax scale
        else:
            scale = self._std_scale

        # Causal fused attention, dispatching to FlashAttention-2 under bf16
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
            scale=scale,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class RMSNormQKAttention(LpCausalSelfAttention):
    """
    QK normalization with RMSNorm (p=2 is plain RMSNorm, else the Lp norm)
    """

    def __init__(self, d_model, n_head, p=2.0, dropout=0.0, **kw):
        alpha_init = (d_model // n_head) ** (-1.0 / p)
        super().__init__(d_model, n_head, p=p, mode="qk",
                         dropout=dropout, alpha_init=alpha_init)
        self.family = "rmsnorm_qk"

        # Learned gains on q and k, one per dimension
        self.g_q = nn.Parameter(torch.ones(self.d_k))
        self.g_k = nn.Parameter(torch.ones(self.d_k))

    def _rms(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8)

    def _norm(self, x):
        if self.p == 2.0:
            return self._rms(x)
        return lp_normalize(x, self.p) * (self.d_k ** (1.0 / self.p))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        q = self._norm(q) * self.g_q
        k = self._norm(k) * self.g_k
        q = q * self.alpha().view(1, self.n_head, 1, 1)

        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0, scale=1.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class ImplicitKernelAttention(nn.Module):
    """
    Song et al. (2021) Implicit Kernel Attention, Lp magnitude variant.

    Proposition 1 factorizes the attention weight into an RBF similarity and a
    magnitude term, alpha_ij ~ exp((-||q-k||^2 + ||q||_p + ||k||_p) / (2 sqrt(d_k))).
    With p=2 this reduces exactly to the scaled dot-product. Custom logits, so it
    runs in standard (eager) PyTorch instead of the fused attention kernels.
    """

    def __init__(self, d_model, n_head, p=2.0, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.d_k = n_head, d_model // n_head
        self.p = float(p)
        self.family = "ika"
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        d = self.d_k
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, d).transpose(1, 2)
        k = k.view(B, T, self.n_head, d).transpose(1, 2)
        v = v.view(B, T, self.n_head, d).transpose(1, 2)

        # RBF similarity, expanded so the (B, H, T, T) product is built: ||q - k||^2 = |q|^2 - 2 q.k + |k|^2
        # Done in float32: the expansion cancels O(d_k) terms against each other, and
        # bfloat16 autocast would round away most of the (much smaller) result
        qf, kf = q.float(), k.float()
        q2 = (qf * qf).sum(-1, keepdim=True)                    # dimension (B, H, T, 1)
        k2 = (kf * kf).sum(-1, keepdim=True).transpose(-1, -2)  # dimension (B, H, 1, T)
        qk = qf @ kf.transpose(-1, -2)                          # dimension (B, H, T, T)
        sim = -(q2 - 2 * qk + k2)

        # Lp magnitude term of Song et al. (the squared norm in Prop. 1, generalized to Lp)
        mag_q = qf.abs().pow(self.p).sum(-1, keepdim=True).pow(2.0 / self.p)
        mag_k = kf.abs().pow(self.p).sum(-1, keepdim=True).pow(2.0 / self.p).transpose(-1, -2)
        logits = (sim + mag_q + mag_k) / (2.0 * math.sqrt(d))

        # Causal mask and softmax, also in float32 for the same reason
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        logits = logits.masked_fill(~mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        y = (att @ v).to(x.dtype)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


def build_attention(kind, d_model, n_head, p=2.0, dropout=0.0):
    """
    Factory for attention modules across models.

    kind: "qk" focused attention, "std" generalized standard scaling,
    "rmsnorm_qk" the RMSNorm baseline, "ika" the Song et al. baseline
    """
    if kind == "qk":
        return LpCausalSelfAttention(d_model, n_head, p=p, mode="qk", dropout=dropout)
    if kind == "std":
        return LpCausalSelfAttention(d_model, n_head, p=p, mode="std", dropout=dropout)
    if kind == "rmsnorm_qk":
        return RMSNormQKAttention(d_model, n_head, p=p, dropout=dropout)
    if kind == "ika":
        return ImplicitKernelAttention(d_model, n_head, p=p, dropout=dropout)
    raise ValueError(f"unknown attention kind: {kind}")
