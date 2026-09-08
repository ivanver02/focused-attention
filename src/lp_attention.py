"""
lp_attention.py
================
FlashAttention-compatible implementation of *focused attention* (Lp-QKNorm)
and of the generalized standard scaled-dot-product attention.

Key idea (verified as an exact identity):
    * QK family:  softmax(alpha * Qhat . Khat^T) V
                  == SDPA(alpha*Qhat, Khat, V, scale=1.0)
      where Qhat, Khat are the Lp-normalized queries/keys and the learnable
      per-head gain alpha is *folded into the query* so that gradients still
      flow through the fused kernel.
    * std family: softmax(QK^T / d_k^{1/p}) V
                  == SDPA(Q, K, V, scale=d_k^{-1/p}).

Because the p-dependence lives entirely in (a) a cheap row-wise normalization
of Q,K, or (b) a scalar softmax scale, torch.nn.functional.scaled_dot_product_
attention dispatches to the FlashAttention-2 kernel for EVERY value of p and
BOTH families (bf16/fp16, causal, no explicit mask). This removes the "3x
slower / incompatible with Flash Attention" limitation reported by the
reviewers of the first submission.

Requires PyTorch >= 2.1 (for the `scale=` argument of SDPA).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def lp_normalize(x: torch.Tensor, p: float, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Row-wise Lp normalization, numerically stable for large p and p=inf.

    ||x||_p = m * (sum (|x|/m)^p)^{1/p}, with m = max|x| along `dim`,
    which avoids overflow of |x|^p for large p. p may be float('inf').
    """
    m = x.abs().amax(dim=dim, keepdim=True).clamp_min(eps)
    if math.isinf(p):
        return x / m
    norm = m * x.abs().div(m).pow(p).sum(dim=dim, keepdim=True).pow(1.0 / p)
    return x / norm.clamp_min(eps)


class LpCausalSelfAttention(nn.Module):
    """Causal multi-head self-attention with Lp normalization.

    Parameters
    ----------
    d_model : int         embedding dimension
    n_head  : int         number of heads
    p       : float       the Lp exponent (use float('inf') for the max-metric)
    mode    : str         "qk"  -> focused attention (Lp-QKNorm, our proposal)
                          "std" -> generalized standard scaling (d_k^{-1/p})
    dropout : float       attention/residual dropout
    learnable_alpha : bool  whether the per-head gain is trained (qk mode only)
    alpha_init : float    initial value of the (softplus) gain; default sqrt(d_k)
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
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        if mode == "qk":
            target = alpha_init if alpha_init is not None else math.sqrt(self.d_k)
            # invert softplus so that softplus(raw) == target at init
            raw0 = math.log(math.expm1(target))
            self.alpha_raw = nn.Parameter(torch.full((n_head,), raw0),
                                          requires_grad=learnable_alpha)
        else:
            self.register_parameter("alpha_raw", None)
            self._std_scale = self.d_k ** (-1.0 / self.p)

    def alpha(self):
        return F.softplus(self.alpha_raw)  # (n_head,), strictly positive

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)  # (B, H, T, d_k)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)

        if self.mode == "qk":
            q = lp_normalize(q, self.p)
            k = lp_normalize(k, self.p)
            q = q * self.alpha().view(1, self.n_head, 1, 1)  # fold gain into query
            scale = 1.0
        else:
            scale = self._std_scale

        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
            scale=scale,
        )  # -> FlashAttention-2 kernel under bf16/fp16 autocast
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


# --------------------------------------------------------------------------- #
# Reviewer-requested baselines (R1-4, R1-5), all Flash-compatible.
# --------------------------------------------------------------------------- #

class RMSNormQKAttention(LpCausalSelfAttention):
    """QK normalization using RMSNorm instead of Lp (baseline for R1-5).

    RMSNorm on q,k is L2 normalization up to a fixed sqrt(d_k) factor with a
    learned per-dim gain; here we use the standard learned-gain form and let
    the head gain absorb the scale, so it dispatches to Flash exactly as above.
    """

    def __init__(self, d_model, n_head, dropout=0.0, **kw):
        super().__init__(d_model, n_head, p=2.0, mode="qk", dropout=dropout)
        self.g_q = nn.Parameter(torch.ones(self.d_k))
        self.g_k = nn.Parameter(torch.ones(self.d_k))

    def _rms(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-8)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.d_model, dim=2)
        q = q.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        q = self._rms(q) * self.g_q
        k = self._rms(k) * self.g_k
        q = q * self.alpha().view(1, self.n_head, 1, 1)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0, scale=1.0)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class ImplicitKernelAttention(nn.Module):
    """Song et al. (2021) Implicit Kernel Attention, Lp magnitude variant (R1-4).

    Reproduces the decomposition: RBF similarity on q,k plus an Lp-magnitude
    term exp(-||.||_p). This is NOT Flash-compatible in general (custom logits),
    so it is provided only for the small/medium comparison runs the reviewer
    asked for, with an explicit eager path. Kept intentionally faithful rather
    than fast.
    """

    def __init__(self, d_model, n_head, p=2.0, dropout=0.0, gamma_init=1.0):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.d_k = n_head, d_model // n_head
        self.p = float(p)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.log_gamma = nn.Parameter(torch.full((n_head,), math.log(gamma_init)))

    def forward(self, x):
        B, T, C = x.shape
        d = self.d_k
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, d).transpose(1, 2)
        k = k.view(B, T, self.n_head, d).transpose(1, 2)
        v = v.view(B, T, self.n_head, d).transpose(1, 2)
        gamma = self.log_gamma.exp().view(1, -1, 1, 1)
        # RBF similarity term  -gamma ||q-k||^2  (expanded, per query-key pair)
        q2 = (q * q).sum(-1, keepdim=True)                      # (B,H,T,1)
        k2 = (k * k).sum(-1, keepdim=True).transpose(-1, -2)    # (B,H,1,T)
        qk = q @ k.transpose(-1, -2)                            # (B,H,T,T)
        sim = -gamma * (q2 - 2 * qk + k2)
        # Lp magnitude term (Song et al.): subtract ||q||_p and ||k||_p scales
        mag_q = q.abs().pow(self.p).sum(-1, keepdim=True).pow(1.0 / self.p)
        mag_k = k.abs().pow(self.p).sum(-1, keepdim=True).pow(1.0 / self.p).transpose(-1, -2)
        logits = sim - mag_q - mag_k
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        logits = logits.masked_fill(~mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.proj(y))


def build_attention(kind, d_model, n_head, p=2.0, dropout=0.0):
    """Factory used by the training harness / config sweep."""
    if kind == "qk":
        return LpCausalSelfAttention(d_model, n_head, p=p, mode="qk", dropout=dropout)
    if kind == "std":
        return LpCausalSelfAttention(d_model, n_head, p=p, mode="std", dropout=dropout)
    if kind == "rmsnorm_qk":
        return RMSNormQKAttention(d_model, n_head, dropout=dropout)
    if kind == "ika":
        return ImplicitKernelAttention(d_model, n_head, p=p, dropout=dropout)
    raise ValueError(f"unknown attention kind: {kind}")
