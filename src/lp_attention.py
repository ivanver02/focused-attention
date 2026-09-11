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
import torch
import torch.nn as nn
import torch.nn.functional as F


# Bump this whenever the attention math changes. Run records store the version
# they were produced with, and the trainers archive (never delete) a record
# whose version is older before retraining it, so a code fix cannot be masked
# by the run cache.
ATTN_IMPL_VERSION = 1


def lp_normalize(x: torch.Tensor, p: float, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Lp normalization of each row, stable for large p and for p = inf"""

    # Factored by the row max: ||x||_p = m * (sum (|x|/m)^p)^{1/p}, so |x|^p never overflows
    m = x.abs().amax(dim=dim, keepdim=True).clamp_min(eps)
    if math.isinf(p):
        return x / m
    norm = m * x.abs().div(m).pow(p).sum(dim=dim, keepdim=True).pow(1.0 / p)
    return x / norm.clamp_min(eps)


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
    alpha_init: initial value of the softplus gain, defaults to d_k^{1/p},
        which is sqrt(d_k) at p=2 and keeps the initial attention scale
        comparable across p because unit-Lp rows have larger dot products as p
        grows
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
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        # Gain alpha per head, parameterized through a softplus so it stays
        # positive. The default initial value reproduces sqrt(d_k)
        if mode == "qk":
            # A fixed sqrt(d_k) is only calibrated for p=2: unit-Lp rows have
            # larger dot products as p grows, so the initial logits would grow
            # (0.99 -> 9.82 from p=2 to p=inf) and the softmax would start
            # saturated. d_k^{1/p} is the family's own temperature and reduces
            # to sqrt(d_k) at p=2.
            target = alpha_init if alpha_init is not None else self.d_k ** (1.0 / self.p)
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
    QK normalization with RMSNorm, generalized to Lp through the p exponent

    RMSNorm is the p=2 case of Lp normalization up to the d_k^{1/p} scale that
    keeps each row at the norm RMSNorm gives it (unit root-mean-square, so an
    L2 norm of sqrt(d_k)). The per-head gain therefore starts at d_k^{-1/p}
    (= d_k^{-1/2} at p=2) so the initial logits match the qk family across p,
    and the learned per-dimension gains absorb any deviation. p=2 stays
    bit-identical to plain RMSNorm; p != 2 uses the Lp norm with the same
    gains. It dispatches to Flash, like the qk mode.
    """

    def __init__(self, d_model, n_head, p=2.0, dropout=0.0, **kw):
        # d_k^{-1/p} keeps the initial attention scale constant across p; the
        # old fixed d_k^{-1/2} made the initial logits shrink with p (1.01 ->
        # 0.16 from p=2 to p=inf) and left large-p attention under-focused.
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
        """
        p=2 is bit-identical to plain RMSNorm so the existing p=2 records stay
        valid; every other p uses the Lp norm with the same d_k^{1/p} scale
        """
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

    Combines RBF similarity on (q, k) with an Lp-norm magnitude penalty.
    Uses custom logits evaluated in standard (eager) PyTorch.
    """

    def __init__(self, d_model, n_head, p=2.0, dropout=0.0, gamma_init=1.0):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.d_k = n_head, d_model // n_head
        self.p = float(p)
        self.family = "ika"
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

        # RBF similarity, expanded so the (B, H, T, T) product is built: ||q - k||^2 = |q|^2 - 2 q.k + |k|^2
        q2 = (q * q).sum(-1, keepdim=True)                      # dimension (B, H, T, 1)
        k2 = (k * k).sum(-1, keepdim=True).transpose(-1, -2)    # dimension (B, H, 1, T)
        qk = q @ k.transpose(-1, -2)                            # dimension (B, H, T, T)
        sim = -gamma * (q2 - 2 * qk + k2)

        # Lp magnitude term of Song et al., subtracting the vector scales
        mag_q = q.abs().pow(self.p).sum(-1, keepdim=True).pow(1.0 / self.p)
        mag_k = k.abs().pow(self.p).sum(-1, keepdim=True).pow(1.0 / self.p).transpose(-1, -2)
        logits = sim - mag_q - mag_k

        # Causal mask and softmax. Evaluated eagerly due to custom distance-based logits
        mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        logits = logits.masked_fill(~mask, float("-inf"))
        att = torch.softmax(logits, dim=-1)
        y = att @ v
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
