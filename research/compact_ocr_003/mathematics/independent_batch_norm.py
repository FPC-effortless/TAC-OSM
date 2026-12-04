"""Independent finite-source frozen BatchNorm for the pinned CPU check.

This module uses tensor arithmetic only: no batch_norm/native_batch_norm call,
no candidate normalization module forward, and no native backward invocation.
It models the NCHW-contiguous eval branch reviewed in PyTorch's CPU kernel at
commits d38164a545b4a4e4e0cf73ce67173f70574890b6 and
5811a8d7da873dd699ff6687092c225caffcf1bb (identical file blob).

Forward collects alpha=invstd*gamma and beta=beta_parameter-mean*alpha;
the observed wheel's CPU dispatch contracts arithmetic where applicable.
torch.addcmul expresses these operations independently of BatchNorm and was
checked under AVX512, AVX2, and DEFAULT dispatch on the same host.

Backward computes its inverse in FP64 before rounding to the input dtype,
and uses (dy*invstd)*gamma, not dy*(invstd*gamma). For affine gradients each
spatial plane is reduced in input dtype, then batch partials are accumulated
in FP64, as in the source. Tensor sum has its own within-plane reduction tree;
therefore parameter gradients are checked with the original tolerances and
are not claimed to be bit-for-bit source reductions for every shape/CPU.

The equations are a first-order AD correspondence reference, not the literal
derivative of rounded arithmetic as a discontinuous mathematical function.
Frozen running statistics are constants. CPU FP32/FP64 NCHW with nontrivial
spatial planes only; channels-last, singleton planes, CUDA, mixed precision,
and training-mode BatchNorm need separate source qualification.
"""
from __future__ import annotations

import torch


EXPECTED_TORCH_VERSION = "2.9.1+cpu"
EXPECTED_TORCH_GIT_VERSION = "5811a8d7da873dd699ff6687092c225caffcf1bb"
QUALIFIED_CPU_CAPABILITIES = ("AVX512", "AVX2", "DEFAULT")


def validate_runtime():
    if (str(torch.__version__) != EXPECTED_TORCH_VERSION or
            torch.version.git_version != EXPECTED_TORCH_GIT_VERSION):
        raise ValueError("Frozen BatchNorm finite-source reference requires the qualified PyTorch build")
    if torch.backends.cpu.get_cpu_capability() not in QUALIFIED_CPU_CAPABILITIES:
        raise ValueError("Frozen BatchNorm CPU dispatch has not been qualified")
    if torch.get_num_threads() != 1:
        raise ValueError("Frozen BatchNorm reference requires the qualified one-thread execution")


class _PinnedFrozenBatchNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, running_mean, running_var, eps):
        validate_runtime()
        if x.device.type != "cpu" or x.dtype not in (torch.float32, torch.float64):
            raise ValueError("Frozen BatchNorm reference is qualified only for CPU FP32/FP64")
        if x.ndim != 4 or not x.is_contiguous() or x.shape[-2] * x.shape[-1] <= 1:
            raise ValueError("Frozen BatchNorm reference requires contiguous NCHW with spatial size > 1")
        if running_mean.requires_grad or running_var.requires_grad:
            raise ValueError("Frozen BatchNorm running statistics must be constants")
        if any(p.device != x.device or p.dtype != x.dtype or p.shape != (x.shape[1],)
               for p in (weight, bias, running_mean, running_var)):
            raise ValueError("Frozen BatchNorm parameters/buffers must match channel count, device and dtype")
        shape = (1, -1, 1, 1)
        inv_forward = (running_var + eps).rsqrt()
        alpha = inv_forward * weight
        beta = torch.addcmul(bias, -running_mean, alpha)
        output = torch.addcmul(beta.reshape(shape), x, alpha.reshape(shape))
        inv_backward = (running_var.double() + float(eps)).rsqrt().to(dtype=x.dtype)
        ctx.save_for_backward(x, weight, running_mean, inv_backward)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # The native dispatcher selects a different arithmetic path for a
        # noncontiguous cotangent. Do not silently claim that path was checked.
        if not grad_output.is_contiguous():
            raise ValueError("Frozen BatchNorm reference requires contiguous NCHW output gradients")
        x, weight, mean, invstd = ctx.saved_tensors
        shape = (1, -1, 1, 1)
        grad_input = (grad_output * invstd.reshape(shape)) * weight.reshape(shape)
        centered_product = (x - mean.reshape(shape)) * grad_output
        # Source vec::map2_reduce_all returns scalar_t per spatial plane;
        # source accscalar_t is double for both FP32 and FP64 CPU branches.
        dot = centered_product.flatten(2).sum(-1).sum(0, dtype=torch.float64)
        total = grad_output.flatten(2).sum(-1).sum(0, dtype=torch.float64)
        grad_weight = (dot * invstd.double()).to(dtype=x.dtype)
        grad_bias = total.to(dtype=x.dtype)
        return grad_input, grad_weight, grad_bias, None, None, None


def frozen_batch_norm(x, p):
    if p.training:
        raise ValueError("Expected frozen BatchNorm statistics (eval mode)")
    return _PinnedFrozenBatchNorm.apply(x, p.weight, p.bias, p.running_mean, p.running_var, p.eps)


def apply_frozen_batch_norm(x, weight, bias, running_mean, running_var, eps=1e-5):
    return _PinnedFrozenBatchNorm.apply(x, weight, bias, running_mean, running_var, eps)
