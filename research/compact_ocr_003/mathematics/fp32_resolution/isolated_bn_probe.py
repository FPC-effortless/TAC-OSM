"""Independent arithmetic diagnosis; no OCR correspondence gate is upgraded."""
from pathlib import Path
import hashlib
import json
import torch
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
g = torch.Generator().manual_seed(743)
records = []
for dtype in (torch.float32, torch.float64):
    x = torch.randn(2, 32, 17, 13, generator=g, dtype=dtype).requires_grad_()
    mean = torch.randn(32, generator=g, dtype=dtype)
    var = torch.exp(torch.randn(32, generator=g, dtype=dtype) * 3)
    weight = torch.randn(32, generator=g, dtype=dtype).requires_grad_()
    bias = torch.randn(32, generator=g, dtype=dtype).requires_grad_()
    grad = torch.randn(x.shape, generator=g, dtype=dtype)
    eps = 1e-5
    native = F.batch_norm(x, mean, var, weight, bias, training=False, eps=eps)
    gn = torch.autograd.grad(native, (x, weight, bias), grad)
    for inv_mode in ("rsqrt", "sqrt_reciprocal"):
        for affine in (False, True):
            for fma_beta, fma_output in ((False, False), (True, False), (False, True), (True, True)) if affine else ((False, False),):
                inv = (var + eps).rsqrt() if inv_mode == "rsqrt" else (var + eps).sqrt().reciprocal()
                if affine:
                    alpha = inv * weight
                    beta = torch.addcmul(bias, -mean, alpha) if fma_beta else bias - mean * alpha
                    alpha, beta = alpha[None, :, None, None], beta[None, :, None, None]
                    y = torch.addcmul(beta, x, alpha) if fma_output else x * alpha + beta
                else:
                    y = (x - mean[None, :, None, None]) * inv[None, :, None, None] * weight[None, :, None, None] + bias[None, :, None, None]
                gr = torch.autograd.grad(y, (x, weight, bias), grad)
                metrics = lambda a, b: {"max_abs": float((a.detach() - b.detach()).abs().max()), "neq": int((a.detach() != b.detach()).count_nonzero()), "count": a.numel()}
                records.append({"dtype": str(dtype), "inverse": inv_mode, "affine": affine, "fma_beta": fma_beta, "fma_output": fma_output, "forward": metrics(native, y), "grad_input": metrics(gn[0],gr[0]), "grad_weight": metrics(gn[1],gr[1]), "grad_bias": metrics(gn[2],gr[2])})
    # Source backward precision and explicit multiplication association only.
    inv_back = (var.double() + eps).sqrt().reciprocal().to(dtype)
    gx = (grad * inv_back[None, :, None, None]) * weight[None, :, None, None]
    gw = ((x - mean[None, :, None, None]) * grad).sum((0,2,3)) * inv_back
    gb = grad.sum((0,2,3))
    records.append({"dtype": str(dtype), "mode": "explicit_backward_simple_reduction", "grad_input": metrics(gn[0], gx), "grad_weight": metrics(gn[1], gw), "grad_bias": metrics(gn[2], gb)})
payload = {"scope": "isolated CPU arithmetic diagnosis, not whole OCR qualification", "torch": torch.__version__, "git_version": torch.version.git_version, "cpu_capability": torch.backends.cpu.get_cpu_capability(), "threads": 1, "seed": 743, "optimizer_steps": 0, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rows": records}
Path(__file__).with_suffix('.json').write_text(json.dumps(payload, indent=2) + '\n')
print(json.dumps(payload, indent=2))
