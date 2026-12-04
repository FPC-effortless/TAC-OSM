"""Reproducible primitive checks at COMPACT-OCR-003's unchanged tolerances."""
from pathlib import Path
import argparse
import hashlib
import json
from unittest import mock
import torch
from torch.nn import functional as F
from independent_batch_norm import apply_frozen_batch_norm


def metrics(a, b):
    a, b = a.detach(), b.detach()
    return {"max_absolute": float((a-b).abs().max()), "unequal_elements": int((a != b).count_nonzero()), "elements": a.numel()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path(__file__).with_suffix('.json'))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite evidence; select a new --output path')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    tolerances = {"float32": {"atol": 2e-4, "rtol": 2e-3}, "float64": {"atol": 1e-7, "rtol": 1e-5}}
    rows = []
    for dtype in (torch.float32, torch.float64):
        for seed, shape in ((743, (2,32,17,13)), (744, (1,24,24,13)), (745, (3,8,3,5))):
            g = torch.Generator().manual_seed(seed)
            x = torch.randn(shape, generator=g, dtype=dtype).requires_grad_()
            mean = torch.randn(shape[1], generator=g, dtype=dtype)
            var = torch.exp(torch.randn(shape[1], generator=g, dtype=dtype) * 3)
            weight = torch.randn(shape[1], generator=g, dtype=dtype).requires_grad_()
            bias = torch.randn(shape[1], generator=g, dtype=dtype).requires_grad_()
            grad = torch.randn(shape, generator=g, dtype=dtype)
            original_mean, original_var = mean.clone(), var.clone()
            native = F.batch_norm(x, mean, var, weight, bias, training=False, eps=1e-5)
            independent = apply_frozen_batch_norm(x, weight, bias, mean, var)
            gn = torch.autograd.grad(native, (x,weight,bias), grad)
            gi = torch.autograd.grad(independent, (x,weight,bias), grad)
            assert torch.equal(original_mean, mean) and torch.equal(original_var, var)
            tol = tolerances[str(dtype).split('.')[-1]]
            pairs = [('forward', native, independent)] + list(zip(('input_gradient', 'weight_gradient','bias_gradient'), gn, gi))
            failures = []
            for name, a, b in pairs:
                try: torch.testing.assert_close(a,b,**tol)
                except AssertionError as exc: failures.append({'name':name,'error':str(exc)})
            rows.append({'dtype':str(dtype), 'seed':seed, 'shape':list(shape), 'status':'PASS' if not failures else 'FAIL', 'errors':{name:metrics(a,b) for name,a,b in pairs}, 'failures':failures})
    # This is an input/affine-parameter finite-difference check in FP64,
    # using the SAME atol/rtol as the original FP64 correspondence gate.
    g = torch.Generator().manual_seed(746)
    dtype = torch.float64
    x = torch.randn((1,3,2,3),generator=g,dtype=dtype).requires_grad_()
    w = torch.randn(3,generator=g,dtype=dtype).requires_grad_()
    b = torch.randn(3,generator=g,dtype=dtype).requires_grad_()
    m = torch.randn(3,generator=g,dtype=dtype)
    v = torch.exp(torch.randn(3,generator=g,dtype=dtype))
    gradcheck = torch.autograd.gradcheck(lambda x,w,b:apply_frozen_batch_norm(x,w,b,m,v), (x,w,b), eps=1e-6, atol=1e-7, rtol=1e-5)
    # Deliberate cancellation shows source correspondence does not imply that
    # the source affine evaluation is closest to the exact-real equation.
    x = torch.tensor([9999.75,10000.,10000.25,10000.5],dtype=torch.float32).reshape(1,1,2,2).requires_grad_()
    w = torch.tensor([0.33333],requires_grad=True)
    b = torch.tensor([-0.001],requires_grad=True)
    m = torch.tensor([10000.]);v=torch.tensor([0.072337])
    yn = F.batch_norm(x,m,v,w,b,training=False,eps=1e-5)
    yi = apply_frozen_batch_norm(x,w,b,m,v)
    torch.testing.assert_close(yn, yi, **tolerances['float32'])
    yl = (x-m.reshape(1,1,1,1))*(v+1e-5).rsqrt().reshape(1,1,1,1)*w.reshape(1,1,1,1)+b.reshape(1,1,1,1)
    real = (x.double()-m.double().reshape(1,1,1,1))*(v.double()+1e-5).rsqrt().reshape(1,1,1,1)*w.double().reshape(1,1,1,1)+b.double().reshape(1,1,1,1)
    cancellation={'native_vs_independent':metrics(yn,yi),'native_vs_literal':metrics(yn,yl),'native_vs_fp64_real_equation':metrics(yn.double(),real),'literal_vs_fp64_real_equation':metrics(yl.double(),real),'native_values':yn.detach().flatten().tolist(),'literal_values':yl.detach().flatten().tolist()}
    # The reference must keep working when high-level native BN entry points
    # are unavailable. The native comparison above is only the test oracle.
    with mock.patch.object(F, 'batch_norm', side_effect=AssertionError('native BN called')), \
         mock.patch.object(torch, 'batch_norm', side_effect=AssertionError('native BN called')), \
         mock.patch.object(torch, 'native_batch_norm', side_effect=AssertionError('native BN called')):
        independent_only = apply_frozen_batch_norm(x,w,b,m,v)
        torch.autograd.grad(independent_only, (x,w,b), torch.ones_like(x))
    # The source dispatch is different for a noncontiguous cotangent. Reject
    # that unqualified path instead of accepting it under the NCHW claim.
    rejected_noncontiguous_gradient = False
    noncontiguous_grad = torch.ones_like(x).transpose(-1,-2)
    assert not noncontiguous_grad.is_contiguous()
    try:
        torch.autograd.grad(apply_frozen_batch_norm(x,w,b,m,v), (x,w,b), noncontiguous_grad)
    except ValueError as exc:
        rejected_noncontiguous_gradient = 'contiguous NCHW output gradients' in str(exc)
    assert rejected_noncontiguous_gradient
    payload={'status':'PASS' if all(r['status']=='PASS' for r in rows) and gradcheck else 'FAIL','scope':'independent primitive source-arithmetic correspondence, not whole OCR qualification','torch':torch.__version__,'torch_git_version':torch.version.git_version,'cpu_capability':torch.backends.cpu.get_cpu_capability(),'threads':1,'tolerances_unchanged':tolerances,'rows':rows,'fp64_gradcheck':{'pass':gradcheck,'eps':1e-6,'atol':1e-7,'rtol':1e-5},'cancellation':cancellation,'optimizer_steps':0,'source_sha256':hashlib.sha256(Path(__file__).with_name('independent_batch_norm.py').read_bytes()).hexdigest(),'checker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limits':'Parameter reductions use the source precision structure but a separately expressed tensor-sum tree; no all-input, cross-CPU, CUDA, or mixed-precision equivalence claim.'}
    payload['cancellation']['native_independent_assert_close'] = True
    payload['native_bn_entrypoints_disabled_check'] = True
    payload['noncontiguous_output_gradient_rejected'] = rejected_noncontiguous_gradient
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(payload,indent=2))
    if payload['status']!='PASS': raise SystemExit(1)


if __name__=='__main__':main()
