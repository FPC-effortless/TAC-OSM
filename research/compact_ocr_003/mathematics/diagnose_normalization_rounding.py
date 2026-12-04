"""No-fit full-graph diagnosis on the original FP32 pixels and model state."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import torch
from torch.nn import functional as F


def digest(t):
    raw = t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def metrics(a, b):
    a, b = a.detach().double(), b.detach().double()
    delta = (a-b).abs()
    return {'max_absolute': float(delta.max()), 'relative_l2': float((a-b).norm()/a.norm().clamp_min(1e-300)),
            'elements': a.numel(), 'unequal_elements': int(delta.count_nonzero())}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--fixture-output',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--disable-mkldnn',action='store_true')
    parser.add_argument('--same-fixture-fp64',action='store_true')
    args=parser.parse_args()
    if args.output.exists(): parser.error('Refusing to overwrite evidence; select a new --output path')
    if args.fixture_output and args.fixture_output.exists(): parser.error('Refusing to overwrite fixture')
    sys.path.insert(0,str(args.source.resolve()))
    import whole_graph_reference as reference
    from independent_batch_norm import frozen_batch_norm as corrected
    from compact_ocr_v2.inventory import candidate_configs
    from compact_ocr_v2.models import CompactOCRv2
    import transformers
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if args.disable_mkldnn: torch.backends.mkldnn.enabled=False
    config=next(c for c in candidate_configs() if c.size=='tiny' and c.family=='cog_unified' and c.track=='publisher_alphabet')
    model=CompactOCRv2(config,args.assets).train()
    x=torch.rand((2,3,48,41),generator=torch.Generator().manual_seed(9350))*2-1
    x[0,:,:,25:]=float('nan');x[1,:,:,37:]=float('inf')
    widths=torch.tensor([25,37]);targets=torch.tensor([2,2,3,4]);target_lengths=torch.tensor([2,2])
    named=list(model.named_parameters());names=['input_pixels']+[n for n,_ in named]
    target='frontend.backbone.encoder.blocks.0.blocks.0.token_squeeze_excitation.convolutions.0.weight'
    ti=names.index(target);coord=(6,11,0,0)
    tol={'atol':2e-4,'rtol':2e-3}
    original=reference.literal_frozen_batch_norm
    saved_bn=reference.frozen_batch_norm
    def affine_unfused(x,p):
        shape=(1,-1,1,1);a=(p.running_var+p.eps).rsqrt()*p.weight
        b=p.bias-p.running_mean*a
        return x*a.reshape(shape)+b.reshape(shape)
    def affine_fused(x,p):
        shape=(1,-1,1,1);a=(p.running_var+p.eps).rsqrt()*p.weight
        b=torch.addcmul(p.bias,-p.running_mean,a)
        return torch.addcmul(b.reshape(shape),x,a.reshape(shape))
    def native(x,p):
        return F.batch_norm(x,p.running_mean,p.running_var,p.weight,p.bias,training=False,eps=p.eps)
    def run(m,xx,is_reference):
        xx=xx.detach().clone().requires_grad_()
        yy,ll=reference.recognizer_reference(m,xx,widths) if is_reference else m(xx,widths)
        loss=reference.ctc_reference(yy,ll,[[2,2],[3,4]]) if is_reference else F.ctc_loss(yy,targets,ll,target_lengths,blank=0,reduction='mean',zero_infinity=False)
        gradients=torch.autograd.grad(loss,(xx,)+tuple(m.parameters()))
        return yy.detach(),float(loss.detach()),gradients
    def compare(a,b,threshold):
        failures=[];max_absolute=(0.,'');max_ratio=(0.,'')
        for name,ga,gb in zip(names,a,b,strict=True):
            assert torch.isfinite(ga).all() and torch.isfinite(gb).all(),name
            delta=(ga-gb).abs();allowed=threshold['atol']+threshold['rtol']*gb.abs()
            failed=delta>allowed
            if failed.any(): failures.append({'tensor':name,'elements':int(failed.sum()),'maximum_absolute':float(delta[failed].max())})
            if float(delta.max())>max_absolute[0]:max_absolute=(float(delta.max()),name)
            ratio=float((delta/allowed).max())
            if ratio>max_ratio[0]:max_ratio=(ratio,name)
        return {'gradient_tolerance_failures':failures,'gradient_max_absolute_error':max_absolute[0],
                'gradient_max_error_tensor':max_absolute[1],'max_tolerance_fraction':max_ratio[0],
                'max_tolerance_fraction_tensor':max_ratio[1],
                'parameter_gradient_tensors_compared':len(named),'parameter_gradient_elements_compared':sum(p.numel() for _,p in named),
                'target_gradient':float(b[ti][coord]),'target_absolute_error':float((a[ti][coord]-b[ti][coord]).abs()),
                'target_relative_l2_error':float((a[ti]-b[ti]).double().norm()/a[ti].double().norm()),
                'padding_gradient_max':max(float(b[0][0,:,:,25:].abs().max()),float(b[0][1,:,:,37:].abs().max()))}
    ya,la,ga=run(model,x,False)
    payload={'status':'RUNNING','scope':'no-fit normalization arithmetic diagnosis; no historical receipt overwritten',
             'config':config.to_dict(),'image_seed':9350,'widths':widths.tolist(),'allocated_width':41,'target_ids':[[2,2],[3,4]],
             'input_sha256':digest(x),'state_sha256':{n:digest(t.reshape(-1)) for n,t in model.state_dict().items()},
             'torch':torch.__version__,'torch_git_version':torch.version.git_version,'transformers':transformers.__version__,
             'cpu_capability':torch.backends.cpu.get_cpu_capability(),'mkldnn_enabled':torch.backends.mkldnn.enabled,
             'environment':{k:os.environ.get(k) for k in ['ATEN_CPU_CAPABILITY','MKL_CBWR','MKL_ENABLE_INSTRUCTIONS','ONEDNN_MAX_CPU_ISA','DNNL_MAX_CPU_ISA']},
             'python':sys.version,'platform':platform.platform(),'torch_build':torch.__config__.show(),'threads':1,
             'native_target_gradient':float(ga[ti][coord]),'target_tensor':target,'target_coordinate':list(coord),
             'tolerances_unchanged':tol,'optimizer_steps':0,'real_ocr_samples_scored':0,
             'candidate_sha256':hashlib.sha256(Path(__file__).with_name('independent_batch_norm.py').read_bytes()).hexdigest(),
             'reference_sha256':hashlib.sha256(Path(reference.__file__).read_bytes()).hexdigest(),
             'checker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':[]}
    if args.fixture_output:
        from safetensors.torch import save_file
        args.fixture_output.parent.mkdir(parents=True,exist_ok=True)
        save_file({'images':x,'widths':widths,'targets':targets,'target_lengths':target_lengths},str(args.fixture_output))
        payload['fixture_file_sha256']=hashlib.sha256(args.fixture_output.read_bytes()).hexdigest()
    def save():
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(payload,indent=2)+'\n')
    try:
        for name,fn in [('original_centered_equation',original),('affine_unfused_autograd',affine_unfused),('affine_fused_autograd',affine_fused),('independent_source_ad',corrected),('native_bn_diagnostic_only',native)]:
            reference.frozen_batch_norm=fn
            yr,lr,gr=run(model,x,True)
            result={'mode':name,'forward':metrics(ya,yr),'ctc_absolute_error':abs(la-lr),**compare(ga,gr,tol)}
            result['forward_within_tolerance']=bool(torch.allclose(ya,yr,**tol))
            result['ctc_within_tolerance']=abs(la-lr)<=tol['atol']+tol['rtol']*abs(lr)
            result['status']='PASS' if (not result['gradient_tolerance_failures'] and result['forward_within_tolerance'] and result['ctc_within_tolerance']) else 'FAIL_NUMERICAL_TOLERANCE'
            payload['rows'].append(result);save()
            print(json.dumps({k:result[k] for k in ['mode','status','target_gradient','target_absolute_error','max_tolerance_fraction']}),flush=True)
        if args.same_fixture_fp64:
            model64=copy.deepcopy(model).double();x64=x.double()
            y64,l64,g64=run(model64,x64,False)
            precision={'scope':'same FP32 weights and pixels cast to FP64; not a newly generated FP64 fixture',
                       'same_input_values':bool(torch.equal(torch.nan_to_num(x).double(),torch.nan_to_num(x64,nan=0.,posinf=float(torch.finfo(torch.float32).max),neginf=float(torch.finfo(torch.float32).min)))),
                       'native_target_gradient_fp64':float(g64[ti][coord]),
                       'native_fp32_target_error_vs_fp64':float(abs(ga[ti][coord].double()-g64[ti][coord])),
                       'native_logprob_fp32_vs_fp64':metrics(y64,ya.double()),'rows':[]}
            for name,fn in [('original_centered_equation',original),('independent_source_ad',corrected)]:
                reference.frozen_batch_norm=fn
                yr,lr,gr=run(model64,x64,True)
                torch.testing.assert_close(y64,yr,atol=1e-7,rtol=1e-5)
                assert abs(l64-lr)<=1e-7+1e-5*abs(lr)
                comparison=compare(g64,gr,{'atol':1e-7,'rtol':1e-5})
                assert not comparison['gradient_tolerance_failures']
                precision['rows'].append({'mode':name,'forward':metrics(y64,yr),'ctc_absolute_error':abs(l64-lr),**comparison})
            for row in payload['rows']:
                row['target_absolute_error_vs_same_fixture_native_fp64']=abs(row['target_gradient']-precision['native_target_gradient_fp64'])
            payload['same_fixture_fp64']=precision
        payload['status']='DIAGNOSIS_COMPLETE'
        payload['corrected_reference_pass']=next(r for r in payload['rows'] if r['mode']=='independent_source_ad')['status']=='PASS'
    except Exception as exc:
        payload['status']='FAIL_DIAGNOSTIC'
        payload['error']=str(exc)
        raise
    finally:
        reference.frozen_batch_norm=saved_bn
        save()
    if not payload['corrected_reference_pass']: raise SystemExit(1)


if __name__=='__main__':main()
