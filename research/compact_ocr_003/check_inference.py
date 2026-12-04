"""Bounded constructed engineering verification; no data, fitting, or OCR score."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import torch

def locate_study():
    for ancestor in Path(__file__).resolve().parents:
        for relative in ("compact_ocr_002", "TAC-OSM/research/compact_ocr_002"):
            candidate = ancestor / relative
            if (candidate / "compact_ocr_v2/cog/scaled_cog.py").is_file():
                return candidate
    raise FileNotFoundError("Place this sidecar beside the preserved compact_ocr_002 study")


STUDY = locate_study()
sys.path.insert(0, str(STUDY))
from compact_ocr_v2.cog.scaled_cog import ScaledCogConfig, ScaledCogVisualMixer
if Path(__file__).with_name("inference.py").is_file():
    import inference as backend
else:
    from runtime import cog_inference as backend
forward_inference = backend.forward_inference
_prepare_routes = backend._prepare_routes
_dense_slot_message = backend._dense_slot_message
_compact_slot_message = backend._compact_slot_message


def digest(model):
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def cfg_from_row(row):
    c = row["config"]
    return ScaledCogConfig(width=c["width"], layers=c["layers"],
        ff_widths=(c["ff_width"],)*c["layers"], slots=c["slots"],
        background_key_dim=c["key_dim"], payload_dim=c["value_dim"],
        payload_categories=c["value_dim"], unified_side=c["family"] == "cog_unified",
        side_dim=c["side_dim"], direction="bidirectional")


def slot_checks():
    records = []
    # Background, cold read, write, read, erase, read, overwrite, collisions,
    # untouched slots and both batch entities are covered by an independent loop.
    roles = torch.tensor([[0,2,1,2,3,2,1,1,2,3,2,0], [2,1,2,1,2,3,0,1,3,2,1,2]])
    slots = torch.tensor([[0,0,0,0,0,0,2,2,2,1,1,2], [2,1,1,2,2,2,1,0,0,0,1,1]])
    for dtype in (torch.float32, torch.float64):
        role_logits = torch.nn.functional.one_hot(roles,4).to(dtype)*20-10
        key_logits = torch.nn.functional.one_hot(slots,3).to(dtype)*20-10
        value_logits = torch.randn(2,12,5,dtype=dtype)
        payload = torch.randn(2,12,5,dtype=dtype).tanh()
        with torch.inference_mode():
            routes = _prepare_routes((role_logits,key_logits,value_logits))
            assert torch.equal(routes.roles,torch.nn.functional.one_hot(roles,4).to(dtype))
            assert torch.equal(routes.address,torch.nn.functional.one_hot(slots,3).to(dtype))
            memory = torch.zeros(2,3,5,dtype=dtype)
            outputs = []
            for t in range(12):
                for b in range(2):
                    if roles[b,t] == 1: memory[b,slots[b,t]] = payload[b,t]
                    if roles[b,t] == 3: memory[b,slots[b,t]].zero_()
                outputs.append(torch.stack([memory[b,slots[b,t]].clone() for b in range(2)]))
            expected = torch.stack(outputs,1)
            dense = _dense_slot_message(payload,routes,3)
            compact = _compact_slot_message(payload,routes)
            torch.testing.assert_close(dense,expected,rtol=0,atol=0)
            torch.testing.assert_close(compact,expected,rtol=0,atol=0)
        records.append({"dtype":str(dtype),"independent_write_read_erase_cold_read_overwrite":True,
                        "max_error":float((compact-expected).abs().max())})
    return records


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(4904)
    inventory = json.loads((STUDY / "evidence/PARAMETER_COUNTS.json").read_text())
    rows = [r for r in inventory["rows"] if r["config"]["family"] in ("cog","cog_unified")]
    records = []
    for row in rows:
        cfg = cfg_from_row(row)
        model = ScaledCogVisualMixer(cfg).eval()
        original_hash = digest(model)
        for batch,time in ((1,1),(1,80),(2,65),(1,256)):
            x = torch.randn(batch,time,cfg.width)
            lengths = torch.tensor([time] if batch==1 else [31,time])
            if batch==2:
                x[0,31::2] = float("nan")
                x[0,32::2] = float("inf")
            rng = torch.random.get_rng_state().clone()
            with torch.inference_mode():
                expected, state = model(x,lengths)
                errors = {}
                for batching, compact in ((True,True),(False,True),(True,False)):
                    actual, actual_state = forward_inference(model,x,lengths,
                        batch_directions=batching,compact_slots=compact)
                    assert state is None and actual_state is None
                    assert torch.isfinite(actual).all()
                    torch.testing.assert_close(actual,expected,atol=1e-5,rtol=1e-5)
                    if not batching:
                        torch.testing.assert_close(actual,expected,atol=0,rtol=0)
                    errors[f"batch={batching},compact={compact}"] = float((actual-expected).abs().max())
            assert torch.equal(rng,torch.random.get_rng_state())
            assert original_hash == digest(model)
            assert all(p.grad is None for p in model.parameters())
            records.append({"config":row["config"],"batch":batch,"time":time,
                            "valid_lengths":lengths.tolist(),"errors":errors,
                            "parameter_buffer_rng_unchanged":True})
    # An active Unified side path, legacy address rows and FP64 all exercise
    # behavior that is hidden by the default zero side projection.
    cfg = ScaledCogConfig(width=24,layers=2,slots=3,background_key_dim=5,
                          payload_dim=4,payload_categories=6,side_dim=6,
                          unified_side=True,direction="bidirectional",
                          retain_legacy_unused_prefix=True)
    model = ScaledCogVisualMixer(cfg).double().eval()
    with torch.no_grad():
        for side in model.sides: side.proj.weight.normal_(std=.03)
    x = torch.randn(2,73,24,dtype=torch.float64)
    lengths = torch.tensor([53,73])
    with torch.inference_mode():
        expected,_ = model(x,lengths)
        actual,_ = forward_inference(model,x,lengths)
        torch.testing.assert_close(actual,expected,atol=1e-11,rtol=1e-11)
    active_side_error = float((actual-expected).abs().max())
    refuses = []
    def refused(label, fn):
        try: fn()
        except (RuntimeError,ValueError,TypeError) as exc:
            refuses.append({"case":label,"exception":type(exc).__name__,"reason":str(exc)})
        else: raise AssertionError(label)
    refused("grad_enabled",lambda:forward_inference(model,x,lengths))
    with torch.no_grad(): refused("no_grad_not_inference_mode",lambda:forward_inference(model,x,lengths))
    with torch.inference_mode():
        model.train()
        refused("training_mode",lambda:forward_inference(model,x,lengths))
        model.eval()
        model.local.train()
        refused("nested_module_training",lambda:forward_inference(model,x,lengths))
        model.eval()
        refused("nonbool_option",lambda:forward_inference(model,x,lengths,batch_directions=1))
        with torch.autocast("cpu",dtype=torch.bfloat16):
            refused("autocast",lambda:forward_inference(model,x,lengths))
        refused("unsupported_precision",lambda:forward_inference(model,x.float().bfloat16(),lengths))
        causal = ScaledCogVisualMixer(ScaledCogConfig(width=24,layers=2)).eval()
        refused("causal_streaming",lambda:forward_inference(causal,x.float(),lengths))
    return {"status":"PASS_CONSTRUCTED_ENGINEERING_ONLY", "scope":"CPU FP32/FP64; unchanged initialized weights; no OCR scores",
        "default_backend":"separate directions; hoisted routing; compact slot lookup",
        "experimental_batched_mode":"DISABLED_BY_DEFAULT; changed GEMM rounding can alter near-tie hard routing; no universal equivalence claim",
        "runtime":{"torch":torch.__version__,"python":sys.version},
        "model_cases":records,"slot_checks":slot_checks(),"active_unified_side_fp64_max_error":active_side_error,
        "refusal_checks":refuses,"new_optimizer_steps":0,"real_ocr_samples_read":0,
        "source_sha256":{"backend":hashlib.sha256(Path(backend.__file__).read_bytes()).hexdigest(),
            "baseline":hashlib.sha256((STUDY/"compact_ocr_v2/cog/scaled_cog.py").read_bytes()).hexdigest()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=Path(__file__).with_name("INFERENCE_PARITY.json"))
    args = parser.parse_args()
    result = run()
    args.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps({"status":result["status"],"model_cases":len(result["model_cases"]),
          "slot_checks":len(result["slot_checks"]),"refusals":len(result["refusal_checks"]),
          "max_fp32_error":max(max(x["errors"].values()) for x in result["model_cases"]),
          "active_unified_side_fp64_max_error":result["active_unified_side_fp64_max_error"]}))
