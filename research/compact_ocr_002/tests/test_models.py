"""Constructed pixels/labels only; no optimizer, dataset or OCR scoring."""
from __future__ import annotations

import json
import os
from pathlib import Path
import unittest

import torch
from torch import nn

from compact_ocr_v2.controls import ControlConfig, ControlMixer
from compact_ocr_v2.data import CTCCodec, minimum_ctc_steps
from compact_ocr_v2.inventory import candidate_configs
from compact_ocr_v2.models import CompactOCRv2, structural_count

ASSETS = Path(os.environ.get("OCR_V2_ASSETS", "assets"))
DETAILS = []


class RecognizerEngineeringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.configs = candidate_configs()

    def test_complete_models_ctc_gradients_counts_and_padding(self):
        for config in self.configs:
            with self.subTest(size=config.size,family=config.family,track=config.track):
                model=CompactOCRv2(config,ASSETS).train()
                self.assertEqual(model.count_receipt()["deployed_recognizer_parameters"],structural_count(config))
                self.assertTrue(all(p.requires_grad for p in model.parameters()))
                self.assertTrue(all(not m.training for m in model.modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)))
                generator=torch.Generator().manual_seed(9350)
                raw=torch.rand(2,3,48,103,generator=generator)*2-1
                widths=torch.tensor([65,93])
                for i,w in enumerate(widths):raw[i,:,:,int(w):]=float("nan") if i==0 else float("inf")
                images=raw.requires_grad_()
                codec=CTCCodec.from_assets(config.track,config.size,ASSETS)
                tokens=[codec.encode(t) for t in ("book","noon")]
                labels=torch.tensor([v for row in tokens for v in row],dtype=torch.long)
                label_lengths=torch.tensor([len(row) for row in tokens],dtype=torch.long)
                output,lengths=model(images,widths)
                self.assertEqual(lengths.tolist(),[17,24])
                self.assertTrue(bool(torch.isfinite(output).all()))
                loss=nn.CTCLoss(blank=0,zero_infinity=False)(output,labels,lengths,label_lengths)
                self.assertTrue(bool(torch.isfinite(loss)))
                loss.backward()
                missing=[n for n,p in model.named_parameters() if p.grad is None]
                nonfinite=[n for n,p in model.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
                self.assertEqual(missing,[])
                self.assertEqual(nonfinite,[])
                for i,w in enumerate(widths):
                    self.assertEqual(float(images.grad[i,:,:,int(w):].abs().sum()),0.)
                with torch.no_grad():
                    model.eval()
                    errors=[]
                    for i,w in enumerate(widths):
                        single,sl=model(images[i:i+1,:,:,:int(w)],widths[i:i+1])
                        self.assertEqual(int(sl[0]),int(lengths[i]))
                        err=float((single[:,0]-output[:int(sl[0]),i]).abs().max())
                        errors.append(err)
                        torch.testing.assert_close(single[:,0],output[:int(sl[0]),i],rtol=2e-5,atol=2e-4)
                DETAILS.append({"config":config.to_dict(),"parameters":structural_count(config),
                    "ctc_fixture_loss":float(loss.detach()),"missing_gradients":missing,
                    "nonfinite_gradients":nonfinite,"padded_pixel_gradient_max":0,
                    "single_vs_padded_valid_logprob_max_error":max(errors),
                    "zero_tensor_gradient_names":[n for n,p in model.named_parameters() if not bool(p.grad.count_nonzero())]})

    def test_control_padding_before_temporal_mixing_and_backward(self):
        for family in ("bigru","attention","conv"):
            c=ControlConfig(family,48,2,96)
            m=ControlMixer(c)
            x=torch.randn(2,13,48)
            x[0,7:]=float("nan");x[1,10:]=float("inf");x.requires_grad_()
            lengths=torch.tensor([7,10]);y,state=m(x,lengths)
            self.assertIsNone(state)
            with torch.no_grad():
                for i,l in enumerate(lengths):
                    z,_=m(x[i:i+1,:int(l)],l.reshape(1))
                    torch.testing.assert_close(y[i,:int(l)],z[0],atol=1e-5,rtol=1e-5)
            y.square().mean().backward()
            self.assertTrue(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters()))
            self.assertEqual(float(x.grad[0,7:].abs().sum()+x.grad[1,10:].abs().sum()),0.)

    def test_codec_repeats_blank_utf8_and_unsupported(self):
        codec=CTCCodec("byte_ctc")
        b=codec.encode("book")
        self.assertEqual(minimum_ctc_steps(b),5)
        self.assertEqual(codec.decode_ids([b[0],b[0],b[1],0,b[2],b[3]])["text"],"book")
        path=[]
        for x in codec.encode("café €"):path.extend([x,0])
        self.assertEqual(codec.decode_ids(path)["text"],"café €")
        self.assertTrue(codec.decode_ids([256])["invalid_utf8"])
        for size in ("tiny","small"):
            c=CTCCodec.from_assets("publisher_alphabet",size,ASSETS)
            original="book 11"
            path=[]
            for x in c.encode(original):path.extend([x,0])
            self.assertEqual(c.decode_ids(path)["text"],original)
            with self.assertRaises(ValueError):c.encode(chr(0x10FFFF))

    def test_constructor_preserves_cpu_rng_and_shared_visual_initialization(self):
        pair=[c for c in self.configs if c.size=="tiny" and c.track=="byte_ctc" and c.family in ("cog","tac")]
        before=torch.get_rng_state().clone()
        models=[CompactOCRv2(c,ASSETS) for c in pair]
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        for a,b in zip(models[0].frontend.parameters(),models[1].frontend.parameters()):self.assertTrue(torch.equal(a,b))
        for a,b in zip(models[0].classifier.parameters(),models[1].classifier.parameters()):self.assertTrue(torch.equal(a,b))
        self.assertFalse(torch.cuda.is_initialized())


if __name__=="__main__":
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(RecognizerEngineeringTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    output=Path(os.environ.get("OCR_V2_TEST_RECEIPT","evidence/INTEGRATED_CHECKS.json"))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"status":"PASS_SYNTHETIC_ENGINEERING" if result.wasSuccessful() else "FAIL",
        "test_methods":result.testsRun,"complete_model_subcases":len(DETAILS),"details":DETAILS,
        "optimizer_steps":0,"real_ocr_samples_scored":0,"limitations":"Constructed loss/gradients establish executable training paths, not learned OCR quality or source/evaluator qualification."},indent=2)+"\n")
    raise SystemExit(not result.wasSuccessful())
