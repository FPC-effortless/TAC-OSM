"""Synthetic engineering checks only: no optimizer steps and no OCR scoring."""
import unittest
from unittest import mock

import torch

from compact_ocr.data import encode, greedy_decode, minimum_ctc_steps
from compact_ocr.models import CompactOCR, CompactStem, FAMILIES, ModelConfig, choose_config


class EngineeringChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_width_boundary_mask_makes_batch_padding_irrelevant(self):
        torch.manual_seed(53)
        stem = CompactStem().eval()
        short, long = torch.randn(1, 3, 32, 53), torch.randn(1, 3, 32, 89)
        padded = torch.randn(2, 3, 32, 89) * 100  # adversarial invalid suffix
        padded[0, :, :, :53], padded[1] = short[0], long[0]
        padded[0, :, :, 53:70] = float("nan")
        padded[0, :, :, 70:] = float("inf")
        with torch.no_grad():
            single, n = stem(short, [53])
            batch, lengths = stem(padded, [53, 89])
        self.assertEqual(lengths.tolist(), [14, 23])
        torch.testing.assert_close(single[0], batch[0, :int(n[0])], atol=2e-6, rtol=2e-6)
        self.assertEqual(float(batch[0, 14:].abs().max()), 0)

    def test_control_and_cog_mixer_cache_and_causality(self):
        torch.manual_seed(17)
        features = torch.randn(2, 69, 128) * 0.3
        for family in FAMILIES:
            with self.subTest(family=family):
                mixer = CompactOCR(ModelConfig(family, 0, (16, 17))).mixer.eval()
                with torch.no_grad():
                    full, _ = mixer(features)
                    prefix, _ = mixer(features[:, :13])
                    state, pieces = None, []
                    for part in torch.split(features, [1, 7, 23, 1, 32, 5], dim=1):
                        output, state = mixer(part, state)
                        pieces.append(output)
                    streamed = torch.cat(pieces, dim=1)
                    step_output, _ = mixer.step(features[:, 0])
                    self.assertEqual(step_output.shape, (2, 128))
                torch.testing.assert_close(prefix, full[:, :13], atol=5e-6, rtol=5e-6)
                torch.testing.assert_close(streamed, full, atol=5e-6, rtol=5e-6)

    def test_budgeted_models_have_finite_ctc_gradients(self):
        torch.manual_seed(2)
        image = torch.randn(2, 3, 32, 52)
        widths = torch.tensor([52, 37])
        labels = torch.tensor(encode("AB") + encode("aa"))
        label_lengths = torch.tensor([2, 2])
        loss_fn = torch.nn.CTCLoss(blank=0, zero_infinity=False)
        for budget in (1_500_000, 8_000_000):
            for family in FAMILIES:
                with self.subTest(family=family, budget=budget):
                    model = CompactOCR(choose_config(family, budget)).train()
                    log_probs, lengths = model(image, widths)
                    loss = loss_fn(log_probs, labels, lengths.cpu(), label_lengths)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    for name, param in model.named_parameters():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(bool(torch.isfinite(param.grad).all()), name)
                    self.assertGreater(float(model.stem.layers[0][0].weight.grad.abs().sum()), 0)

    def test_same_seed_has_identical_shared_parameters(self):
        reference = CompactOCR(ModelConfig("gru", 0, (16, 17), 6102))
        for family in FAMILIES:
            other = CompactOCR(ModelConfig(family, 0, (19, 20), 6102))
            for section in ("stem", "readout"):
                a, b = getattr(reference, section).state_dict(), getattr(other, section).state_dict()
                self.assertEqual(set(a), set(b))
                for key in a:
                    self.assertTrue(torch.equal(a[key], b[key]), f"{family}:{section}.{key}")

    def test_construction_preserves_rng_and_does_not_seed_cuda(self):
        previous = torch.get_rng_state().clone()
        with mock.patch("torch.cuda.manual_seed_all") as cuda_seed:
            for family in FAMILIES:
                CompactOCR(ModelConfig(family, 0, (16, 17), 6102))
            cuda_seed.assert_not_called()
        self.assertTrue(torch.equal(previous, torch.get_rng_state()))

    def test_ctc_repeat_blank_order_and_invalid_utf8(self):
        a = ord("a") + 1
        best = [a, a, 0, a, 0, 256]  # ff is invalid on its own
        logits = torch.full((len(best), 1, 257), -100.0)
        for i, index in enumerate(best):
            logits[i, 0, index] = 0
        decoded = greedy_decode(logits, [len(best)])[0]
        self.assertEqual(decoded["text"], "aa\ufffd")
        self.assertEqual(decoded["byte_hex"], "6161ff")
        self.assertTrue(decoded["invalid_utf8"])
        self.assertEqual(minimum_ctc_steps(encode("aa")), 3)
        self.assertEqual(encode("\u00e9"), [196, 170])

    def test_forward_state_is_reset_for_each_crop(self):
        torch.manual_seed(4)
        image = torch.randn(1, 3, 32, 64)
        for family in FAMILIES:
            model = CompactOCR(ModelConfig(family, 0, (16, 16))).eval()
            with torch.no_grad():
                first, _ = model(image, [64])
                model(image * 10, [64])
                second, _ = model(image, [64])
            self.assertTrue(torch.equal(first, second), family)


if __name__ == "__main__":
    unittest.main(verbosity=2)
