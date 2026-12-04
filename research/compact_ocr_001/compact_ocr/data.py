"""Hash-checked crop-only CORD input and UTF-8 CTC encoding.

No text normalization, gold-dependent resizing, silent row exclusion, TEST
split loading, or zeroing impossible CTC losses is allowed in this draft.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

EXPECTED = {
    "train": "fc9ec2b19ffadfe60159150bc276f55fe9cfef3f27f99cf2e6b8fa03f2967eae",
    "validation": "8f69202910c61f17e2854fc695b91ac44b746febfe8b4fe628bf0615bdaaefe4",
}


def encode(text: str):
    return [byte + 1 for byte in text.encode("utf-8")]


def minimum_ctc_steps(tokens):
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))


def greedy_decode(log_probs, lengths):
    """Return text and invalid-UTF8 flag; collapse repeats before removing blank."""
    best = log_probs.argmax(dim=-1).detach().cpu()
    result = []
    for b, length in enumerate(lengths):
        collapsed, previous = [], -1
        for label in best[:int(length), b].tolist():
            if label != previous and label != 0:
                collapsed.append(label - 1)
            previous = label
        raw = bytes(collapsed)
        try:
            text = raw.decode("utf-8", errors="strict")
            invalid = False
        except UnicodeDecodeError:
            text, invalid = raw.decode("utf-8", errors="replace"), True
        result.append({"text": text, "invalid_utf8": invalid, "byte_hex": raw.hex()})
    return result


class CordCrops(Dataset):
    def __init__(self, archive, manifest, split: str):
        if split not in EXPECTED:
            raise ValueError("Only registered train and validation inputs are supported")
        self.archive_path = Path(archive)
        raw = Path(manifest).read_bytes()
        self.manifest_sha256 = hashlib.sha256(raw).hexdigest()
        if self.manifest_sha256 != EXPECTED[split]:
            raise ValueError(f"{split} manifest SHA256 mismatch")
        self.rows = [json.loads(line) for line in raw.splitlines()]
        ids = [r["sample_id"] for r in self.rows]
        if len(set(ids)) != len(ids) or any(r["split"] != split for r in self.rows):
            raise ValueError("Duplicate sample IDs or wrong split")
        self.split, self._archive = split, None

    def __len__(self):
        return len(self.rows)

    def _bytes(self, row):
        if self._archive is None:
            self._archive = zipfile.ZipFile(self.archive_path)
        expected_path = f"crops/{row['image_sha256']}.png"
        if row["image_path"] != expected_path:
            raise ValueError("Unexpected crop path")
        raw = self._archive.read(expected_path)
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError(f"Image SHA256 mismatch: {row['sample_id']}")
        if hashlib.sha256(row["text"].encode()).hexdigest() != row["text_sha256"]:
            raise ValueError("Text SHA256 mismatch")
        return raw

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(io.BytesIO(self._bytes(row))) as image:
            width = max(16, min(1024, math.ceil(32 * image.width / image.height)))
            image = image.convert("RGB").resize((width, 32), Image.Resampling.BILINEAR)
            array = np.asarray(image, dtype=np.float32) / 127.5 - 1
        tokens = encode(row["text"])
        if (width + 3) // 4 < minimum_ctc_steps(tokens):
            raise ValueError(f"Impossible CTC alignment; no silent exclusion: {row['sample_id']}")
        return {"image": torch.from_numpy(array.copy()).permute(2, 0, 1),
                "width": width, "tokens": tokens, "row": row}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        return state


def collate_crops(items):
    widths = torch.tensor([item["width"] for item in items], dtype=torch.long)
    images = torch.zeros(len(items), 3, 32, int(widths.max()), dtype=torch.float32)
    for i, item in enumerate(items):
        images[i, :, :, :item["width"]] = item["image"]
    return {
        "images": images,
        "widths": widths,
        "targets": torch.tensor([token for item in items for token in item["tokens"]], dtype=torch.long),
        "target_lengths": torch.tensor([len(item["tokens"]) for item in items], dtype=torch.long),
        "rows": [item["row"] for item in items],
    }
