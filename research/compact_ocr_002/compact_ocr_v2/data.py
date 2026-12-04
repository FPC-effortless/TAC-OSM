"""Hash-bound TRAIN/DEV crop geometry and explicit CTC vocabularies.

There is no TEST loader, training loop, OCR evaluation entrypoint, target-based
resizing, sample exclusion, or silent zeroing of impossible CTC losses here.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import zipfile

from PIL import Image
import torch
from torch.utils.data import Dataset

MANIFEST_HASHES = {
    "train": "fc9ec2b19ffadfe60159150bc276f55fe9cfef3f27f99cf2e6b8fa03f2967eae",
    "validation": "8f69202910c61f17e2854fc695b91ac44b746febfe8b4fe628bf0615bdaaefe4",
}
ARCHIVE_SHA256 = "7dd4c52f306c98756997b7dfc7a92aff1b30ade2ef60888b55438b658044c87d"
ALPHABET_SHA256 = {
    "tiny": "5f7ae51107ffe113e3dcbf45d776f01b966b37412850eadcc9361cfd38837117",
    "small": "9c89db8aa95ad30c83ee305d53d366c6bba3f85ff2eab0375ef345fd50b0674a",
}


def minimum_ctc_steps(tokens):
    return len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))


class CTCCodec:
    def __init__(self, track, characters=None):
        if track not in ("byte_ctc", "publisher_alphabet"):
            raise ValueError("Unknown CTC track")
        self.track = track
        self.characters = characters
        if track == "publisher_alphabet":
            if (not isinstance(characters, list) or characters[0] != "blank"
                    or len(set(characters)) != len(characters)
                    or any(len(c) != 1 for c in characters[1:])):
                raise ValueError("Original ordered publisher alphabet required")
            self.lookup = {c: i for i, c in enumerate(characters) if i}
        else:
            self.lookup = None

    @classmethod
    def from_assets(cls, track, size, assets_dir):
        characters = None
        if track == "publisher_alphabet":
            path = Path(assets_dir) / f"{size}_character_list.json"
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != ALPHABET_SHA256[size]:
                raise ValueError("Publisher alphabet bytes or class order changed")
            characters = json.loads(raw)
            from .models import NATIVE_CLASSES
            if len(characters) != NATIVE_CLASSES[size]:
                raise ValueError("Alphabet size mismatch")
        return cls(track, characters)

    def encode(self, text):
        if self.track == "byte_ctc":
            return [byte + 1 for byte in text.encode("utf-8")]
        unknown = sorted(set(text) - self.lookup.keys())
        if unknown:
            raise ValueError(f"Unsupported publisher characters; no silent substitution: {unknown}")
        return [self.lookup[char] for char in text]

    def decode_ids(self, path):
        ids, previous = [], -1
        for label in path:
            label = int(label)
            if label != previous and label != 0:
                ids.append(label)
            previous = label
        if self.track == "byte_ctc":
            if any(i < 1 or i > 256 for i in ids):
                raise ValueError("Byte class outside[1,256]")
            raw = bytes(i - 1 for i in ids)
            try:
                text, invalid = raw.decode("utf-8", errors="strict"), False
            except UnicodeDecodeError:
                text, invalid = raw.decode("utf-8", errors="replace"), True
            return {"text": text, "invalid_utf8": invalid, "token_ids": ids}
        if any(i < 1 or i >= len(self.characters) for i in ids):
            raise ValueError("Publisher class outside alphabet")
        return {"text": "".join(self.characters[i] for i in ids),
                "invalid_utf8": False, "token_ids": ids}

    def greedy_decode(self, log_probs, lengths):
        best = log_probs.argmax(-1).detach().cpu()
        if best.ndim != 2 or len(lengths) != best.size(1):
            raise ValueError("CTC output must be T,B,C")
        return [self.decode_ids(best[:int(length), i].tolist()) for i, length in enumerate(lengths)]


class RegisteredCrops(Dataset):
    def __init__(self, archive, manifest, split, codec: CTCCodec):
        if split not in MANIFEST_HASHES:
            raise ValueError("Only registered TRAIN/DEV crops are supported")
        raw = Path(manifest).read_bytes()
        if hashlib.sha256(raw).hexdigest() != MANIFEST_HASHES[split]:
            raise ValueError("Manifest digest mismatch")
        self.rows = [json.loads(line) for line in raw.splitlines()]
        if len({r["sample_id"] for r in self.rows}) != len(self.rows) or any(r["split"] != split for r in self.rows):
            raise ValueError("Manifest identity or split mismatch")
        self.archive_path, self.codec, self.split = Path(archive), codec, split
        self._archive = None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self._archive is None:
            self._archive = zipfile.ZipFile(self.archive_path)
        row = self.rows[index]
        if row["image_path"] != f"crops/{row['image_sha256']}.png":
            raise ValueError("Unexpected crop path")
        raw = self._archive.read(row["image_path"])
        if hashlib.sha256(raw).hexdigest() != row["image_sha256"]:
            raise ValueError("Crop bytes changed")
        if hashlib.sha256(row["text"].encode()).hexdigest() != row["text_sha256"]:
            raise ValueError("Transcript digest mismatch")
        with Image.open(io.BytesIO(raw)) as image:
            rgb = image.convert("RGB").copy()
        return {"rgb": rgb, "tokens": self.codec.encode(row["text"]), "row": row}

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_archive"] = None
        return state


def collate_crops(items):
    from .frontend import preprocess_rgb_crops
    images, widths = preprocess_rgb_crops([item["rgb"] for item in items], min_width=16, max_width=3200)
    # Observed frontend lengths remain authoritative at loss time; this
    # static formula is separately checked against actual native shapes.
    expected_lengths = (widths + 3) // 4
    for item, length in zip(items, expected_lengths):
        if int(length) < minimum_ctc_steps(item["tokens"]):
            raise ValueError("Impossible CTC alignment; no exclusion or zero_infinity")
    return {"images": images, "widths": widths,
            "targets": torch.tensor([t for item in items for t in item["tokens"]], dtype=torch.long),
            "target_lengths": torch.tensor([len(item["tokens"]) for item in items], dtype=torch.long),
            "rows": [item["row"] for item in items]}

