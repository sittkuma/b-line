#!/usr/bin/env python3
"""Makes a B-Line Q8_0 pack from an unquantized (BF16) Dory 2.0 checkpoint, such as a fine-tuned or edited one.

  scripts/pack-dory2.py SOURCE OUT --recipe Q8_0/pack_meta.json [--compare Q8_0]

SOURCE   a folder with NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16's files (safetensors, config, tokenizer)
OUT      the new pack's folder; model.safetensors appears there only when everything went well
--recipe which tensors become Q8_0: symmetric int8 with one BF16 scale per 32 values (pack_meta.json of an existing pack)
--compare an existing Q8_0 pack: says how many tensors are the same bytes, and what differs

Every tensor is read back and compared with its source. Needs numpy, about 5 GB of disk and 1 GB of memory.
`scripts/b390-dory2.sh fetch` runs it for PACK=Q8_0-abliterated.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import shutil
import struct
import sys

import numpy as np

GROUP = 32
ROWS = 4096          # rows converted at a time
LEAST_DB = 35.0      # signal to error of a tensor; NVIDIA's weights give 39 dB and more
COPIED = ("*.json", "*.jinja", "*.md", "LICENSE*", "NOTICE*")


def bf16_to_f32(a):
    return (a.astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(a):
    u = a.astype(np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # to the nearest, ties to even


def quantize(w):
    """[rows, cols] float32 -> int8 values and one BF16 scale per 32 of them."""
    g = w.reshape(w.shape[0], -1, GROUP)
    scale = f32_to_bf16(np.abs(g).max(axis=2) / 127.0)
    s = bf16_to_f32(scale)
    q = np.rint(g / np.where(s > 0, s, 1.0)[:, :, None])
    return np.clip(q, -127, 127).astype(np.int8).reshape(w.shape), scale


def dequantize(q, scale):
    return (q.reshape(q.shape[0], -1, GROUP) * bf16_to_f32(scale)[:, :, None]).reshape(q.shape)


def tensors(*paths):
    """Every tensor of these safetensors files, mapped, not read: name -> (dtype, shape, bytes)."""
    found = {}
    for path in paths:
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            head = json.loads(f.read(size))
        data = np.memmap(path, np.uint8, "r")
        for name, t in head.items():
            if name != "__metadata__":
                a, b = t["data_offsets"]
                if 8 + size + b > data.size:
                    raise SystemExit("%s is cut off: download it again" % path)
                found[name] = (t["dtype"], t["shape"], data[8 + size + a:8 + size + b])
    return found


def folder(path):
    return tensors(*sorted(glob.glob(os.path.join(path, "*.safetensors")))) or sys.exit("no safetensors files in " + path)


def pack(source, recipe, out):
    src, plan = folder(source), json.load(open(recipe))["tensors"]
    if set(src) != set(plan):
        raise SystemExit("not a Dory 2.0 4B checkpoint: %d tensors, the recipe has %d; the first that differ: %s"
                         % (len(src), len(plan), ", ".join(sorted(set(src) ^ set(plan))[:3])))
    head, at = {"__metadata__": {"format": "pt"}}, 0
    for name in sorted(plan):
        dtype, shape, data = src[name]
        if dtype != "BF16" or list(shape) != list(plan[name]["shape"]):
            raise SystemExit("%s is %s %s, the recipe says BF16 %s" % (name, dtype, shape, plan[name]["shape"]))
        if plan[name]["format"] == "q8_0":
            parts = [(name + ".q8", "I8", shape, shape[0] * shape[1]), (name + ".s", "BF16", [shape[0], shape[1] // GROUP], shape[0] * (shape[1] // GROUP) * 2)]
        elif plan[name]["format"] == "bf16":
            parts = [(name, "BF16", shape, data.size)]
        else:
            raise SystemExit("the recipe is not a Q8_0 pack's (%s: %s)" % (name, plan[name]["format"]))
        for part, kind, dims, size in parts:
            head[part] = {"dtype": kind, "shape": dims, "data_offsets": [at, at + size]}
            at += size
    text = json.dumps(head).encode()
    text += b" " * (-(len(text) + 8) % 64)  # the data starts at a multiple of 64
    os.makedirs(out, exist_ok=True)
    part, worst = os.path.join(out, "model.safetensors.part"), (math.inf, "")
    with open(part, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text)
        for i, name in enumerate(sorted(plan)):
            _, shape, data = src[name]
            if plan[name]["format"] == "bf16":
                f.write(data)
                continue
            w16, scales, signal, error = data.view(np.uint16).reshape(shape), [], 0.0, 0.0
            for r in range(0, shape[0], ROWS):
                w = bf16_to_f32(w16[r:r + ROWS])
                if not np.isfinite(w).all():
                    raise SystemExit("%s has values that are not numbers" % name)
                q, s = quantize(w)
                f.write(q.tobytes())
                scales.append(s)
                signal += float(np.square(w, dtype=np.float64).sum())
                error += float(np.square(w - dequantize(q, s), dtype=np.float64).sum())
            f.write(np.concatenate(scales).tobytes())
            db = 10 * math.log10(signal / error) if error and signal else math.inf
            worst = min(worst, (db, name))
            print("\r%4d of %d tensors " % (i + 1, len(plan)), end="", flush=True)
        f.flush()
        os.fsync(f.fileno())
    print("\nleast exact: %.1f dB (%s)" % worst)
    if worst[0] < LEAST_DB:
        raise SystemExit("that is less than %.0f dB: this checkpoint does not fit the format" % LEAST_DB)
    back = tensors(part)
    for name in sorted(plan):  # what was written, against the source once more
        if plan[name]["format"] == "bf16":
            ok = np.array_equal(back[name][2], src[name][2])
        else:
            w = src[name][2].view(np.uint16).reshape(src[name][1])[:64]
            q, s = quantize(bf16_to_f32(w))
            n, g = w.shape[1], w.shape[1] // GROUP
            ok = np.array_equal(back[name + ".q8"][2][:q.size].view(np.int8).reshape(-1, n), q) and \
                np.array_equal(back[name + ".s"][2][:s.size * 2].view(np.uint16).reshape(-1, g), s)
        if not ok:
            raise SystemExit("%s was not written as it should be: is the disk full?" % name)
    for pattern in COPIED:
        for path in glob.glob(os.path.join(source, pattern)):
            if not path.endswith(".index.json"):
                shutil.copy(path, out)
    with open(os.path.join(out, "pack_meta.json"), "w") as f:
        json.dump({"pack_format": "bline-dory2-v1", "architecture": "Dory2ForCausalLM", "tier": "q8", "weight_file": "model.safetensors",
                   "made_by": "scripts/pack-dory2.py", "tensors": plan}, f)
    os.replace(part, os.path.join(out, "model.safetensors"))
    sums = []
    for name in sorted(os.listdir(out)):
        if name != "SHA256SUMS" and os.path.isfile(os.path.join(out, name)):
            with open(os.path.join(out, name), "rb") as f:
                sums.append("%s  %s\n" % (hashlib.file_digest(f, "sha256").hexdigest(), name))
    with open(os.path.join(out, "SHA256SUMS"), "w") as f:
        f.writelines(sums)
    print("the pack is in " + out)


def compare(mine, other):
    """How far two Q8_0 packs are apart, tensor by tensor."""
    a, b = folder(mine), folder(other)
    same, apart = 0, []
    names = sorted({n[:-3] if n.endswith(".q8") else n[:-2] if n.endswith(".s") else n for n in a})
    for name in names:
        keys = [name] if name in a else [name + ".q8", name + ".s"]
        if any(k not in b or list(a[k][1]) != list(b[k][1]) for k in keys):
            raise SystemExit("%s is not in both packs" % name)
        if all(np.array_equal(a[k][2], b[k][2]) for k in keys):
            same += 1
            continue
        if len(keys) == 1:
            x, y = (bf16_to_f32(p[name][2].view(np.uint16)) for p in (a, b))
            top, low = float(np.square(x - y, dtype=np.float64).sum()), float(np.square(y, dtype=np.float64).sum())
        else:
            top = low = 0.0
            rows, cols = a[keys[0]][1]
            for r in range(0, rows, ROWS):
                x, y = (dequantize(p[keys[0]][2].view(np.int8).reshape(rows, cols)[r:r + ROWS], p[keys[1]][2].view(np.uint16).reshape(rows, -1)[r:r + ROWS])
                        for p in (a, b))
                top += float(np.square(x - y, dtype=np.float64).sum())
                low += float(np.square(y, dtype=np.float64).sum())
        apart.append((math.sqrt(top / low) if low else math.inf, name))
    apart.sort(reverse=True)
    edited = lambda n: ".mixer." in n and n.endswith((".out_proj.weight", ".o_proj.weight", ".down_proj.weight"))
    print("against %s: %d of %d tensors are the same bytes" % (other, same, len(names)))
    if apart:
        print("%d differ, %d of them layer outputs (what removing a direction edits); the most: %s"
              % (len(apart), sum(edited(n) for _, n in apart), ", ".join("%s %.1f %%" % (n, 100 * d) for d, n in apart[:3])))
    odd = [(d, n) for d, n in apart if d > 0.02 and not edited(n)]
    if odd:
        print("NOTE: other tensors differ by more than 2 %%: %s" % ", ".join("%s %.1f %%" % (n, 100 * d) for d, n in odd[:5]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("out")
    p.add_argument("--recipe", required=True)
    p.add_argument("--compare")
    args = p.parse_args()
    pack(args.source, args.recipe, args.out)
    if args.compare:
        compare(args.out, args.compare)
    return 0


if __name__ == "__main__":
    sys.exit(main())
