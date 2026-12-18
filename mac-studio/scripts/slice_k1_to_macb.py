#!/usr/bin/env python3
"""
Stream a sliced Rank-1 copy (`halves [lo, hi)`) of Kimi-K3.1-Pro EXLR8 K1.0 (`q7x`)
from Mac A (512 GB) directly to Mac B (256 GB) over Thunderbolt 5 SSH.

- Transfers metadata, manifests, `dense/` (~50 GB), `*.index.safetensors`, and `*.k3.safetensors` (~6 GB).
- Slices all 92 `exlr8-layer-*.k1.safetensors` files in memory from 24 halves -> `[lo, hi)` (default `[16, 24)`,
  8/24 halves = ~113 GB) and writes them directly to Mac B over a single persistent TB5 SSH pipe (~1.46 GB/s).
- Writes `SLICE.json` on Mac B so TensorFold Rank 1 loads `halves [16, 24)` automatically.
- Mac A needs ZERO extra disk space when paired with `KIMI_SLICE_HALVES=0:16` in `tensorfold-native.k10tp2`.

Usage (run on Mac A):
    python3 slice_k1_to_macb.py \
        --src ~/models/kimi-k3.1-pro-exlr8-k1 \
        --dst /Users/YOURUSER/models/kimi-k3.1-pro-exlr8-k1-r1 \
        --macb YOURUSER@169.254.x.y \
        --lo 16 --hi 24
"""
import argparse
import glob
import json
import os
import struct
import subprocess
import sys
import time
import numpy as np

E = 896
TOTAL_H = 24
HALF_BYTES = 28 * 64 * 32  # 57,344 B per half (896 * 24 * 57344 = 1,233,125,376 B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Full K1.0 model directory on Mac A")
    ap.add_argument("--dst", required=True, help="Target Rank-1 sliced directory on Mac B")
    ap.add_argument("--macb", required=True, help="user@host for Mac B (use TB5 link-local IP for ~1.5 GB/s)")
    ap.add_argument("--lo", type=int, default=16, help="First routed half for Rank 1 (default: 16)")
    ap.add_argument("--hi", type=int, default=24, help="End routed half for Rank 1 (default: 24)")
    ap.add_argument("--skip-dense", action="store_true", help="Skip dense/index/k3 copy (only re-slice k1)")
    args = ap.parse_args()

    src = os.path.expanduser(args.src)
    dst = args.dst
    lo, hi = args.lo, args.hi
    owned = hi - lo

    subprocess.run(["ssh", args.macb, f"mkdir -p {dst}/dense {dst}/experts {dst}/manifests"], check=True)
    slice_json = json.dumps({
        "format": "exlr8-k1-halves-v1",
        "repo": "kindlingai/kimi-k3.1-pro-exlr8",
        "rank": 1,
        "halves": [lo, hi],
        "units": TOTAL_H,
        "note": f"routed k1 q7x expert halves [{lo},{hi}) only; k3, index, and dense are complete",
    }, indent=2)
    subprocess.run(["ssh", args.macb, f"cat > {dst}/SLICE.json"], input=slice_json.encode(), check=True)

    if not args.skip_dense:
        print("Step 1/2: Streaming metadata + manifests + dense + index + k3 over TB5...", flush=True)
        cmd1 = (
            f"tar -cf - -C '{src}' config.json generation_config.json tokenizer.json "
            f"tokenizer_config.json tiktoken.model manifests dense | "
            f"ssh -c aes128-gcm@openssh.com '{args.macb}' 'tar -xf - -C {dst}'"
        )
        subprocess.run(cmd1, shell=True, check=True)
        cmd2 = (
            f"tar -cf - -C '{src}/experts' $(cd '{src}/experts' && "
            f"ls exlr8-layer-*.index.safetensors exlr8-layer-*.k3.safetensors) | "
            f"ssh -c aes128-gcm@openssh.com '{args.macb}' 'tar -xf - -C {dst}/experts'"
        )
        subprocess.run(cmd2, shell=True, check=True)

    recv_script = (
        "import sys, struct, os\n"
        f"dst = '{dst}/experts'\n"
        "while True:\n"
        "    hdr = sys.stdin.buffer.read(8)\n"
        "    if not hdr: break\n"
        "    nlen, flen = struct.unpack('<II', hdr)\n"
        "    name = sys.stdin.buffer.read(nlen).decode()\n"
        "    path = os.path.join(dst, name)\n"
        "    tmp = path + '.tmp'\n"
        "    rem = flen\n"
        "    with open(tmp, 'wb') as out:\n"
        "        while rem > 0:\n"
        "            chunk = sys.stdin.buffer.read(min(rem, 4 * 1024 * 1024))\n"
        "            if not chunk: raise EOFError('short read')\n"
        "            out.write(chunk)\n"
        "            rem -= len(chunk)\n"
        "    os.replace(tmp, path)\n"
    )
    subprocess.run(["ssh", args.macb, "cat > /tmp/_recv_k1.py"], input=recv_script.encode(), check=True)

    files = sorted(glob.glob(os.path.join(src, "experts", "exlr8-layer-*.k1.safetensors")))
    print(f"Step 2/2: Streaming {len(files)} sliced k1 files (halves [{lo},{hi})) over TB5...", flush=True)
    t0 = time.time()
    tot_bytes = 0
    proc = subprocess.Popen(
        ["ssh", "-c", "aes128-gcm@openssh.com", args.macb, "python3", "/tmp/_recv_k1.py"],
        stdin=subprocess.PIPE,
    )

    for idx, path in enumerate(files):
        fn = os.path.basename(path)
        with open(path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            base = 8 + hlen
            names = ["trellis.gate.q7x", "trellis.up.q7x", "trellis.down.q7x"]
            out_size = E * owned * HALF_BYTES
            new_hdr = {}
            if "__metadata__" in hdr:
                new_hdr["__metadata__"] = hdr["__metadata__"]
            off = 0
            for nm in names:
                new_hdr[nm] = {"dtype": "U8", "shape": [out_size], "data_offsets": [off, off + out_size]}
                off += out_size
            hdr_b = json.dumps(new_hdr, separators=(",", ":")).encode()
            pad = (-len(hdr_b)) % 8
            if pad:
                hdr_b += b" " * pad
            flen = 8 + len(hdr_b) + off

            fn_b = fn.encode()
            proc.stdin.write(struct.pack("<II", len(fn_b), flen))
            proc.stdin.write(fn_b)
            proc.stdin.write(struct.pack("<Q", len(hdr_b)))
            proc.stdin.write(hdr_b)

            for nm in names:
                b0, b1 = hdr[nm]["data_offsets"]
                assert b1 - b0 == E * TOTAL_H * HALF_BYTES, f"bad tensor size {b1 - b0}"
                f.seek(base + b0)
                arr = np.frombuffer(f.read(b1 - b0), dtype=np.uint8).reshape(E, TOTAL_H, HALF_BYTES)
                sliced = np.ascontiguousarray(arr[:, lo:hi, :])
                proc.stdin.write(memoryview(sliced))
            proc.stdin.flush()
            tot_bytes += flen
        if (idx + 1) % 10 == 0 or idx + 1 == len(files):
            dt = time.time() - t0
            print(f"  [{idx+1}/{len(files)}] {dt:.1f}s sent={tot_bytes/1e9:.1f}GB ({tot_bytes/1e6/dt:.0f} MB/s)", flush=True)

    proc.stdin.close()
    rc = proc.wait()
    subprocess.run(["ssh", args.macb, "rm -f /tmp/_recv_k1.py"], check=False)
    if rc != 0:
        sys.exit(rc)
    print(f"ALL DONE in {time.time()-t0:.1f}s ({tot_bytes/1e9:.1f}GB)")


if __name__ == "__main__":
    main()
