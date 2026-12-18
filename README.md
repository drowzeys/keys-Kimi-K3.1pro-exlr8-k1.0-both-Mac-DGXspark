# Kimi-K3.1-Pro EXLR8 K1.0 (`q7x`) — Optimized Recipes for **Both** Apple M5 Ultra Mac Studio (TP=1 & TP=2 TB5) and 4× NVIDIA DGX Spark (TP=4 RoCEv2)

Run the full 93-layer **2.8T total / 104B active** [`kindlingai/kimi-k3.1-pro-exlr8`](https://huggingface.co/kindlingai/kimi-k3.1-pro-exlr8) (**EXLR8 K1.0**: `q7x` 1.0 bpw routed experts + `mul1` K3 shared experts) with [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) speculative decoding on **both** platforms:

1. **Apple Silicon Mac Studio (TensorFold Native Metal — `1M` Context)**:
   - **Single 512 GB M5 Ultra (`TP=1`, `1,048,576` context)**: `12.96 → 18.30 tok/s` prose (`+41%`), `18.91 → 25.92 tok/s` code (`+37%`), `8 s` cold boot.
   - **Dual M5 Ultra (`512 GB + 256 GB`, `TP=2` over 4× Thunderbolt 5 MCDMA, `1,048,576` context)**: `12.96 → 25.19 tok/s` prose (`+94%`, `31.48 tok/s` smoke), `18.91 → 39.90 tok/s` code (`2.11×`), **`141–148 tok/s` cold prefill** (`14.19 s` @ 2K, `55.00 s` @ 8K, `110.89 s` @ 16K), `4 s` cold boot, zero extra disk on Mac A (`KIMI_SLICE_HALVES=0:16`).
2. **4× NVIDIA DGX Spark (GB10, `TP=4` over Dual-Rail 200GbE ConnectX-7 RoCEv2, Tessera v0.8.8 — `512K` Context)**:
   - Native **`INT4_G32` Q4-dense** shadow conversion (`577` `int8 g32` dense matrices → `int4 g32`, cutting dense reads in half and saving `~5–6 GiB` RAM/Spark so **`524,288` (512K)** `int4` KV context fits at `101.4–106.1 GiB` peak / `121.6 GiB` Spark) + `moe = "tp"` + 2-lane 50 GB/s ARX FP8 + DSpark with online TTT & 2-pass beam:
   - **`10.67 → 22.45 tok/s` prose** (`24.43 tok/s` `/tune/measure`, `29.16 tok/s` smoke — **`2.1–2.3×` over baseline**, beating Kindling's official 4× Spark `15.74 tok/s` by **`+43%`**).
   - **`10.86 → 42.39 tok/s` code** (**`3.90×` over baseline**, beating Kindling's official `21.85 tok/s` by **`+94%`**), **`458–486 tok/s` cold prefill** (`4.14 s` @ 2K, `17.78 s` @ 8K, `34.69 s` @ 16K, `69.94 s` @ 32K, `0.27–0.30 s` short-prompt TTFT), full Tessera feature set (`temperature=0.6`, tool calling, thinking).

> Prebuilt macOS ARM64 `tensorfold-native` (`k10tp2`) binary is attached to the [Releases](https://github.com/drowzeys/keys-Kimi-K3.1pro-exlr8-k1.0-both-Mac-DGXspark/releases) page so Mac users can run TP=1 or TP=2 without installing Zig or Xcode.

**Keys abliteration add-on** (optional): gated overlay [`drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on`](https://huggingface.co/drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on) — L10–70 `self_attn.o_proj` only. Spark Tessera gate **32/32 + 22/22**. See **[ABLIT.md](ABLIT.md)**.

---

## Measured Benchmarks (`benchmarks/bench.py`, Greedy `T=0`, `enable_thinking=false`)

### Decode, Prose & Context Window

| Platform & Engine | Context Window | Workload | Baseline | Tuned Step 1 | **Final Optimized** | Total Speedup | Short TTFT / Memory Notes |
|---|---:|---|---:|---:|---:|---:|---|
| **Mac Studio TP=1** (1× 512 GB M5 Ultra, TensorFold Metal `k10h`) | **`1,048,576`** (`1M`) | Prose (`200` / `400` tok) | `12.96 tok/s` | `15.33` *(Q4 dense)* | **`18.30`** / **`17.92 tok/s`** | **`+41%`** | `170.8 GiB` reclaimable, `8 s` load |
| | | Code (`400` tok) | `18.91 tok/s` | — | **`25.92 tok/s`** | **`+37%`** | Smoke `22.36 tok/s` |
| **Mac Studio TP=2** (512 GB + 256 GB M5 Ultra, 4× TB5 MCDMA, `k10tp2`) | **`1,048,576`** (`1M`) | Prose (`200` / `400` tok) | `12.96 tok/s` | `18.30` *(TP=1)* | **`25.19`** / **`24.64 tok/s`** | **`+94%` (`1.94×`)** | TTFT `1.49 s`, `4 s` load; Mac A `171.1 GiB` / Mac B `139.6 GiB` reclaimable at `1M` |
| | | Code (`400` tok) | `18.91 tok/s` | `25.92` *(TP=1)* | **`39.90 tok/s`** | **`+111%` (`2.11×`)** | Smoke **`31.48 tok/s`** (`1M`), bit-exact |
| **4× DGX Spark TP=4** (4× GB10 128 GB, Tessera v0.8.8, Q4-Dense + `moe=tp`) | **`524,288`** (`512K`)* | Prose (`400` tok / `/tune/measure`) | `10.67 tok/s` | `18.12–20.18` *(`q8_0`)* | **`22.45`** / **`24.43 tok/s`** | **`+110–129%` (`2.1–2.3×`)** | TTFT **`0.27 s`**; `98.6–99.9 GiB` peak @ `128K`, `101.4–106.1 GiB` peak @ `512K` (`112.0 GiB` guard) |
| | | Code (`400` tok) | `10.86 tok/s` | `33.65` *(`q8_0`)* | **`42.39 tok/s`** | **`+290%` (`3.90×`)** | TTFT **`0.30 s`**, Smoke **`29.16 tok/s`**; official 4× Kindling is `15.74` / `21.85` |

<sub>*On 4× DGX Spark with `kv_dtype = "int4"`, KV cache is `2.54 GiB` per `128K` tokens (`10.15 GiB` at `512K`). Decode & cold prefill TTFT below were measured on the live `Q4-dense + moe=tp` cluster at `128K` (`98.6–99.9 GiB` peak), and `512K` (`524,288`) verified weight+KV load across all 4 ranks at `101.35–106.11 GiB` peak (`~10–15 GiB` headroom on each `121.6 GiB` Spark).</sub>

### Cold Prefill TTFT & Prefill Throughput (`benchmarks/bench.py ttft`)

| Prompt Size | **4× DGX Spark TP=4** TTFT | **4× DGX Spark TP=4** Prefill | **Mac Studio TP=2 (`1M` ctx)** TTFT | **Mac Studio TP=2 (`1M` ctx)** Prefill |
|---|---:|---:|---:|---:|
| **Short (`~30` tok, prose/code)** | **`0.27–0.30 s`** | — | **`1.49 s`** | — |
| **2K** (`~2,000` tok) | **`4.14 s`** (`2,009` tok) | **`486 tok/s`** | **`14.19 s`** (`1,996` tok) | **`141 tok/s`** |
| **8K** (`~8,132` tok) | **`17.78 s`** (`8,133` tok) | **`458 tok/s`** | **`55.00 s`** (`8,132` tok) | **`148 tok/s`** |
| **16K** (`~16,260` tok) | **`34.69 s`** (`16,255` tok) | **`469 tok/s`** | **`110.89 s`** (`16,264` tok) | **`147 tok/s`** |
| **32K** (`32,651` tok) | **`69.94 s`** (`32,651` tok) | **`467 tok/s`** | — | — |

---

## Repository Layout

```text
├── benchmarks/
│   ├── bench.py                        # Greedy decode / smoke / TTFT / needle benchmark harness
│   └── filler.py                       # Long-context synthetic prompt generator
├── dgx-spark-4x/
│   ├── convert_dense_q8_to_q4.py       # 20-core OpenMP converter: exlr8 int8 g32 -> native Tessera int4 g32
│   ├── recipe.toml                     # Tuned Tessera v0.8.8 recipe (ARX fp8, moe=tp, DSpark+TTT+beam)
│   ├── start.sh                        # Per-rank node launcher (local NVMe / NFS / sshfs)
│   ├── serve.sh                        # 4-node cluster orchestrator (start | stop | status)
│   ├── guard.sh                        # Per-node unified memory drop guard (112.0 GiB limit for 512K ctx)
│   └── dropper.sh                      # Load-time Linux page-cache dropper
└── mac-studio/
    ├── patches/
    │   └── kimi-k10-metal-q7x-tp2.patch  # Metal q7x + Q4 dense/shared + zero-copy TP=2 diff on TensorFold kimi-k10
    └── scripts/
        ├── serve_tp1.sh                # Single 512 GB Mac Studio (TP=1) server launcher
        ├── serve_tp2_r0.sh             # Mac A (512 GB, Rank 0, halves [0,16) zero-copy) TP=2 launcher
        ├── serve_tp2_r1.sh             # Mac B (256 GB, Rank 1, halves [16,24) + shared K3 Q4) TP=2 launcher
        ├── slice_k1_to_macb.py         # TB5 streaming slicer (~1.46 GB/s) for Mac B Rank 1
        ├── rank0-kimi-k10.example.json # 4x TB5 MCDMA fabric template (Rank 0)
        ├── rank1-kimi-k10.example.json # 4x TB5 MCDMA fabric template (Rank 1)
        └── memguard.py                 # macOS unified memory guard
```

---

## Part 1 — 4× NVIDIA DGX Spark (Tessera v0.8.8 + Native `INT4_G32` Q4-Dense)

### Key Engineering Wins
1. **Native `INT4_G32` Dense Shadow Checkpoint (`dgx-spark-4x/convert_dense_q8_to_q4.py`)**:
   - The stock `kindlingai/kimi-k3.1-pro-exlr8` (`k1`) checkpoint stores all 577 dense matrices in `int8 g32` (`q8_0`, `48.20 GB`), and `tesserax` v0.8.8 does not re-quantize `Stored::Form(q8_0)` tensors at load time.
   - However, Tessera's `exlr8` loader natively supports `"format": "int4 g32"` (`record[0] = 2`, `q4` + `s4`, symmetric `block::Nibble`, `HALVES=false`) and routes it directly to Blackwell's `fast_mm_int4` / `fast_gemv_int4_g32` kernels.
   - `convert_dense_q8_to_q4.py` converts all 577 dense matrices in ~100 seconds on one Spark (`48.20 GB → 28.30 GB`), symlinking `experts/`, `manifests/`, `exlr8-vocab.safetensors`, and tokenizer files relatively so NFS/sshfs worker nodes resolve them with zero expert duplication.
   - **Result**: dense verify time drops in half (`65.8 ms cuda_int8_g` → **`31.6 ms fast_mm_int4`**), and per-Spark peak RAM drops by `~5–6 GiB`.
2. **Dual-Rail 50 GB/s RoCEv2 ARX + `moe = "tp"` + Blackwell Lowering Knobs (`dgx-spark-4x/recipe.toml`)**:
   - `--verbs rocep1s0f1:3,roceP2p1s0f1:3`, `sum_wire = "fp8"`, `arx_sum:direct_stage = 1`, `arx_sum:multi_lane_bytes = 4096` (`all_reduce` `21.2 → 16.5 ms/step`).
   - `moe = "tp"`, `compute = "bf16"`, `picked_trellis_decode:fc1_split_k = 4`, `picked_trellis:pre_min_rows = 2048`, `ranks:own_rows = 0`, `read_threads = 2` (`picked_trellis_dec_fc1` `26.0 → 19.1 ms/step`, `down` `11.2 → 9.4 ms/step`).
   - DSpark speculative drafter with online TTT (`spec:ttt_lr = 200`, `spec:ttt_every = 4`, `spec:suffix_min = 2`, `spec:beam_passes = 2`).
   - *(Note: if running the unconverted `q8_0` dense checkpoint, keeping `["cuda_int8_g:rn", 2]` and `["cuda_int8_g:warps", 4]` in `recipe.toml` lifts GB10 `tessera_i8g_mv_r8` bandwidth from `118.5 → 211.4 GB/s`.)*

### Quickstart (4× DGX Spark)
1. Download [`kindlingai/kimi-k3.1-pro-exlr8`](https://huggingface.co/kindlingai/kimi-k3.1-pro-exlr8) and [`Inferact/Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark) on your storage Spark (e.g., `.2` under `~/models-local/`).
2. Build the `28.3 GB` Q4-dense shadow checkpoint on the storage node (~100 s):
   ```bash
   python3 dgx-spark-4x/convert_dense_q8_to_q4.py \
     ~/models-local/kimi-k3.1-pro-exlr8 \
     ~/models-local/kimi-k3.1-pro-exlr8-q4d
   ```
3. Copy `dgx-spark-4x/{recipe.toml,start.sh,guard.sh,dropper.sh}` and `tesserax` (v0.8.8+) to `~/kimik31/` on all 4 Sparks, update `PEERS` / `H` IPs in `start.sh` and `serve.sh`, and start the cluster:
   ```bash
   bash dgx-spark-4x/serve.sh start
   bash dgx-spark-4x/serve.sh status
   URL=http://<RANK0_IP>:8100/v1 PASSES=2 NTOK=400 python3 benchmarks/bench.py decode
   URL=http://<RANK0_IP>:8100/v1 python3 benchmarks/bench.py ttft
   ```
   *(Default `CTX=524288` uses `10.15 GiB` `int4` KV cache per Spark; override with `CTX=262144` or `CTX=131072` if you want extra RAM headroom.)*

---

## Part 2 — Apple M5 Ultra Mac Studio (TensorFold Native Metal, TP=1 & TP=2 over 4× TB5)

### Key Engineering Wins (`mac-studio/patches/kimi-k10-metal-q7x-tp2.patch`)
1. **Rewritten `q7x` Metal Kernels (`exlr8_pmul1x.metal`)**:
   - Eliminated 2× warp divergence in bit extraction (`b0 ? ... : ...`) using branchless 64-bit funnel shifts (`uint(as_type<ulong>(uint2(w1, w0)) >> rs)`).
   - Added ping-pong double-buffered `threadgroup uint4 tg_w4[2][128]` + `tg_x[2][128]` staging (1 barrier/block), `mad24` chains, interleaved 2-tile `k3_q7x_acc2_tg`, and threadgroup staging for `count > 2` in `routed_gu_v_part` / `routed_down_v`.
   - 100% bit-exact verified on `tf-k3-exlr8-check`.
2. **Q4 Dense + Q4 Shared K3 + Overlapped Wave Scheduling (`exlr8_model.zig`)**:
   - `KIMI_DENSE_Q8=0 KIMI_INT8_Q4=1` quantizes both `int8 g32` dense layers and decoded `mul1 K3` shared experts to Q4 (`55.5 → 30.9 GiB` total dense+shared; keeps `lm_head` at Q8 to preserve prose draft acceptance).
   - Overlapped `sh_dense` (`matGlu` / `down`) behind `routed` experts in concurrent mode (`rows <= 8`), cutting 184 Metal barriers/step (`rows=1` 93-layer `profile_tp1`: `120.76 → 69.23 ms`, **`1.75×`**).
3. **Zero-Copy Asymmetric TP=2 over 4× TB5 MCDMA (`file_halves` stride)**:
   - Added `file_halves` to `Exlr8RoutedArgs` and `KIMI_SLICE_HALVES=0:16` support: **Mac A (512 GB, Rank 0)** reads halves `[0, 16)` directly out of its untouched 24-half K1.0 directory (zero extra disk, TP=1 remains intact).
   - **Mac B (256 GB, Rank 1)** runs `halves [16, 24)` + all Q4 shared experts from a `~160 GB` sliced directory (`slice_k1_to_macb.py`, streams over TB5 at `~1.46 GB/s` in `~78 s`).

### Quickstart — Single 512 GB Mac Studio (`TP=1`)
```bash
# Download prebuilt tensorfold-native from Releases (or apply patch & build with Zig + Xcode Metal SDK)
mkdir -p ~/kimi-k10/bin
cp tensorfold-native ~/kimi-k10/bin/tensorfold-native
bash mac-studio/scripts/serve_tp1.sh
```
Key TP=1 env defaults baked into `serve_tp1.sh`:
`KIMI_DENSE_Q8=0 KIMI_INT8_Q4=1 KIMI_TP1_COSTS=1 KIMI_BEAM_PASS2=1 KIMI_BEAM_THRESH_PCT=95 KIMI_VERIFY_WINDOW=12`

### Quickstart — Dual M5 Ultra Mac Studios (`512 GB + 256 GB`, `TP=2` over 4× TB5)
1. On **Mac A**, stream the `[16, 24)` Rank-1 slice to **Mac B** over Thunderbolt 5 (~2 min total):
   ```bash
   python3 mac-studio/scripts/slice_k1_to_macb.py \
     --src ~/models/kimi-k3.1-pro-exlr8-k1 \
     --dst /Users/YOURUSER/models/kimi-k3.1-pro-exlr8-k1-r1 \
     --macb YOURUSER@<MACB_TB5_IP> --lo 16 --hi 24
   ```
2. Configure your 4× TB5 RDMA device/IP mapping in `rank0-kimi-k10.json` (Mac A) and `rank1-kimi-k10.json` (Mac B) using the `*.example.json` templates (verify exact cable pairing via `ibv_devices` and `ifconfig`).
3. Start Rank 0 on Mac A and Rank 1 on Mac B simultaneously (use foreground `ssh -tt` in `tmux` so macOS Local Network privacy allows RDMA):
   ```bash
   # Rank 0 (Mac A, serves :8050)
   bash mac-studio/scripts/serve_tp2_r0.sh
   # Rank 1 (Mac B, worker :8051)
   bash mac-studio/scripts/serve_tp2_r1.sh
   ```
4. Benchmark:
   ```bash
   URL=http://<MACA_IP>:8050/v1 PASSES=2 NTOK=400 python3 benchmarks/bench.py decode
   URL=http://<MACA_IP>:8050/v1 python3 benchmarks/bench.py ttft
   ```
Key TP=2 env defaults baked into `serve_tp2_r0.sh` / `serve_tp2_r1.sh`:
`CTX=1048576 KIMI_SLICE_HALVES=0:16 KIMI_DENSE_Q8=0 KIMI_INT8_Q4=1 KIMI_TP1_COSTS=0 KIMI_BEAM_PASS2=0 KIMI_VERIFY_WINDOW=8 KIMI_PAIR_COMPACT=0`

---

## Hardware Bandwidth & Scaling Notes
- **Mac Studio TP=2 (`25.2 tok/s` prose / `39.9 tok/s` code)**: With `16/8` routed halves, Mac A processes 2/3 of routed experts while Mac B finishes early (`127.8 GiB` free RAM). If Mac B has an extra `~30 GB` of SSD space, slicing `halves [14, 24)` (`--lo 14 --hi 24` and `KIMI_SLICE_HALVES=0:14` on Mac A) balances both M5 Ultras more evenly for further prose gains.
- **4× DGX Sparks (`22.5–24.4 tok/s` prose / `42.4 tok/s` code)**: Warm verify rounds sit at `~100.8 ms/step` across 4× GB10 (`1,092 GB/s` aggregate DRAM). Crossing `30 tok/s` sustained prose on Sparks requires either `TP=6` (`1.64 TB/s`) or upstream Tessera adding a `tree_verify` entry for `kimi_k31`.

---

## Credits & Licenses
- **Base Model**: [Moonshot AI `Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
- **EXLR8 K1.0 Quantization & Tessera Engine**: [Kindling AI](https://github.com/kindlingai/tessera) (`kindlingai/kimi-k3.1-pro-exlr8`, `kindlingai/recipes`, Campfire contributors)
- **DSpark Speculative Drafter**: [Inferact `Kimi-K3.1-Pro-DSpark`](https://huggingface.co/Inferact/Kimi-K3.1-Pro-DSpark)
- **Mac Metal Engine**: [TensorFold](https://github.com/drowzeys/TensorFold)
- **Scripts, converter, and patches in this repository**: MIT License (see [LICENSE](LICENSE)).
