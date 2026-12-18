# Keys abliteration add-on (k1.0)

Overlay (gated, automatic approval):

**https://huggingface.co/drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on**

L10–70 `self_attn.o_proj` only, λ=3.5. Experts and DSpark stay this recipe's stock pack. Never write stock in place.

```bash
hf download drowzeys/keys-kimi-k3.1pro-unleashed-diablo-add-on --local-dir ~/kimi-k31-wo-ablit
python3 ~/kimi-k31-wo-ablit/apply_o_proj.py \
  --src ~/models-local/kimi-k3.1-pro-exlr8 \
  --dst ~/models-local/kimi-k3.1-pro-exlr8-ablit \
  --sidecar ~/kimi-k31-wo-ablit/o_proj_l10_70_k10.safetensors
python3 dgx-spark-4x/convert_dense_q8_to_q4.py \
  ~/models-local/kimi-k3.1-pro-exlr8-ablit \
  ~/models-local/kimi-k3.1-pro-exlr8-q4d-ablit
MODEL_NAME=kimi-k3.1-pro-exlr8-q4d-ablit CTX=131072 bash dgx-spark-4x/serve.sh start
```

Mac: apply onto `~/models/kimi-k3.1-pro-exlr8-k1`, copy `dense/*.ok`, point `MODEL=` at the dest (both ranks).

Gated 2026-12-18: Spark Tessera **refusal32 32/32 · cyber 22/22**. Mac TP2 **29/32 · 22/22**.
