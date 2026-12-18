#!/usr/bin/env python3
"""bench.py [decode|ttft N1,N2,..|needle N|smoke]: Kimi K3.1 API checks. Greedy (temperature 0), thinking off,
streamed; decode tok/s = (completion_tokens-1)/(t_last - t_first). TTFT prompts are unique from the first token
(no prefix reuse)."""
import json, os, sys, time, urllib.request, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import filler
U = os.environ.get("URL", "http://127.0.0.1:8100/v1"); MODEL = os.environ.get("MODEL", "kimi-k3.1-pro")
def run(msg, mx, think=False):
    body = {"model": MODEL, "messages": [{"role": "user", "content": msg}], "max_tokens": mx, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"thinking": think, "enable_thinking": think}}
    t0 = time.time(); first = None; last = None; usage = None; out = []
    req = urllib.request.Request(U + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                dl = c.get("delta") or {}; t = (dl.get("content") or "") + (dl.get("reasoning_content") or "")
                if t:
                    last = time.time(); first = first or last; out.append(t)
    n = (usage or {}).get("completion_tokens", 0)
    return dict(ttft=(first or time.time()) - t0, tps=(n - 1) / (last - first) if n > 1 and last > first else 0,
                n=n, pt=(usage or {}).get("prompt_tokens", 0), text="".join(out))
P = {"prose": "Write a calm, detailed essay about the history of lighthouses and the people who kept them.",
     "code": "Write a Python module with a class that implements an LRU cache with get, put and a capacity, with docstrings and a short test."}
mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
if mode == "smoke":
    r = run("In two sentences: what is the capital of France and why is it famous?", 120)
    print(json.dumps(r, ensure_ascii=False))
elif mode == "decode":
    for name, msg in P.items():
        for p in range(int(os.environ.get("PASSES", 2))):
            r = run(msg, int(os.environ.get("NTOK", 400)))
            print(f"{name} pass {p}: {r['tps']:.2f} tok/s over {r['n']} tokens (TTFT {r['ttft']:.2f} s, prompt {r['pt']})", flush=True)
            if p == 0: print("   ", r["text"][:200].replace("\n", " | "), flush=True)
elif mode == "ttft":
    for n in [int(x) for x in sys.argv[2].split(",")]:
        time.sleep(5)
        tag = f"Archive {random.randint(10**8, 10**9)} begins. "
        r = run(tag + filler.make(n, n + random.randint(1, 10**6)) + "\nIn one sentence, what kind of records are above?", 24)
        print(f"TTFT prompt {r['pt']} tokens: {r['ttft']:.2f} s ({r['pt']/r['ttft']:.0f} tok/s prefill) -> {r['text'][:100]!r}", flush=True)
elif mode == "needle":
    n = int(sys.argv[2]); code = f"{random.randint(100000, 999999)}"
    needle = f"IMPORTANT NOTE: the secret vault code is {code}. Remember it."
    text = filler.make(n, 7, needle=needle, depth=float(os.environ.get("DEPTH", 0.5)))
    r = run("Read the archive below.\n\n" + text + "\n\nWhat is the secret vault code mentioned in the archive? Reply with just the number.", 32)
    print(f"needle {code} depth {os.environ.get('DEPTH', 0.5)} prompt {r['pt']} tokens TTFT {r['ttft']:.1f} s "
          f"({r['pt']/r['ttft']:.0f} tok/s) -> {r['text']!r} {'PASS' if code in r['text'] else 'FAIL'}", flush=True)
