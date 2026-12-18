"""filler.py: deterministic varied filler text sized in Kimi tokens (tokenizer.json from the model)."""
import random
from tokenizers import Tokenizer
TOK = Tokenizer.from_file(__file__.rsplit('/',1)[0] + "/tok/tokenizer.json")
PLACES = ["harbour","valley","mill","library","orchard","bridge","market","forge","abbey","quarry","lighthouse","granary"]
NAMES = ["Ada","Bram","Cora","Dov","Esme","Finn","Greta","Hugo","Ines","Jory","Kira","Lior","Mara","Nils","Oona","Pia"]
VERBS = ["repaired","painted","measured","recorded","carried","sorted","inspected","cleaned","counted","mended"]
def sentence(r):
    return (f"In year {r.randint(1500,1950)}, {r.choice(NAMES)} {r.choice(VERBS)} {r.randint(2,900)} "
            f"{r.choice(['crates','nets','lamps','books','stones','barrels','ropes','maps'])} near the {r.choice(PLACES)} "
            f"of district {r.randint(1,400)}, and the ledger noted the weather as {r.choice(['calm','windy','foggy','bright','wet','cold'])}. ")
def ntok(s): return len(TOK.encode(s, add_special_tokens=False).ids)
def make(target, seed, needle=None, depth=0.5):
    r = random.Random(seed); parts = []; n = 0
    while n < target:
        chunk = "".join(sentence(r) for _ in range(200)); c = ntok(chunk)
        parts.append(chunk); n += c
    while n > target and len(parts) > 0:  # trim last chunk by sentences
        last = parts.pop(); n -= ntok(last)
        ss = last.split(". "); keep = []
        for s in ss:
            t = ntok(s + ". ")
            if n + t > target: break
            keep.append(s + ". "); n += t
        parts.append("".join(keep)); break
    text = "".join(parts)
    if needle:
        cut = int(len(text) * depth); cut = text.find(". ", cut) + 2
        text = text[:cut] + needle + " " + text[cut:]
    return text
