"""A keyword parser: the 'do you even need a model?' baseline.

rules         knows only the item names and spellings that appear in training, like the model
rules_oracle  also knows every held-out item and spelling, which no real shop parser would

    python rules_baseline.py      # writes results/rules.jsonl and results/rules_oracle.jsonl
"""
import json
import pathlib
import re

from lexicon import ALL_ITEMS, FRAC, NUM, TRAIN_ITEMS, UNIT_WORDS
from schema import dump

HERE = pathlib.Path(__file__).parent


class Vocab:
    def __init__(self, items, heldout):
        def table(src):
            return {w: k for k, (a, b, dev) in src.items() for w in [*a, *(b if heldout else []), dev]}
        self.nums, self.fracs, self.units = table(NUM), table(FRAC), table(UNIT_WORDS)
        self.items = sorted(((a.lower(), n) for n, v in items.items() for a in [*v[2], v[3]]),
                            key=lambda x: -len(x[0]))


TRAINING = Vocab(TRAIN_ITEMS, heldout=False)
ORACLE = Vocab(ALL_ITEMS, heldout=True)


def tokens(order, vocab=ORACLE):
    """Order text -> [('item'|'num'|'frac'|'unit'|'break', value)], ignoring everything else."""
    text = re.sub(r"\b(de|kar|bhej|dena|rehne)\s*do\b", " ", order.lower())
    text = re.sub(r"(दे|कर|भेज|रहने) दो", " ", text)
    text = re.sub(r"(\d)([a-z])", r"\1 \2", text)
    for alias, name in vocab.items:
        text = re.sub(rf"(?<!\S){re.escape(alias)}(?![^\s,.?])", f" @{name.replace(' ', '_')} ", text)
    out = []
    for t in re.findall(r"@\w+|\d+/\d+|\d+(?:\.\d+)?|[,+\n]|[^\s,.?+@]+", text):
        if t in ",+\n":
            out.append(("break", None))
        elif t[0] == "@":
            out.append(("item", t[1:].replace("_", " ")))
        elif re.fullmatch(r"\d+/\d+", t):
            a, b = map(int, t.split("/"))
            out.append(("num", a / b if b else 0))
        elif re.fullmatch(r"\d+(\.\d+)?", t):
            out.append(("num", float(t)))
        elif t in vocab.fracs:
            out.append(("frac", vocab.fracs[t]))
        elif t in vocab.units:
            out.append(("unit", vocab.units[t]))
        elif t in vocab.nums:
            out.append(("num", vocab.nums[t]))
    return out


def read_quantity(toks, i):
    """Quantity starting at i -> (qty, unit, next index) or None."""
    start, value = i, None
    if i < len(toks) and toks[i][0] == "frac":
        f, i = toks[i][1], i + 1
        n = None
        if f in ("sava", "sadhe", "paune") and i < len(toks) and toks[i][0] == "num":
            n, i = toks[i][1], i + 1
        value = {"adha": .5, "pauna": .75, "dedh": 1.5, "dhai": 2.5,
                 "sava": (n or 1) + .25, "sadhe": (n or 0) + .5, "paune": (n or 1) - .25}[f]
    elif i < len(toks) and toks[i][0] == "num":
        value, i = toks[i][1], i + 1
    unit = None
    while i < len(toks) and toks[i][0] == "unit":
        u, i = toks[i][1], i + 1
        if u == "sau":
            value = (value or 1) * 100
        elif u == "paav":
            value, unit = (value or 1) * 250, "g"
            if i < len(toks) and toks[i] == ("unit", "kg"):  # "paav kilo"
                i += 1
            break
        else:
            unit = u
            break
    return (value, unit, i) if i > start and value is not None and unit else None


def predict(order, vocab=ORACLE):
    toks, i, pending, found = tokens(order, vocab), 0, None, {}
    last = None
    while i < len(toks):
        q = read_quantity(toks, i)
        if q:
            if last is not None and found.get(last) == (None, None):
                found[last] = q[:2]
                last = None
            else:
                pending = q[:2]
            i = q[2]
        else:
            nxt = toks[i + 1] if i + 1 < len(toks) else ("", None)
            if toks[i][0] == "num" and nxt[0] == "item" and ALL_ITEMS[nxt[1]][0] == "c":
                pending = (toks[i][1], ALL_ITEMS[nxt[1]][1])  # "5 nimbu"
            elif toks[i][0] == "break":
                pending = last = None
            elif toks[i][0] == "item":
                last = toks[i][1]
                found[last] = pending or (None, None)
                if pending:
                    pending, last = None, None
            i += 1
    return dump([(n, q, u) for n, (q, u) in found.items()])


def main():
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for run, vocab in (("rules", TRAINING), ("rules_oracle", ORACLE)):
        with (out / f"{run}.jsonl").open("w", encoding="utf-8") as f:
            for name in ("test", "challenge"):
                for line in (HERE / "data" / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
                    r = json.loads(line)
                    reply = predict(r["order"], vocab)
                    f.write(json.dumps({"id": r["id"], "reply": reply}, ensure_ascii=False) + "\n")
    print("wrote results/rules.jsonl and results/rules_oracle.jsonl")


if __name__ == "__main__":
    main()
