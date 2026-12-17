"""Build the train and test files. Labels come from the generator, not from a model.

    python generate.py            # writes data/train.jsonl and data/test.jsonl
"""
import argparse
import json
import pathlib
import random

from lexicon import FRAC, HELDOUT_ITEMS, NUM, TRAIN_ITEMS, UNIT_WORDS
from schema import build_prompt, dump
import wide

GREET = {
    "train": ["bhaiya", "bhaiya ji", "uncle", "namaste bhaiya", "hello", "suno bhaiya", ""],
    "test": ["are bhai", "sharma ji", "namaskar ji", "oye chhotu", ""],
    "dev": ["भैया", "नमस्ते भैया", "अंकल जी", ""],
}
CLOSE = {
    "train": ["de do", "de dena", "bhej do", "chahiye", "bhijwa dena", "pack kar do", ""],
    "test": ["ghar pe pahucha dena", "nikaal ke rakhna", "dedo jaldi", "lagega", ""],
    "dev": ["दे दो", "भेज दो", "चाहिए", "दे देना", ""],
}
# Contains numbers and groceries talk, but orders nothing.
NOISE = {
    "train": ["paanch baje tak aa jaunga", "ghar pe 4 mehmaan aa rahe hain", "hisaab mein likh lena",
              "kal ka 50 rupaye baaki hai", "flat number 302 hai", "jaldi karna please"],
    "test": ["teen log khane pe aa rahe hain", "8 baje dukaan band mat karna",
             "pichhla 120 udhaar chuka diya tha", "gate number 2 pe aana"],
    "dev": ["पांच बजे तक भेज देना", "घर पर 4 मेहमान आ रहे हैं", "हिसाब में लिख लेना"],
}
FIX = {
    "train": ["nahi nahi, {i} {q} kar do", "sorry {i} {q} karna", "{i} {q} hi rakhna, pehle wala galat tha"],
    "test": ["arre ruko, {i} ka {q} kar dijiye", "{i} badal ke {q} kar dena"],
    "dev": ["नहीं नहीं, {i} {q} कर दो", "सॉरी, {i} {q} कर देना"],
}
CANCEL = {
    "train": ["{i} rehne do", "{i} mat dena", "{i} cancel kar do"],
    "test": ["{i} abhi nahi chahiye", "{i} hata dena list se"],
    "dev": ["{i} रहने दो", "{i} मत देना"],
}
ASK = {  # questions, not orders
    "train": ["{i} ka rate kya hai", "{i} aaya kya", "{i} kitne ka hai aajkal"],
    "test": ["{i} taaza hai kya", "{i} mehnga ho gaya kya"],
    "dev": ["{i} का रेट क्या है", "{i} आया क्या"],
}
JOIN = {"train": [", ", " aur ", " , ", " + "], "test": [" phir ", " saath mein ", "\n"], "dev": [", ", " और "]}

for _table, _name in ((GREET, "GREET"), (CLOSE, "CLOSE"), (NOISE, "NOISE"), (FIX, "FIX"), (CANCEL, "CANCEL"),
                      (ASK, "ASK"), (JOIN, "JOIN")):
    _table["wide"] = _table["train"] + 2 * getattr(wide, _name)  # version 2: far more ways to say things

FRAC_KINDS = ["dedh", "dhai", "sava1", "sava", "sadhe", "paune"]
# Adaption's Visualize showed paune and sadhe were the rarest quantity words, so extra rows lean on them.
RARE_KINDS = ["sadhe", "paune"]


class Maker:
    def __init__(self, rng, style, items, frac_kinds=FRAC_KINDS):
        self.rng, self.style, self.items, self.frac_kinds = rng, style, items, frac_kinds
        self.said = {}
        self.clean = {}  # misspelt word -> what was meant, so labels can be checked independently

    def w(self, table, key):
        train, test, dev = table[key]
        if self.style == "dev":
            return dev
        word = self.rng.choice(test if self.style == "test" else train)
        if self.style == "wide" and len(word) > 2 and self.rng.random() < .35:
            new = wide.misspell(self.rng, word)
            if self.clean.setdefault(new, word) == word:
                return new
        return word

    def frac_number(self):
        """A spoken number with a fraction word: (words, value, tag)."""
        r = self.rng
        kind = r.choice(self.frac_kinds)
        if kind == "dedh":
            return self.w(FRAC, "dedh"), 1.5
        if kind == "dhai":
            return self.w(FRAC, "dhai"), 2.5
        if kind == "sava1":
            return self.w(FRAC, "sava"), 1.25
        if kind == "sava":
            n = r.randint(2, 6)
            return f"{self.w(FRAC, 'sava')} {self.w(NUM, n)}", n + 0.25
        if kind == "sadhe":  # 1.5 and 2.5 have their own words, so sadhe starts at 3
            n = r.randint(3, 9)
            return f"{self.w(FRAC, 'sadhe')} {self.w(NUM, n)}", n + 0.5
        n = r.randint(2, 6)
        return f"{self.w(FRAC, 'paune')} {self.w(NUM, n)}", n - 0.25

    def measure(self, big, small):
        """Weight or volume."""
        r, u = self.rng, lambda k: self.w(UNIT_WORDS, k)
        kind = r.choice(["int", "digit", "decimal", "half", "pauna", "frac", "frac", "frac",
                         "sau", "fracsau", "smalldigit"] + (["paav", "paav"] if big == "kg" else []))
        if kind == "int":
            n = r.choice([1, 2, 3, 4, 5, 6, 10])
            return f"{self.w(NUM, n)} {u(big)}", n, big, None
        if kind == "digit":
            n = r.choice([1, 2, 3, 5, 10])
            return f"{n}{r.choice(['', ' '])}{u(big)}", n, big, None
        if kind == "decimal":
            s, v = r.choice([("1/2", 0.5), ("1.5", 1.5), ("2.5", 2.5), ("0.5", 0.5)])
            return f"{s} {u(big)}", v, big, None
        if kind == "half":
            return f"{self.w(FRAC, 'adha')} {u(big)}", 0.5, big, "fraction"
        if kind == "pauna":
            return f"{self.w(FRAC, 'pauna')} {u(big)}", 0.75, big, "fraction"
        if kind == "frac":
            s, v = self.frac_number()
            return f"{s} {u(big)}", v, big, "fraction"
        if kind == "sau":
            n = r.choice([1, 2, 3, 4, 5, 8])
            lead = "" if n == 1 and r.random() < .5 else self.w(NUM, n) + " "
            return f"{lead}{u('sau')} {u(small)}", n * 100, small, None
        if kind == "fracsau":
            s, v = self.frac_number()
            return f"{s} {u('sau')} {u(small)}", v * 100, small, "fraction"
        if kind == "smalldigit":
            n = r.choice([50, 100, 200, 250, 500, 750])
            return f"{n}{r.choice(['', ' '])}{u(small)}", n, small, None
        s, v = r.choice([("", 1), (self.w(NUM, 1) + " ", 1), (self.w(FRAC, "adha") + " ", .5),
                         (self.w(FRAC, "dedh") + " ", 1.5), (self.w(FRAC, "dhai") + " ", 2.5),
                         (self.w(NUM, 3) + " ", 3)])
        tail = f" {u('kg')}" if s == "" else ""
        return f"{s}{u('paav')}{tail}", v * 250, "g", "fraction"

    def count(self, unit):
        r = self.rng
        if unit == "pcs" and r.random() < .35:
            s, v, t = r.choice([(self.w(NUM, 1), 1, None), (self.w(NUM, 2), 2, None),
                                (self.w(FRAC, "adha"), .5, "fraction"), (self.w(FRAC, "dedh"), 1.5, "fraction")])
            return f"{s} {self.w(UNIT_WORDS, 'dozen')}", v, "dozen", t
        n = r.choice([1, 2, 3, 4, 5, 6, 10, 12])
        s = str(n) if r.random() < .4 else self.w(NUM, n)
        if r.random() < .3:  # "5 nimbu", "do bread": no unit word at all
            return s, n, unit, "bare_count"
        return f"{s} {self.w(UNIT_WORDS, unit)}", n, unit, None

    def money(self):
        r = self.rng
        if r.random() < .25:
            s, v = self.frac_number()
            s, v, t = f"{s} {self.w(UNIT_WORDS, 'sau')}", v * 100, "fraction"
        else:
            v, t = r.choice([10, 20, 30, 50]), None
            s = str(v) if r.random() < .5 else self.w(NUM, v)
        ka = "का" if self.style == "dev" else "ka"
        return f"{s} {self.w(UNIT_WORDS, 'inr')} {ka}", v, "inr", t

    def quantity(self, name, allow_money=True):
        kind, unit, _, _ = self.items[name]
        if allow_money and kind == "w" and self.rng.random() < .15:
            return self.money()
        if kind == "c":
            return self.count(unit)
        return self.measure("kg", "g") if kind == "w" else self.measure("l", "ml")

    def surface(self, name):
        _, _, aliases, dev = self.items[name]
        if self.style == "dev":
            return dev
        word = self.rng.choice(aliases)
        if self.style == "wide" and name in TRAIN_ITEMS and self.rng.random() < .25:
            return " ".join(wide.misspell(self.rng, w) if len(w) > 3 else w for w in word.split())
        return word

    def order(self):
        r, st = self.rng, self.style
        tags = set()
        if r.random() < .05:  # nothing is ordered
            name = r.choice([n for n, v in self.items.items() if st != "dev" or v[3]])
            text = r.choice(ASK[st]).format(i=self.surface(name))
            text = " ".join(x for x in [r.choice(GREET[st]), text] if x)
            return text, [], {"no_order"}
        pool = [n for n, v in self.items.items() if st != "dev" or v[3]]
        names = r.sample(pool, r.choices([1, 2, 3, 4, 5], [25, 30, 25, 13, 7])[0])
        said = self.said = {n: self.surface(n) for n in names}
        segs, gold = [], {}
        for n in names:
            if self.items[n][0] != "c" and r.random() < .08:
                # "chini do" here means "give sugar": `do` is a verb, not the number two.
                give = r.choice(["दे दो", "भी"]) if st == "dev" else r.choice(["do", "bhi", "de do"])
                segs.append(f"{said[n]} {give}")
                gold[n] = (None, None)
                tags.add("missing_qty")
                continue
            q, v, unit, tag = self.quantity(n)
            if tag:
                tags.add(tag)
            if unit == "inr" or tag == "bare_count":  # always said before the item
                if unit == "inr":
                    tags.add("money")
                segs.append(f"{q} {said[n]}")
            else:
                segs.append(f"{q} {said[n]}" if r.random() < .6 else f"{said[n]} {q}")
            gold[n] = (v, unit)
        text = segs[0]
        for s in segs[1:]:
            text += r.choice(JOIN[st]) + s
        text = " ".join(x for x in [r.choice(GREET[st]), text, r.choice(CLOSE[st])] if x)
        tail, roll = [], r.random()
        if roll < .15:
            n = r.choice(names)
            q, v, unit, tag = self.quantity(n, allow_money=False)
            tail.append(r.choice(FIX[st]).format(i=said[n], q=q))
            gold[n] = (v, unit)
            tags.add("correction")
            if tag:
                tags.add(tag)
        elif roll < .25 and len(names) > 1:
            n = r.choice(names)
            tail.append(r.choice(CANCEL[st]).format(i=said[n]))
            del gold[n]
            tags.add("cancel")
        if r.random() < .2:
            tail.insert(r.randint(0, len(tail)), r.choice(NOISE[st]))
            tags.add("distractor")
        text = ", ".join([text, *tail])
        if not any(q is None for q, _ in gold.values()):
            tags.discard("missing_qty")
        return text, [(n, *gold[n]) for n in names if n in gold], tags or {"plain"}


def build(rng, n, style_weights, items, split, seen, frac_kinds=FRAC_KINDS, need=None):
    rows = []
    while len(rows) < n:
        style = rng.choices(*zip(*style_weights))[0]
        text, gold, tags = Maker(rng, style, items, frac_kinds).order()
        if text in seen or (need and need not in tags):
            continue
        seen.add(text)
        rows.append({"id": f"{split}-{len(rows):05d}", "order": text, "prompt": build_prompt(text),
                     "completion": dump(gold), "slice": split,
                     "tags": sorted(tags | ({"devanagari"} if style == "dev" else set()))})
    return rows


def wide_items(rng):
    """The known groceries, the extra ones, and a few invented words that can only be copied."""
    items = {n: v for n, v in TRAIN_ITEMS.items() if rng.random() < .35}
    items.update(wide.EXTRA)
    for _ in range(60):
        w = wide.made_up(rng)
        kind, unit = rng.choice([("w", None), ("w", None), ("v", None), ("c", "packet"), ("c", "pcs")])
        items.setdefault(w, (kind, unit, [w], None))
    return items


def build_wide(rng, n, seen):
    rows = []
    while len(rows) < n:
        style = "dev" if rng.random() < .15 else "wide"
        maker = Maker(rng, style, wide_items(rng), FRAC_KINDS + RARE_KINDS)
        text, gold, tags = maker.order()
        roll = rng.random()
        if style == "wide" and roll < .12:
            text = text[0].upper() + text[1:]
        elif style == "wide" and roll < .15:
            text = text.upper()
        if text in seen:
            continue
        seen.add(text)
        rows.append({"id": f"wide-{len(rows):05d}", "order": text, "prompt": build_prompt(text), "completion": dump(gold),
                     "slice": "wide", "tags": sorted(tags | {"wide"} | ({"devanagari"} if style == "dev" else set())),
                     "meant": maker.clean, "said": {v: n for n, v in maker.said.items()}})
    return rows


def write(path, rows):
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=2500)
    ap.add_argument("--rare", type=int, default=500, help="extra training rows for rare quantity words")
    ap.add_argument("--wide", type=int, default=6000, help="rows with many more groceries, spellings and phrasings")
    ap.add_argument("--test", type=int, default=200, help="rows per test slice")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    out, seen = pathlib.Path(__file__).parent / "data", set()
    rng = random.Random(a.seed)
    # Tests first, so training can never contain a test order.
    mix = [("train", 85), ("dev", 15)]
    test = build(rng, a.test, mix, TRAIN_ITEMS, "same_style", seen)
    test += build(rng, a.test, [("test", 1)], TRAIN_ITEMS, "new_phrasing", seen)
    test += build(rng, a.test, [("test", 85), ("dev", 15)], HELDOUT_ITEMS, "new_items", seen)
    write(out / "test.jsonl", test)
    train = build(rng, a.train, mix, TRAIN_ITEMS, "train", seen)
    train += build(rng, a.rare, mix, TRAIN_ITEMS, "rare", seen, RARE_KINDS, need="fraction")
    train += build_wide(rng, a.wide, seen)
    rng.shuffle(train)
    write(out / "train.jsonl", train)
    print(f"wrote {len(train)} train rows and {len(test)} test rows to {out}")


if __name__ == "__main__":
    main()
