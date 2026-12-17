"""python -m unittest test_dhai"""
import json
import pathlib
import re
import unittest

from adaption_train import keep_safe
from lexicon import FRAC, HELDOUT_ITEMS, NUM, TRAIN_ITEMS, UNIT_WORDS
from rules_baseline import predict
from schema import dump, score

DATA = pathlib.Path(__file__).parent / "data"


def rows(name):
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]


class Scoring(unittest.TestCase):
    gold = dump([("atta", .5, "kg"), ("anda", 1, "dozen")])

    def test_equivalent_answers_count(self):
        reply = '```json\n{"items":[{"item":"egg","qty":12,"unit":"pcs"},{"item":"Aata","qty":500,"unit":"g"}],"needs_clarification":false}\n```'
        self.assertEqual(score(reply, self.gold)["exact"], 1)

    def test_wrong_quantity_fails(self):
        self.assertEqual(score(self.gold.replace("0.5", "0.75"), self.gold)["exact"], 0)

    def test_wrong_flag_fails(self):
        self.assertEqual(score(self.gold.replace("false", "true"), self.gold)["exact"], 0)

    def test_garbage_never_crashes(self):
        for bad in ["", "sorry", "{", '{"items":[1]}', '{"items":[{"item":"atta","qty":"do","unit":"kg"}]}', "[]"]:
            self.assertEqual(score(bad, self.gold)["exact"], 0)


class Numbers(unittest.TestCase):
    """An independent parser must agree with the labels on clean orders."""

    def test_spoken_fractions(self):
        for order, qty, unit in [("dhai kilo atta", 2.5, "kg"), ("paune do kilo atta", 1.75, "kg"),
                                 ("sava kilo atta", 1.25, "kg"), ("sadhe teen kilo atta", 3.5, "kg"),
                                 ("dedh sau gram atta", 150, "g"), ("paune do sau gram atta", 175, "g"),
                                 ("adha paav atta", 125, "g"), ("sava paanch sau gram atta", 525, "g")]:
            self.assertEqual(score(predict(order), dump([("atta", qty, unit)]))["exact"], 1, order)

    def test_generated_labels(self):
        hard = {"correction", "cancel", "missing_qty", "distractor", "no_order"}
        clean = [r for r in rows("train") if not (hard | {"wide"}) & set(r["tags"])]
        bad = [r["order"] for r in clean if not score(predict(r["order"]), r["completion"])["exact"]]
        self.assertGreater(len(clean), 800)
        self.assertEqual(bad, [])


    def test_wide_labels(self):
        """Undo the misspellings, swap each grocery for one the parser knows, and parse again."""
        hard = {"correction", "cancel", "missing_qty", "distractor", "no_order"}
        checked, bad = 0, []
        for r in rows("train"):
            if "wide" not in r["tags"] or hard & set(r["tags"]):
                continue
            text, want, spare = r["order"].lower(), [], list(TRAIN_ITEMS)
            label = {i["item"]: i for i in json.loads(r["completion"])["items"]}
            for said, name in sorted(r["said"].items(), key=lambda x: -len(x[0])):
                unit = label[name]["unit"]
                kind = ("c", unit) if unit in ("pcs", "packet") else ("c", "pcs") if unit == "dozen" else ("w", None)
                stand_in = next(n for n in spare if TRAIN_ITEMS[n][:2] == kind)
                spare.remove(stand_in)
                text = re.sub(rf"(?<![\w-]){re.escape(said.lower())}(?![\w-])", f"<{len(want)}>", text, count=1)
                want.append((stand_in, label[name]["qty"], unit))
            for n, (stand_in, _, _) in enumerate(want):
                text = text.replace(f"<{n}>", stand_in)
            for wrong, right in r["meant"].items():
                text = re.sub(rf"(?<![a-z]){re.escape(wrong)}(?![a-z])", right, text)
            text = re.sub(r"(?<!\d)\.|\.(?!\d)|[;/&-](?!\d)| - ", " , ", text)
            checked += 1
            if not score(predict(text), dump(want))["exact"]:
                bad.append((r["order"], text, r["completion"]))
        self.assertGreater(checked, 1500)
        self.assertEqual(bad[:5], [], f"{len(bad)} of {checked}")


class Splits(unittest.TestCase):
    def test_no_overlap(self):
        train = {r["order"] for r in rows("train")}
        self.assertFalse(train & {r["order"] for n in ("test", "challenge") for r in rows(n)})

    def test_no_heldout_words_in_wide_rows(self):
        held = {w for t in (NUM, FRAC, UNIT_WORDS) for tr, te, _ in t.values() for w in te if w not in tr and len(w) > 2}
        held |= {a for _, _, al, dev in HELDOUT_ITEMS.values() for a in [*al, dev]}
        for r in rows("train"):
            text = f" {re.sub(r'[,.;/&+-]', ' ', r['order'].lower())} "
            hit = [h for h in held if f" {h} " in text]
            self.assertFalse(hit, (r["order"], hit))

    def test_heldout_items_not_in_training_labels(self):
        used = {i["item"] for r in rows("train") for i in json.loads(r["completion"])["items"]}
        self.assertFalse(used & set(HELDOUT_ITEMS))


class AdaptFilter(unittest.TestCase):
    src = [{"order": "do kilo atta, teen kilo chini", "completion": dump([("atta", 2, "kg"), ("chini", 3, "kg")])}]

    def kept(self, new):
        return keep_safe(self.src, [{"order": self.src[0]["order"], "enhanced_prompt": new,
                                     "enhanced_completion": "ignored"}])[0]

    def test_good_rephrase_kept_with_our_label(self):
        k = self.kept("Bhaiya zara do kilo aata dena, saath mein teen kilo cheeni")
        self.assertEqual(k[0]["completion"], self.src[0]["completion"])

    def test_changed_or_swapped_quantities_dropped(self):
        for bad in ["dhai kilo atta, teen kilo chini", "teen kilo atta, do kilo chini", "do kilo atta", ""]:
            self.assertEqual(self.kept(bad), [], bad)


if __name__ == "__main__":
    unittest.main()
