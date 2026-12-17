"""Prompt, output schema, and alias-aware scoring. Standard library only."""
import json
import re

from lexicon import ALL_ITEMS

INSTRUCTION = """Convert the kirana (grocery) order into JSON. Reply with JSON only.
Schema: {"items":[{"item":string,"qty":number|null,"unit":string|null}],"needs_clarification":boolean}
Units: kg, g, l, ml, pcs, packet, dozen, inr. Use inr when the customer gives an amount of money instead of a quantity.
If an item has no quantity, set qty and unit to null and needs_clarification to true.
Apply corrections and cancellations, and leave out anything that is not being ordered. Write item names in Roman script.

Order: """

UNITS = {"kg", "g", "l", "ml", "pcs", "packet", "dozen", "inr"}
TO_BASE = {"kg": ("g", 1000), "l": ("ml", 1000), "dozen": ("pcs", 12)}


def build_prompt(order):
    return INSTRUCTION + order


def dump(items):
    """items: list of (item, qty, unit). Returns the canonical JSON label."""
    rows = []
    for item, qty, unit in items:
        if qty is not None and float(qty).is_integer():
            qty = int(qty)
        rows.append({"item": item, "qty": qty, "unit": unit})
    obj = {"items": rows, "needs_clarification": any(r["qty"] is None for r in rows)}
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _key(text):
    return re.sub(r"[\s_-]+", " ", str(text).strip().lower())


ALIAS = {}
for _name, (_, _, _aliases, _dev) in ALL_ITEMS.items():
    for _a in [_name, *_aliases, _dev]:
        ALIAS[_key(_a)] = _name

# Correct English answers a base model may give. Accepted so the baseline isn't marked down for style.
for _a, _name in {
    "flour": "atta", "wheat flour": "atta", "pigeon peas": "toor dal", "gram flour": "besan", "onions": "pyaz",
    "potatoes": "aloo", "tomatoes": "tamatar", "green chilli": "hari mirch", "green chili": "hari mirch",
    "green chillies": "hari mirch", "coriander": "dhaniya", "cumin": "jeera", "cumin seeds": "jeera",
    "turmeric": "haldi", "cottage cheese": "paneer", "cashew": "kaju", "cashews": "kaju", "yogurt": "dahi",
    "eggs": "anda", "bananas": "kela", "lemons": "nimbu", "bath soap": "nahane ka sabun", "biscuits": "biscuit",
    "tea": "chai patti", "tea leaves": "chai patti", "incense sticks": "agarbatti", "matchbox": "machis",
    "kidney beans": "rajma", "chickpeas": "kabuli chana", "semolina": "sooji", "okra": "bhindi",
    "ladyfinger": "bhindi", "carrots": "gajar", "raisin": "kishmish", "peanut": "moongfali",
    "flattened rice": "poha", "coconuts": "nariyal",
}.items():
    ALIAS[_a] = _name


def parse(text):
    """Pull the JSON object out of a model reply. None if there isn't a valid one."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("items"), list):
        return None
    return obj


def canonical(obj):
    """Order-free, alias-free, unit-free view: 0.5 kg == 500 g, 1 dozen == 12 pcs."""
    out = []
    for row in obj["items"]:
        if not isinstance(row, dict):
            return None
        name = _key(row.get("item", ""))
        name = ALIAS.get(name, name)
        qty, unit = row.get("qty"), row.get("unit")
        if qty is None:
            out.append((name, None, None))
            continue
        if isinstance(qty, bool) or not isinstance(qty, (int, float)):
            return None
        unit = _key(unit)
        if unit in TO_BASE:
            unit, mult = TO_BASE[unit]
            qty = qty * mult
        out.append((name, round(float(qty), 3), unit))
    return sorted(out, key=str)


def score(reply, gold):
    """Per-order scores. `exact` is the headline metric."""
    g_obj = json.loads(gold)
    g = canonical(g_obj)
    obj = parse(reply)
    p = canonical(obj) if obj else None
    if p is None:
        return {"valid": 0, "exact": 0, "tp": 0, "fp": 0, "fn": len(g)}
    left, tp = list(g), 0
    for row in p:
        if row in left:
            left.remove(row)
            tp += 1
    same_flag = obj.get("needs_clarification") is g_obj["needs_clarification"]
    return {"valid": 1, "exact": int(p == g and same_flag),
            "tp": tp, "fp": len(p) - tp, "fn": len(left)}
