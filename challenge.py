"""Hand-written orders, not produced by the generator. Labels were assigned by reading each order.

    python challenge.py           # writes data/challenge.jsonl
"""
import json
import pathlib

from schema import build_prompt, dump

# (order, [(item, qty, unit), ...])
CASES = [
    ("bhaiya dhai kilo aata aur paune do litre doodh bhej dijiye", [("atta", 2.5, "kg"), ("doodh", 1.75, "l")]),
    ("2 kg pyaz 1 kg aloo adha kg tamatar", [("pyaz", 2, "kg"), ("aloo", 1, "kg"), ("tamatar", .5, "kg")]),
    ("paneer kitne ka diya? accha paav bhar de do", [("paneer", 250, "g")]),
    ("mummy ne bola hai chini dedh kilo lana", [("chini", 1.5, "kg")]),
    ("ande ek tray nahi, bas aadha darjan", [("anda", .5, "dozen")]),
    ("dus rupaye ki dhaniya aur bees ki hari mirch", [("dhaniya", 10, "inr"), ("hari mirch", 20, "inr")]),
    ("chawal do bhaiya", [("chawal", None, None)]),
    ("chawal do kilo do bhaiya", [("chawal", 2, "kg")]),
    ("do kilo chawal do aur do packet namak do", [("chawal", 2, "kg"), ("namak", 2, "packet")]),
    ("sadhe teen sau gram paneer, zyada mat dena", [("paneer", 350, "g")]),
    ("sava sau gram jeera", [("jeera", 125, "g")]),
    ("jeera dhai sau, haldi dedh sau gram", [("jeera", 250, "g"), ("haldi", 150, "g")]),
    ("doodh 1 litre, nahi 2 litre kar do, guest hain", [("doodh", 2, "l")]),
    ("besan aadha kilo aur poha ek kilo. poha rehne do ghar pe hai", [("besan", .5, "kg")]),
    ("bhaiya dukaan khuli hai kya?", []),
    ("kal wale tamatar kharab nikle the", []),
    ("moong dal aur chana dal dono aadha aadha kilo", [("moong dal", .5, "kg"), ("chana dal", .5, "kg")]),
    ("biscuit ke 3 packet, chai patti 1", [("biscuit", 3, "packet"), ("chai patti", 1, "packet")]),
    ("paune teen kilo aloo tol dena", [("aloo", 2.75, "kg")]),
    ("sava kilo gud, pichhli baar dedh kilo liya tha", [("gud", 1.25, "kg")]),
    ("adrak lehsun dono sau sau gram", [("adrak", 100, "g"), ("lehsun", 100, "g")]),
    ("kela ek darjan, pake hue dena", [("kela", 1, "dozen")]),
    ("5 nimbu aur 6 ande", [("nimbu", 5, "pcs"), ("anda", 6, "pcs")]),
    ("maida 1kg\nchini 2kg\nrefined oil 1L\nnamak 1 pkt",
     [("maida", 1, "kg"), ("chini", 2, "kg"), ("refined tel", 1, "l"), ("namak", 1, "packet")]),
    ("sarson ka tel aadha litre aur thoda dhaniya", [("sarson ka tel", .5, "l"), ("dhaniya", None, None)]),
    ("ढाई किलो आटा और पाव भर पनीर", [("atta", 2.5, "kg"), ("paneer", 250, "g")]),
    ("पौने दो सौ ग्राम अदरक देना", [("adrak", 175, "g")]),
    ("चीनी साढ़े तीन किलो, दूध डेढ़ लीटर", [("chini", 3.5, "kg"), ("doodh", 1.5, "l")]),
    ("एक दर्जन केले और बीस रुपये का धनिया", [("kela", 1, "dozen"), ("dhaniya", 20, "inr")]),
    ("प्याज दो", [("pyaz", None, None)]),
    ("rajma aadha kilo, chole paun kilo", [("rajma", .5, "kg"), ("kabuli chana", .75, "kg")]),
    ("suji dhai sau gram aur kishmish pachas gram", [("sooji", 250, "g"), ("kishmish", 50, "g")]),
    ("ek nariyal pooja ke liye, aur agarbatti 2 packet", [("nariyal", 1, "pcs"), ("agarbatti", 2, "packet")]),
    ("gajar 2 kilo, halwa banana hai", [("gajar", 2, "kg")]),
    ("bhindi taazi ho to aadha kilo, warna mat dena", [("bhindi", .5, "kg")]),
    ("toothpaste ek, sabun nahane wala char", [("toothpaste", 1, "pcs"), ("nahane ka sabun", 4, "pcs")]),
    ("dahi aadha kilo bola tha, use ek kilo kar do aur bread bhi ek packet", [("dahi", 1, "kg"), ("bread", 1, "packet")]),
    ("teen paav dahi", [("dahi", 750, "g")]),
    ("machis do packet, 10 wali nahi chhoti wali", [("machis", 2, "packet")]),
    ("sab cancel kar do bhaiya, jo bhi likhwaya tha", []),
]


def main():
    path = pathlib.Path(__file__).parent / "data" / "challenge.jsonl"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, (order, gold) in enumerate(CASES):
            row = {"id": f"hand-{i:02d}", "order": order, "prompt": build_prompt(order),
                   "completion": dump(gold), "slice": "hand_written", "tags": []}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(CASES)} hand-written rows")


if __name__ == "__main__":
    main()
