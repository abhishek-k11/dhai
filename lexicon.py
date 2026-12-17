"""Vocabulary for Hinglish / Hindi kirana orders.

kind: w = sold by weight, v = by volume, c = by count.
The first romanised alias is the canonical name used in labels.
"""

# canonical: (kind, count_unit, romanised aliases, Devanagari name)
TRAIN_ITEMS = {
    "atta": ("w", None, ["atta", "aata", "aatta"], "आटा"),
    "chini": ("w", None, ["chini", "cheeni", "sugar"], "चीनी"),
    "chawal": ("w", None, ["chawal", "chaawal", "rice"], "चावल"),
    "toor dal": ("w", None, ["toor dal", "arhar dal", "tur daal"], "तूर दाल"),
    "moong dal": ("w", None, ["moong dal", "mung daal"], "मूंग दाल"),
    "chana dal": ("w", None, ["chana dal", "channa daal"], "चना दाल"),
    "besan": ("w", None, ["besan", "baisan"], "बेसन"),
    "maida": ("w", None, ["maida", "maidaa"], "मैदा"),
    "poha": ("w", None, ["poha", "pohaa"], "पोहा"),
    "pyaz": ("w", None, ["pyaz", "pyaaz", "onion"], "प्याज"),
    "aloo": ("w", None, ["aloo", "aalu", "potato"], "आलू"),
    "tamatar": ("w", None, ["tamatar", "tamater", "tomato"], "टमाटर"),
    "adrak": ("w", None, ["adrak", "adrakh", "ginger"], "अदरक"),
    "lehsun": ("w", None, ["lehsun", "lahsun", "garlic"], "लहसुन"),
    "hari mirch": ("w", None, ["hari mirch", "hari mirchi"], "हरी मिर्च"),
    "dhaniya": ("w", None, ["dhaniya", "dhania"], "धनिया"),
    "jeera": ("w", None, ["jeera", "zeera"], "जीरा"),
    "haldi": ("w", None, ["haldi", "haldee"], "हल्दी"),
    "paneer": ("w", None, ["paneer", "panir"], "पनीर"),
    "gud": ("w", None, ["gud", "gur", "jaggery"], "गुड़"),
    "moongfali": ("w", None, ["moongfali", "mungfali", "peanuts"], "मूंगफली"),
    "kaju": ("w", None, ["kaju", "kaaju"], "काजू"),
    "doodh": ("v", None, ["doodh", "dudh", "milk"], "दूध"),
    "sarson ka tel": ("v", None, ["sarson ka tel", "sarso tel", "mustard oil"], "सरसों का तेल"),
    "refined tel": ("v", None, ["refined tel", "refined oil", "refind tel"], "रिफाइंड तेल"),
    "dahi": ("w", None, ["dahi", "curd"], "दही"),
    "anda": ("c", "pcs", ["anda", "ande", "egg"], "अंडे"),
    "kela": ("c", "pcs", ["kela", "kele", "banana"], "केले"),
    "nimbu": ("c", "pcs", ["nimbu", "neembu", "lemon"], "नींबू"),
    "nahane ka sabun": ("c", "pcs", ["nahane ka sabun", "nahane wala sabun"], "नहाने का साबुन"),
    "bread": ("c", "packet", ["bread", "bred"], "ब्रेड"),
    "biscuit": ("c", "packet", ["biscuit", "biskut"], "बिस्कुट"),
    "namak": ("c", "packet", ["namak", "salt"], "नमक"),
    "chai patti": ("c", "packet", ["chai patti", "chaipatti", "chai ki patti"], "चाय पत्ती"),
    "noodles": ("c", "packet", ["noodles", "nudals"], "नूडल्स"),
    "agarbatti": ("c", "packet", ["agarbatti", "agarbati"], "अगरबत्ती"),
    "machis": ("c", "packet", ["machis", "maachis"], "माचिस"),
}

# Never appear in training: they test whether the model copies an unknown item.
HELDOUT_ITEMS = {
    "rajma": ("w", None, ["rajma", "raajma"], "राजमा"),
    "kabuli chana": ("w", None, ["kabuli chana", "kabli chana", "chole"], "काबुली चना"),
    "sooji": ("w", None, ["sooji", "suji", "rava"], "सूजी"),
    "bhindi": ("w", None, ["bhindi", "bhendi"], "भिंडी"),
    "gajar": ("w", None, ["gajar", "gaajar", "carrot"], "गाजर"),
    "kishmish": ("w", None, ["kishmish", "kismis", "raisins"], "किशमिश"),
    "nariyal tel": ("v", None, ["nariyal tel", "nariyal ka tel", "coconut oil"], "नारियल तेल"),
    "nariyal": ("c", "pcs", ["nariyal", "coconut"], "नारियल"),
    "papad": ("c", "packet", ["papad", "paapad"], "पापड़"),
    "toothpaste": ("c", "pcs", ["toothpaste", "tooth paste"], "टूथपेस्ट"),
}

ALL_ITEMS = {**TRAIN_ITEMS, **HELDOUT_ITEMS}

# number: (train spellings, held-out spellings, Devanagari)
NUM = {
    1: (["ek"], ["aek"], "एक"),
    2: (["do"], ["doh"], "दो"),
    3: (["teen"], ["tin"], "तीन"),
    4: (["char", "chaar"], ["chaar"], "चार"),
    5: (["paanch", "panch"], ["paach"], "पांच"),
    6: (["chhe", "che"], ["chhah"], "छह"),
    7: (["saat"], ["sat"], "सात"),
    8: (["aath"], ["ath"], "आठ"),
    9: (["nau"], ["no"], "नौ"),
    10: (["das"], ["dus"], "दस"),
    12: (["barah"], ["baarah"], "बारह"),
    15: (["pandrah"], ["pandra"], "पंद्रह"),
    20: (["bees"], ["bis"], "बीस"),
    30: (["tees"], ["tis"], "तीस"),
    40: (["chalis"], ["chaalis"], "चालीस"),
    50: (["pachas"], ["pachaas"], "पचास"),
}

FRAC = {
    "adha": (["adha", "aadha"], ["aadhaa"], "आधा"),
    "pauna": (["pauna", "paun"], ["paona"], "पौन"),
    "sava": (["sava", "sawa"], ["savaa"], "सवा"),
    "dedh": (["dedh", "derh"], ["daidh"], "डेढ़"),
    "dhai": (["dhai", "dhaai"], ["dhayi"], "ढाई"),
    "sadhe": (["sadhe", "saade"], ["saadhe"], "साढ़े"),
    "paune": (["paune", "pone"], ["paunay"], "पौने"),
}

UNIT_WORDS = {
    "kg": (["kilo", "kg"], ["kilo", "kgs"], "किलो"),
    "g": (["gram", "gm"], ["graam", "gms"], "ग्राम"),
    "l": (["litre", "liter"], ["litter", "ltr"], "लीटर"),
    "ml": (["ml"], ["ml"], "एमएल"),
    "paav": (["paav", "pav"], ["pau"], "पाव"),
    "sau": (["sau"], ["so"], "सौ"),
    "dozen": (["darjan", "dozen"], ["darzan"], "दर्जन"),
    "packet": (["packet", "pkt"], ["paket"], "पैकेट"),
    "pcs": (["piece", "pc"], ["pis"], "पीस"),
    "inr": (["rupaye", "rs"], ["rupay", "rupees"], "रुपये"),
}
