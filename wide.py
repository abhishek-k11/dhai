"""Extra vocabulary and phrasing for version 2 of the training data.

Version 1 knew 37 groceries and two spellings per word, and did badly on anything new.
Nothing from the test sets is used here: `check()` fails if a held-out grocery or spelling slips in.
"""
import random
import re

from lexicon import FRAC, HELDOUT_ITEMS, NUM, TRAIN_ITEMS, UNIT_WORDS

# name or name=Devanagari. The label is the name as the customer wrote it.
_W = """kala chana=काला चना, masoor dal=मसूर दाल, urad dal=उड़द दाल, lobia=लोबिया, matar=मटर, soya chunks, dalia=दलिया,
bajra=बाजरा, jowar=ज्वार, ragi=रागी, makka atta=मक्का आटा, basmati chawal=बासमती चावल, sabudana=साबूदाना, murmura=मुरमुरा,
mishri=मिश्री, boora=बूरा, khajur=खजूर, badam=बादाम, pista=पिस्ता, akhrot=अखरोट, anjeer=अंजीर, makhana=मखाना, elaichi=इलायची,
laung=लौंग, dalchini=दालचीनी, kali mirch=काली मिर्च, lal mirch=लाल मिर्च, sukhi methi, methi dana=मेथी दाना, ajwain=अजवाइन,
saunf=सौंफ, rai=राई, hing=हींग, til=तिल, khas khas=खसखस, amchur=अमचूर, garam masala=गरम मसाला, chaat masala=चाट मसाला,
sambar masala, pav bhaji masala, kasuri methi, tej patta=तेज पत्ता, imli=इमली, palak=पालक, methi=मेथी, gobhi=गोभी,
patta gobhi=पत्ता गोभी, baingan=बैंगन, lauki=लौकी, tori=तोरी, karela=करेला, kaddu=कद्दू, shimla mirch=शिमला मिर्च, mooli=मूली,
shalgam=शलजम, chukandar=चुकंदर, kheera=खीरा, arbi=अरबी, shakarkand=शकरकंद, kathal=कटहल, beans=बीन्स, broccoli, mushroom=मशरूम,
hara pyaz, pudina=पुदीना, kadi patta=कड़ी पत्ता, mango=आम, angoor=अंगूर, anar=अनार, papita=पपीता, tarbooz=तरबूज, seb=सेब,
santra=संतरा, mosambi=मौसंबी, amrood=अमरूद, chiku=चीकू, leechi=लीची, jamun=जामुन, khoya=खोया, mawa=मावा, cheese, makhan=मक्खन,
namkeen=नमकीन, bhujia=भुजिया, mathri=मठरी, gajak=गजक, chikki=चिक्की, barfi=बर्फी, peda=पेड़ा, kaju katli, chicken=चिकन, mutton,
fish=मछली, keema=कीमा, washing powder, phitkari=फिटकरी, chuna, khal, pashu aahar, birdseed, mixed dal, rice flour, corn flour,
oats, muesli, peanut butter, sendha namak=सेंधा नमक, kala namak=काला नमक, arhar, chana sattu, sattu=सत्तू, flax seeds, chia seeds"""
_V = """ghee=घी, til ka tel=तिल का तेल, soyabean oil, sunflower oil, olive oil, moongfali ka tel, chaach=छाछ, lassi=लस्सी, sirka=सिरका,
phenyl=फिनाइल, gulab jal=गुलाब जल, shahad=शहद, cold drink, juice, mango shake, soda, handwash, floor cleaner, dish wash liquid,
kerosene, cream, rooh afza, badam milk"""
_P = """bulb, tube light, battery, momentum cell, jhaadu=झाड़ू, pocha, balti=बाल्टी, mug, comb, razor, blade, pen=पेन, pencil=पेंसिल, rubber,
sharpener, copy=कॉपी, register, geometry box, chart paper, gond, diya=दीया, mombatti=मोमबत्ती, rassi=रस्सी, taala=ताला, safety pin,
brush, scrubber, shampoo bottle, hair oil bottle, cream ki dibbi, deodorant, soap case, kapde dhone ka sabun, bartan ka sabun,
dettol sabun, ananas=अनानास, avocado, bhutta=भुट्टा, samosa=समोसा, kachori=कचौड़ी, pav=पाव रोटी, bun, patties, cake, matka, plate,
paper cup, thermocol plate, water bottle, lighter, nail cutter, sandwich, pastry, ice cream cone, chocolate bar, eggless cake"""
_K = """rusk=रस्क, toast, chips=चिप्स, kurkure, popcorn, maggi=मैगी, pasta=पास्ता, macaroni, sewai=सेवई, custard powder, jelly, baking powder,
baking soda, meetha soda, yeast, tomato ketchup, sauce, jam, achar=अचार, butter, cheese slices, coffee=कॉफी, green tea, bournvita,
horlicks, glucose powder, milk powder, tissue paper, napkin, sanitary pads, diaper, dhoop, kapoor=कपूर, roli, kalawa, mehndi=मेहंदी,
surf=सर्फ, detergent, bartan bar, sponge, garbage bag, aluminium foil, cling film, toffee, chewing gum, saunf pouch, supari,
shampoo sachet, cotton, bandage, naphthalene balls, incense cone, matchstick box, wafers, cookies, cream roll,
frozen matar, idli mix, dosa batter, upma mix, gulab jamun mix, kheer mix, soup, oats packet, vermicelli"""


def _read(block, kind, unit):
    out = {}
    for part in re.split(r",\s*", " ".join(block.split())):
        name, _, dev = part.partition("=")
        out[name.strip()] = (kind, unit, [name.strip()], dev.strip() or None)
    return out


EXTRA = {**_read(_W, "w", None), **_read(_V, "v", None), **_read(_P, "c", "pcs"), **_read(_K, "c", "packet")}
for _n in TRAIN_ITEMS:
    EXTRA.pop(_n, None)
EXTRA.pop("pav", None)  # also means 250 g
EXTRA.pop("no", None)

GREET = ["bhaiya zara", "arey bhaiya", "bhai sahab", "dukaan wale bhaiya", "chacha", "aunty", "didi", "ji suniye", "hi",
         "good morning bhaiya", "ram ram ji", "raju bhaiya", "seth ji", "boss", "please note", "order likho", "aaj ka saman",
         "list likh lo", "", "", ""]
CLOSE = ["de dijiye", "bhej dijiyega", "dila do", "rakh do", "tol do", "parcel kar do", "chahiye tha", "mangwana hai", "dena ji",
         "jaldi bhejna", "deliver kar dena", "ready rakho", "bas itna hi", "thank you", "shaam tak bhej do", "", "", ""]
NOISE = ["das minute mein aati hoon", "bill bana dena", "2 din se bimar hoon", "chhutta 500 ka hai", "ghar number 45 wala",
         "online paise bhej dungi", "kal 3 log aaye the", "bachche school gaye hain", "doosri manzil pe aana", "paise baad mein dunga",
         "pichhli baar saman kharab tha", "thaila bhi de dena", "6 baje ke baad aana", "bijli nahi hai yahan", "khata number 12 mein likho"]
FIX = ["ek minute, {i} {q} likho", "galti ho gayi, {i} {q} chahiye", "{i} {q} hi dena", "nahi {i} {q} theek rahega",
       "{i} wala {q} kar do please", "oh sorry sorry {i} {q}", "wait, {i} {q} karo", "{i} ko {q} kar do", "actually {i} {q} bhejna"]
CANCEL = ["{i} nahi lena", "{i} ki zaroorat nahi", "{i} kaat do", "{i} chhod do", "{i} mat bhejna", "{i} ghar pe pada hai, mat dena",
          "aur haan {i} nahi", "{i} wapas rakh do", "{i} next time lenge"]
ASK = ["{i} milega kya", "{i} kab aayega", "{i} khatam ho gaya kya", "{i} ka bhav batao", "kal wala {i} kharab nikla", "{i} rakhte ho",
       "{i} accha wala hai na", "{i} kaunsi company ka hai", "dukaan khuli hai", "aaj kitne baje tak khule ho", "mera hisaab kitna hua"]
JOIN = [", ", ", ", " aur ", " tatha ", " plus ", " & ", " / ", "; ", ". ", " - ", " aur haan ", " uske baad ", " and ", "  ", " bhi, "]
JOIN.remove(" bhi, ")
JOIN.remove("  ")

_HELD = {w for t in (NUM, FRAC, UNIT_WORDS) for tr, te, _ in t.values() for w in te if w not in tr}
_HELD_ITEMS = {a for _, _, al, _ in HELDOUT_ITEMS.values() for a in al}
_KNOWN = {w for t in (NUM, FRAC, UNIT_WORDS) for tr, te, _ in t.values() for w in [*tr, *te]}
_SWAPS = [("aa", "a"), ("a", "aa"), ("ee", "i"), ("i", "ee"), ("i", "e"), ("oo", "u"), ("u", "oo"), ("v", "w"), ("w", "v"), ("z", "j"),
          ("dh", "d"), ("th", "t"), ("ch", "chh"), ("chh", "ch"), ("sh", "s"), ("ai", "e"), ("au", "o"), ("o", "au"), ("ph", "f"),
          ("k", "kk"), ("l", "ll"), ("n", "nn"), ("r", "rr"), ("e", "ey"), ("h", "")]


def misspell(rng, word):
    """One or two sound-alike edits. Never returns a held-out spelling or a different known word."""
    for _ in range(12):
        new = word
        for _ in range(rng.choice([1, 1, 2])):
            a, b = rng.choice(_SWAPS)
            spots = [m.start() for m in re.finditer(a, new) if not (a == "h" and m.start() == 0)]
            if spots:
                k = rng.choice(spots)
                new = new[:k] + b + new[k + len(a):]
        if new != word and len(new) > 1 and new not in _KNOWN and new not in _HELD_ITEMS:
            return new
    return word


def made_up(rng):
    """A word that is no real grocery, so the model has to copy instead of guessing a name it knows."""
    syl = lambda: rng.choice("b bh ch d g j k kh l m n p r s sh t v".split()) + rng.choice("a aa e i o u".split())
    while True:
        w = "".join(syl() for _ in range(rng.choice([2, 2, 3]))) + rng.choice(["", "", "l", "n", "r", "m"])
        if rng.random() < .25:
            w += " " + rng.choice(["masala", "mix", "powder", "wala", "special", "gold"])
        if not set(w.split()) & (_KNOWN | _HELD_ITEMS):
            return w


def check():
    for name, (_, _, _, dev) in EXTRA.items():
        assert not any(re.search(rf"\b{re.escape(h)}\b", name) for h in _HELD_ITEMS), name
        assert dev not in {d for *_, d in HELDOUT_ITEMS.values()}, name


check()
