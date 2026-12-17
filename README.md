# Dhai

**Dhai** (ढाई, "two and a half") fine-tunes a 2B model to turn messy Hinglish and Hindi kirana orders into JSON.

```
bhaiya dhai kilo aata aur paune do litre doodh bhej dijiye
→ {"items":[{"item":"atta","qty":2.5,"unit":"kg"},{"item":"doodh","qty":1.75,"unit":"l"}],"needs_clarification":false}
```

Indian shop orders use number words with no one-word English equivalent: *sava* (+¼), *dedh* (1½), *dhai* (2½), *sadhe* (+½), *paune* (−¼). They combine with *paav* (250 g) and *sau* (100), so "paune do sau gram" is 175 g. Orders also get corrected halfway through, and "chini do" means "give sugar", not "two sugars".

- **Model:** https://huggingface.co/not-abhii/adaption_kirana_order_to_json (loading code, training settings and limits)
- **Benchmark run:** https://www.kaggle.com/code/abhish1412/dhai-benchmark-compare (every model's raw replies are in its output)
- **Demo:** https://www.kaggle.com/code/abhish1412/dhai-quickstart
- **Dataset:** https://huggingface.co/datasets/not-abhii/dhai-hinglish-kirana-orders

## What it does

Real replies from the released model, shortened to be easy to read:

| Customer's message | Dhai's answer | |
|---|---|---|
| bhaiya dhai kilo aata aur paune do litre doodh | atta 2.5 kg, doodh 1.75 l | ✅ |
| chini do kilo, doodh paune do litre, aur ande rehne do | chini 2 kg, doodh 1.75 l (eggs cancelled) | ✅ |
| सवा किलो आटा और 6 अंडे | atta 1.25 kg, anda 6 pcs | ✅ |
| bhaiya bread do | bread, no quantity, flagged to check with the customer | ✅ |
| namaskar ji dhayi ltr sarso tel saath mein jaggery do | sarson ka tel **1.5 l** (should be 2.5 l), gud with no quantity | ❌ |
| oye chhotu pachaas rupay ka gud ghar pe pahucha dena | "pachaas" for **₹60** (should be gud for ₹50) | ❌ |

The first four are from the demo. The last two are from the benchmark and show its main weakness: number words spelled in a way it has not seen.

## Results

| Orders fully correct (%) | n | rules | base | base_fewshot | v1 | **v2** |
|---|---|---|---|---|---|---|
| All generated tests | 600 | 34.2 | 4.3 | 9.2 | 47.2 | **64.0** |
| same_style | 200 | 90.5 | 4.0 | 9.5 | 93.5 | **100.0** |
| new_phrasing | 200 | 7.0 | 4.0 | 9.5 | 35.0 | **53.0** |
| new_items | 200 | 5.0 | 5.0 | 8.5 | 13.0 | **39.0** |
| hand_written | 40 | 57.5 | 17.5 | 25.0 | 65.0 | **87.5** |
| item F1 (generated) | 600 | 48.4 | 12.1 | 27.1 | 57.8 | **77.9** |

`base` is the untrained Qwen3.5-2B, `base_fewshot` is the same model given four worked examples, `v1` is our first fine-tune and `v2` is the released model. `rules` is a keyword parser.

On the 600 generated orders, v2 gets 64.0% fully right against 4.3% for the untrained model. It beats v1 by 16.8 points (95% bootstrap interval +13.3 to +20.3; 116 orders fixed, 15 broken, exact McNemar p = 1.6e-20).

## Files

| File | What it does |
|---|---|
| `generate.py`, `lexicon.py`, `wide.py` | Build 9,000 training and 600 test orders. Labels come from code, not from a model |
| `challenge.py` | 40 hand-written orders |
| `schema.py` | Prompt, output format and scoring |
| `rules_baseline.py` | Keyword parser, to show whether a model is needed |
| `adaption_train.py` | Prepares the training file; can also run the Adaption steps through its API |
| `run_model.py`, `report.py`, `evaluate.ipynb` | Run and compare models |
| `test_dhai.py` | Tests, including a second parser checked against the labels, and a check that held-out groceries never reach training |
| `data/` | Test orders, hand-written orders and the 9,000 training orders (`train.parquet`) |

## Reproduce

Rebuild the data and check it. This needs no GPU and no packages:

```
python generate.py && python challenge.py && python -m unittest test_dhai
```

Run the models again: open `evaluate.ipynb` on a free Colab or Kaggle GPU.

Train: upload `data/train.parquet` to Adaption and process it as an instruction dataset. Then train Qwen3.5-2B in AutoScientist on the **original** prompt and completion columns. Settings: supervised, LoRA rank 16, alpha 32, 6 epochs, learning rate 2e-4, no added filler data, 8,596 rows used.

## Test sets

- **same_style** (200): new orders written the way training orders are.
- **new_phrasing** (200): spellings, greetings, joining words and correction phrases that are mostly absent from training.
- **new_items** (200): groceries that never appear in training.
- **hand_written** (40): not made by the generator.

An order counts as correct only if every item, quantity and unit is right. Equal amounts match (0.5 kg and 500 g), and common English names are accepted.

## Licence

Code, data and adapter: Apache 2.0, the same as the base model.
