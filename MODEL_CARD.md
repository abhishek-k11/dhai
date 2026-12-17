---
language: [hi, en]
base_model: Qwen/Qwen3.5-2B
library_name: peft
pipeline_tag: text-generation
tags: [hinglish, hindi, information-extraction, lora, adaption, autoscientist]
license: apache-2.0
---

# Dhai: Hinglish kirana orders to JSON

A LoRA fine-tune of Qwen3.5-2B that reads a Hinglish or Hindi grocery order and returns items, quantities and units as JSON. Built for the Adaptive Intelligence Challenge by Adaption, hosted on HackCulture.

```
bhaiya dhai kilo aata aur paune do litre doodh bhej dijiye
→ {"items":[{"item":"atta","qty":2.5,"unit":"kg"},{"item":"doodh","qty":1.75,"unit":"l"}],"needs_clarification":false}
```

Code, data and tests: https://github.com/abhishek-k11/dhai

## Results

| Orders fully correct (%) | n | rules | base | base_fewshot | v1 | **v2** |
|---|---|---|---|---|---|---|
| All generated tests | 600 | 34.2 | 4.3 | 9.2 | 47.2 | **64.0** |
| same_style | 200 | 90.5 | 4.0 | 9.5 | 93.5 | **100.0** |
| new_phrasing | 200 | 7.0 | 4.0 | 9.5 | 35.0 | **53.0** |
| new_items | 200 | 5.0 | 5.0 | 8.5 | 13.0 | **39.0** |
| hand_written | 40 | 57.5 | 17.5 | 25.0 | 65.0 | **87.5** |
| item F1 (generated) | 600 | 48.4 | 12.1 | 27.1 | 57.8 | **77.9** |

The first three test sets hold 200 generated orders each: familiar wording, new wording and spellings, and groceries never seen in training. The 40 hand-written orders did not come from the generator.

The score is exact match: one wrong item, quantity or unit fails the whole order. `base` is the untrained Qwen3.5-2B, and `base_fewshot` is the same model given four worked examples. `v1` is our first fine-tune and `v2` is this model. `rules` is a keyword parser that knows the version 1 training vocabulary.

On the 600 generated orders, v2 gets 64.0% fully right against 4.3% for the untrained model. It beats v1 by 16.8 points (95% bootstrap interval +13.3 to +20.3; 116 orders fixed, 15 broken, exact McNemar p = 1.6e-20).

What it still gets wrong: unusual spellings of number words ("dhayi", "doh", "aek"), and groceries it has never seen, where it is right only 39% of the time.

## Use

```
pip install torch torchvision pillow transformers peft accelerate
```

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer

BASE, ADAPTER = "Qwen/Qwen3.5-2B", "not-abhii/adaption_kirana_order_to_json"
PROMPT = """Convert the kirana (grocery) order into JSON. Reply with JSON only.
Schema: {"items":[{"item":string,"qty":number|null,"unit":string|null}],"needs_clarification":boolean}
Units: kg, g, l, ml, pcs, packet, dozen, inr. Use inr when the customer gives an amount of money instead of a quantity.
If an item has no quantity, set qty and unit to null and needs_clarification to true.
Apply corrections and cancellations, and leave out anything that is not being ordered. Write item names in Roman script.

Order: """

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(BASE, dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, ADAPTER).merge_and_unload().eval()

order = "bhaiya dhai kilo aata aur paune do litre doodh"
msgs = [{"role": "user", "content": PROMPT + order}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
enc = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**enc, max_new_tokens=320, do_sample=False)
print(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True))
```

**Use `AutoModelForImageTextToText`, not `AutoModelForCausalLM`.** The adapter was trained on the image-and-text class, whose layer names differ. With `AutoModelForCausalLM`, PEFT only prints a warning, skips every trained weight, and you get the untrained model.

Keep the prompt exactly as shown; the model was trained with it.

## Training

- **Data:** 9,000 generated orders. Labels come from the generator, not from a model. 6,000 of them use about 230 extra groceries, invented product names, misspellings and more ways of greeting, correcting and cancelling. None of the ten groceries in the `new_items` test appear in training, and an automatic test checks that.
- **Why there are two versions:** version 1 (37 groceries, one style of wording) scored well on familiar wording and poorly on new groceries. We widened the training data after seeing those scores. The test orders did not change, but version 2 was designed with version 1's weak categories in mind, so treat its gain on them as slightly optimistic.
- **Adaptive Data:** we rephrased 1,000 orders and did not train on the result. Among the rows we read, quantities had changed: "sava sau gm" (125 g) became 150 g, and "paun kg" (0.75 kg) became 1 kg. Adaption's own quality score fell from 7.0 to 5.2. Both versions were trained on the original text.
- **Visualize:** a count of quantity words in a 1,000-order sample showed *paune* (5.9%) and *sadhe* (6.3%) were the rarest, so we added training orders that use them more.
- **AutoScientist:** supervised, LoRA rank 16, alpha 32, 6 epochs, learning rate 2e-4, no added filler data, 8,596 rows used. In its own comparison on held-out orders, the trained model won 92%.

## Limits

- The training data is synthetic. Real customers will write things it has not seen.
- The 40 hand-written orders are a small sample. They also prompted one change to the generator (bare counts such as "5 nimbu"), so they are not fully independent.
- Two of the 600 generated test orders end an item with "do chahiye", which can also mean "want two". Their labels treat it as no quantity given.
- Only text was tested, not speech. Regional words and other languages are not covered.
- Show the parsed order to the customer before billing or packing.

## AI assistance

This project was built with Claude (Anthropic). Claude wrote the code, the data generator, the hand-written test orders and the first draft of this page, and ran the training and evaluation steps under my direction.
