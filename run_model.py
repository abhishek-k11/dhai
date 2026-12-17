"""Run a model over the test files on a GPU. Use the same command for the base and tuned model.

    python run_model.py --model Qwen/Qwen3.5-2B --name base
    python run_model.py --model Qwen/Qwen3.5-2B --name base_fewshot --shots 4
    python run_model.py --model Qwen/Qwen3.5-2B --adapter ./checkpoint --name tuned
"""
import argparse
import json
import pathlib

HERE = pathlib.Path(__file__).parent


def read(name):
    with (HERE / "data" / f"{name}.jsonl").open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pick_shots(n):
    """Fixed examples from the training set, one for each hard case, skipping the deliberately messy "wide" rows."""
    rows, shots = [r for r in read("train") if "wide" not in r["tags"]], []
    for tag in ["fraction", "correction", "missing_qty", "money", "cancel", "no_order"][:n]:
        shots.append(next(r for r in rows if tag in r["tags"] and r not in shots))
    return shots


def load_adapter(model, adapter):
    """Load a LoRA adapter and merge it, whichever Qwen class it was trained on.

    AutoScientist trains the image-and-text class, whose layers are called
    `model.language_model.layers.N`. The text-only class calls them `model.layers.N`.
    PeftModel.from_pretrained only warns about that and leaves the base model unchanged,
    so names are matched from `layers.N` onwards and any leftover is an error.
    """
    from peft import PeftConfig, get_peft_model, get_peft_model_state_dict, load_peft_weights, set_peft_model_state_dict

    def tail(key):
        return key[key.index("layers."):]

    config = PeftConfig.from_pretrained(adapter)
    config.inference_mode = False
    model = get_peft_model(model, config)
    slots = {tail(k): k for k in get_peft_model_state_dict(model)}
    saved = {tail(k): v for k, v in load_peft_weights(adapter, device="cpu").items()}
    if slots.keys() != saved.keys():
        raise SystemExit(f"Adapter does not fit this model: {len(slots)} slots, {len(saved)} saved tensors, "
                         f"e.g. {sorted(slots.keys() ^ saved.keys())[:4]}")
    set_peft_model_state_dict(model, {slots[k]: v for k, v in saved.items()})
    moved = sum(float(v.abs().sum()) > 0 for k, v in get_peft_model_state_dict(model).items() if "lora_B" in k)
    if not moved:
        raise SystemExit("Adapter loaded, but every lora_B weight is still zero.")
    print(f"adapter loaded: {len(saved)} tensors, {moved} trained layers", flush=True)
    return model.merge_and_unload()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", help="folder holding adapter_config.json")
    ap.add_argument("--name", required=True)
    ap.add_argument("--shots", type=int, default=0, choices=range(7))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype="auto", device_map="auto")
    if a.adapter:
        model = load_adapter(model, a.adapter)
    model.eval()

    prefix = []
    for s in pick_shots(a.shots):
        prefix += [{"role": "user", "content": s["prompt"]}, {"role": "assistant", "content": s["completion"]}]
    rows = (read("test") + read("challenge"))[:a.limit]
    out = HERE / "results" / f"{a.name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for i in range(0, len(rows), a.batch):
            part = rows[i:i + a.batch]
            texts = [tok.apply_chat_template(prefix + [{"role": "user", "content": r["prompt"]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for r in part]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=320, do_sample=False, pad_token_id=tok.pad_token_id)
            for r, g in zip(part, gen[:, enc["input_ids"].shape[1]:]):
                reply = tok.decode(g, skip_special_tokens=True)
                f.write(json.dumps({"id": r["id"], "reply": reply}, ensure_ascii=False) + "\n")
            print(f"{min(i + a.batch, len(rows))}/{len(rows)}", flush=True)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
