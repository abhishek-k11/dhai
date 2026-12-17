"""Adaption steps. Needs `pip install adaption` and ADAPTION_API_KEY in the environment.

    python adaption_train.py models                     # models your account can train
    python adaption_train.py adapt --estimate           # credit quote, starts nothing
    python adaption_train.py adapt                      # Adaptive Data rephrases a sample of orders
    python adaption_train.py merge                      # keep only rephrased rows whose label still holds
    python adaption_train.py train                      # AutoScientist fine-tune
    python adaption_train.py download RUN_ID
"""
import argparse
import json
import os
import pathlib
import time

from rules_baseline import tokens
from schema import build_prompt

HERE = pathlib.Path(__file__).parent
DATA = HERE / "data"


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def client():
    from adaption import Adaption
    if not os.environ.get("ADAPTION_API_KEY"):
        raise SystemExit("Set ADAPTION_API_KEY first (Adaption > Settings > API keys).")
    return Adaption()


def wait_rows(c, dataset_id):
    for _ in range(300):
        s = c.datasets.get_status(dataset_id)
        if s.status == "failed":
            raise SystemExit(f"Dataset failed: {s.error_data}")
        if s.row_count is not None:
            return
        time.sleep(2)
    raise SystemExit(f"Dataset {dataset_id} is still being ingested; check it in the dashboard.")


def adapt_sample(n):
    """Corrections and cancellations are left out: a rephrase can drop one without trace."""
    skip = {"correction", "cancel", "no_order"}
    return [r for r in read(DATA / "train.jsonl") if not skip & set(r["tags"])][:n]


def adapt(a):
    c, src = client(), DATA / "adapt_input.jsonl"
    write(src, [{"order": r["order"], "completion": r["completion"]} for r in adapt_sample(a.rows)])
    ds = c.datasets.upload_file(src, name="dhai-orders-sample").dataset_id
    wait_rows(c, ds)
    args = dict(column_mapping={"prompt": "order", "completion": "completion"},
                recipe_specification={"recipes": {"prompt_rephrase": True, "reasoning_traces": False}},
                brand_controls={"length": "minimal", "blueprint":
                                "Each prompt is a Hinglish grocery order. Keep every item, number word, unit and "
                                "their order exactly. Completions are JSON only; never change their values."})
    quote = c.datasets.adapt(ds, estimate=True, **args)
    print(f"dataset {ds}: about {quote.estimated_credits_consumed} credits, {quote.estimated_minutes} min")
    if a.estimate:
        return
    if input("Spend these credits? [y/N] ").strip().lower() != "y":
        return
    c.datasets.adapt(ds, **args)
    c.datasets.wait_for_completion(ds)
    c.datasets.download(ds, file_format="jsonl").write_to_file(DATA / "adapted_raw.jsonl")
    print("saved data/adapted_raw.jsonl")


def meaning(order):
    return [t for t in tokens(order) if t[0] != "break"]


def keep_safe(sources, adapted):
    """Use the platform's new wording but always our own label.

    A row is kept only if the items, numbers and units read the same, in the same order.
    """
    by_order = {r["order"]: r for r in sources}
    kept, seen, unmatched = [], set(by_order), 0
    for row in adapted:
        src = by_order.get(row.get("order") or row.get("original_prompt") or row.get("prompt"))
        new = (row.get("enhanced_prompt") or "").strip()
        if src is None:
            unmatched += 1
            continue
        if not new or new in seen or meaning(new) != meaning(src["order"]):
            continue
        seen.add(new)
        kept.append({"order": new, "prompt": build_prompt(new), "completion": src["completion"]})
    return kept, unmatched


def merge(a):
    raw = DATA / "adapted_raw.jsonl"
    rows = [{k: r[k] for k in ("prompt", "completion")} for r in read(DATA / "train.jsonl")]
    if raw.exists():
        adapted = read(raw)
        kept, unmatched = keep_safe(adapt_sample(10 ** 9), adapted)
        if adapted and unmatched == len(adapted):
            raise SystemExit(f"No source rows matched. Columns in the download: {sorted(adapted[0])}")
        banned = {r["order"] for n in ("test", "challenge") for r in read(DATA / f"{n}.jsonl")}
        kept = [k for k in kept if k["order"] not in banned]
        print(f"kept {len(kept)} of {len(adapted)} adapted rows")
        rows += [{k: r[k] for k in ("prompt", "completion")} for r in kept]
    else:
        print("no adapted_raw.jsonl; using generated rows only")
    write(DATA / "train_final.jsonl", rows)
    print(f"wrote data/train_final.jsonl with {len(rows)} rows")


def train(a):
    c, src = client(), DATA / "train_final.jsonl"
    if not src.exists():
        raise SystemExit("Run `python adaption_train.py merge` first.")
    cols = {"prompt": "prompt", "completion": "completion"}
    ds = c.datasets.upload_file(src, name="dhai-train", processing_mode="raw", column_mapping=cols).dataset_id
    wait_rows(c, ds)
    print(f"dataset {ds} is ready. Check the training price and your balance in the Adaption dashboard.")
    if input(f"Start training {a.model}, up to {a.iterations} iteration(s)? [y/N] ").strip().lower() != "y":
        return
    run = c.autoscientist.create(dataset_id=ds, model=a.model, training_method="instruction", data_format="chat",
                                 column_mapping=cols, max_iterations=a.iterations)
    print(f"run id: {run.id}  (write this down; the run continues if you close this window)")
    run = c.autoscientist.wait_for_completion(run.id)
    print(run.to_json())
    if run.status == "succeeded":
        fetch(c, run.id)


def fetch(c, run_id):
    run = c.autoscientist.get(run_id)
    if not run.download_available:
        raise SystemExit(f"Nothing to download yet: status {run.status}, error {run.error}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "autoscientist_run.json").write_text(run.to_json(), encoding="utf-8")
    with c.autoscientist.with_streaming_response.download(run_id) as r:
        r.stream_to_file(HERE / "best-checkpoint.tgz")
    print("saved best-checkpoint.tgz and results/autoscientist_run.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("models")
    p = sub.add_parser("adapt")
    p.add_argument("--rows", type=int, default=1000)
    p.add_argument("--estimate", action="store_true")
    sub.add_parser("merge")
    p = sub.add_parser("train")
    p.add_argument("--model", default="Qwen/Qwen3.5-2B")
    p.add_argument("--iterations", type=int, default=1)
    p = sub.add_parser("download")
    p.add_argument("run_id")
    a = ap.parse_args()
    if a.cmd == "models":
        for m in client().autoscientist.list_models().models:
            print(m.id, m.api_model_size, m.methods, m.training_types)
    elif a.cmd == "download":
        fetch(client(), a.run_id)
    else:
        {"adapt": adapt, "merge": merge, "train": train}[a.cmd](a)


if __name__ == "__main__":
    main()
