"""Score saved replies and compare two runs on the same orders.

    python report.py rules base base_fewshot tuned
    python report.py base tuned --errors 15      # show what the last run still gets wrong
"""
import argparse
import json
import math
import pathlib
import random

from schema import score

HERE = pathlib.Path(__file__).parent


def load(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--errors", type=int, default=0)
    a = ap.parse_args()
    gold = {r["id"]: r for n in ("test", "challenge") for r in load(HERE / "data" / f"{n}.jsonl")}
    scores, replies = {}, {}
    for run in a.runs:
        replies[run] = {r["id"]: r["reply"] for r in load(HERE / "results" / f"{run}.jsonl")}
        missing = gold.keys() - replies[run].keys()
        if missing:
            raise SystemExit(f"{run}: {len(missing)} test rows have no reply; rerun it without --limit")
        scores[run] = {i: score(replies[run][i], g["completion"]) for i, g in gold.items()}

    groups = [("All generated tests", [i for i, g in gold.items() if g["slice"] != "hand_written"])]
    for s in ("same_style", "new_phrasing", "new_items", "hand_written"):
        groups.append((s, [i for i, g in gold.items() if g["slice"] == s]))
    for t in sorted({t for g in gold.values() for t in g["tags"]}):
        groups.append((f"tag: {t}", [i for i, g in gold.items() if t in g["tags"]]))

    print("Exact match: every item, quantity and unit in the order is right (%)\n")
    print("| Slice | n | " + " | ".join(a.runs) + " |")
    print("|---|---|" + "---|" * len(a.runs))
    for label, ids in groups:
        cells = [f"{100 * mean([scores[r][i]['exact'] for i in ids]):.1f}" for r in a.runs]
        print(f"| {label} | {len(ids)} | " + " | ".join(cells) + " |")
    ids = groups[0][1]
    for metric in ("valid JSON", "item F1"):
        cells = []
        for r in a.runs:
            s = [scores[r][i] for i in ids]
            tp, fp, fn = (sum(x[k] for x in s) for k in ("tp", "fp", "fn"))
            v = mean([x["valid"] for x in s]) if metric == "valid JSON" else 2 * tp / max(1, 2 * tp + fp + fn)
            cells.append(f"{100 * v:.1f}")
        print(f"| {metric} (generated) | {len(ids)} | " + " | ".join(cells) + " |")

    if len(a.runs) > 1:
        x, y = a.runs[-2:]
        d = [scores[y][i]["exact"] - scores[x][i]["exact"] for i in ids]
        rng = random.Random(0)
        boot = sorted(mean(rng.choices(d, k=len(d))) for _ in range(2000))
        win, loss = d.count(1), d.count(-1)
        n = win + loss
        p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(win, loss) + 1)) / 2 ** n) if n else 1.0
        print(f"\n{y} minus {x}: {100 * mean(d):+.1f} points "
              f"(95% bootstrap interval {100 * boot[50]:+.1f} to {100 * boot[1949]:+.1f}); "
              f"fixed {win}, broke {loss}, exact McNemar p = {p:.2g}")
    run = a.runs[-1]
    for i in [i for i in gold if not scores[run][i]["exact"]][:a.errors]:
        print(f"\n[{i}] {gold[i]['order']!r}\n  want {gold[i]['completion']}\n  got  {replies[run][i][:300]}")


if __name__ == "__main__":
    main()
