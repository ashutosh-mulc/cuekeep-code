"""E032: one clean folder from the raw files of the Kaggle runs. The raw folders are only read, never changed.

    python experiments/E032-prompt-or-opening-replay/collect_kaggle.py <raw folder of a run> [<raw folder> ...]

Writes results/kaggle/ next to this script. For each model: rows (the shards merged, in problem order), failed, tokens,
config and the log as plain text without progress bars. Then run analyze.py on that folder.

It stops with an error if anything is missing or does not fit: a problem that is in neither rows nor failed, a problem
twice, token ids whose number differs from the row, or a run of another version of the script."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = "c7f8e56407d295b20aa48f467dc64149930eb429fec4d987fffc906faeb4d755"     # replay.py as submitted on 2026-12-29


def lines(files):
    for f in files:
        with (gzip.open(f, "rt") if f.suffix == ".gz" else open(f)) as fh:
            yield from (json.loads(x) for x in fh if x.strip())


def readable(log):
    """The text of a Kaggle log. A progress bar rewrites its line, so only the last state of each line is kept."""
    out = []
    for e in json.loads(log):
        for part in e["data"].split("\n"):
            last = part.split("\r")[-1].rstrip()
            if last:
                out.append(f"{e['time']:9.1f} s  {last}")
    return "\n".join(out) + "\n"


def collect(raw, out):
    raw = Path(raw)
    cfg = json.loads((raw / "config.json").read_text())
    name = "glm" if "GLM" in cfg["model"] else "qwen"
    need = lambda ok, msg: None if ok else sys.exit(f"{raw.name}: {msg}")
    need(cfg["sha256"] == SCRIPT, f"another version of the script ({cfg['sha256'][:8]})")
    rows = sorted(lines(sorted(raw.glob("rows_*.jsonl"))), key=lambda r: r["order"])
    done = [r["order"] for r in rows]
    need(len(done) == len(set(done)), "a problem has two rows")
    failed = sorted((f for f in lines(sorted(raw.glob("failed_*.jsonl"))) if f["order"] not in done), key=lambda f: f["order"])
    missing = sorted(set(range(cfg["n_problems"])) - set(done) - {f["order"] for f in failed})
    need(not missing, f"problems without a row or a failure: {missing}")
    tokens = {t["id"]: t["tokens"] for t in lines(sorted(raw.glob("tokens_*.jsonl.gz")))}
    need(set(tokens) == {r["id"] for r in rows}, "token ids and rows are not of the same problems")
    need(all(len(tokens[r["id"]]) == r["T"] for r in rows), "a trace has another length than its row says")
    dump = lambda xs: "".join(json.dumps(x) + "\n" for x in xs)
    (out / f"rows_{name}.jsonl").write_text(dump(rows))
    (out / f"failed_{name}.jsonl").write_text(dump(failed))
    with open(out / f"tokens_{name}.jsonl.gz", "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as g:
        g.write(dump({"id": r["id"], "tokens": tokens[r["id"]]} for r in rows).encode())
    (out / f"config_{name}.json").write_text(json.dumps(cfg, indent=1) + "\n")
    (out / f"log_{name}.txt").write_text(readable((raw / "kaggle_log.json").read_text()))
    print(f"{name}: {len(rows)} rows, {len(failed)} failed, of {cfg['n_problems']} problems")


if __name__ == "__main__":
    target = HERE / "results" / "kaggle"
    target.mkdir(parents=True, exist_ok=True)
    for folder in sys.argv[1:] or sys.exit(__doc__):
        collect(folder, target)
