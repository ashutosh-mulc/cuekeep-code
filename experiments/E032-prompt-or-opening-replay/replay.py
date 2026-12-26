"""E032: what later reasoning inherits from the prompt and from the opening. Self-contained, for a Kaggle T4.

The model first writes its own reasoning trace with the whole image (greedy). The trace is then replayed in single
teacher-forced passes, each with a different part of the image hidden. Every pass reads the same text, so a pass
differs from the unmasked one only by its mask. The measure is the KL divergence from the unmasked pass per step.

Decode step s is query row P-1+s, where P is the prompt length. E is 256 steps. "third" means FastV's kept set (the
image tokens that the last prompt token attends to most in layer 1), and the rest is hidden from layer 2 on.

  arm        prompt rows   steps 0 to E-1   steps E to 2E-1   steps from 2E on
  pp         third         third            third             third            FastV
  wp         whole         third            third             third            prompt whole
  po         third         whole            third             third            opening whole
  ww         whole         whole            third             third            the schedule (sched256)
  late       whole         third            whole             third            a later window of the same length
  rand0/1    whole         whole            random third      random third     the schedule with a random set
  none       whole         whole            no image          no image         hidden in every layer
  null       hides nothing, through the masked kernel (round-off floor)

It uses no file of the project, so it can run as a private Kaggle script. tests/test_e032_replay.py compares each arm
with the project's own masking code on the tiny models."""
import gc
import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

CFG = {
    "model": "Qwen/Qwen3-VL-4B-Thinking", "revision": "1de27d8c51f12e819435303b9e84c4e25ba8401e",
    "dtype": "float16", "device_map": "cuda:0", "shards": 2, "n_problems": 80, "max_new_tokens": 4096,
    "hours": 5.0, "opening": 256, "keep_ratio": 0.333, "k_layer": 2, "bin": 32, "smoke": False,
    "data_revision": "3bc86196678bad115a923d2851c6821dbe235939", "out": "/kaggle/working", "transformers": "5.23.0",
}
GLM = {"model": "zai-org/GLM-4.1V-9B-Thinking", "revision": "3c1471e51dc811b589d4d12b1c1c7c1c941267c2",
       "device_map": "auto", "shards": 1, "n_problems": 40}
RUNS = {                                              # the registered runs, chosen by REPLAY_RUN
    "qwen": {},
    "glm": GLM,
    "smoke": {"smoke": [{"n_problems": 4, "max_new_tokens": 900},
                        {"n_problems": 2, "max_new_tokens": 400, "dtype": "bfloat16"},
                        {**GLM, "n_problems": 1, "max_new_tokens": 700}]},
}
CFG.update(RUNS[os.environ.get("REPLAY_RUN", "qwen")])
CFG.update(json.loads(os.environ.get("REPLAY_CFG", "{}")))
ARMS = ("null", "pp", "wp", "po", "ww", "late", "rand0", "rand1", "none")
WHOLE, THIRD, NOTHING = 0, 1, 2


def row_classes(arm, P, n, E):
    """For each query row: WHOLE image, a THIRD of it, or NOTHING."""
    import torch
    s = torch.arange(n) - (P - 1)
    c = torch.zeros(n, dtype=torch.long)
    if arm == "pp":
        c[:] = THIRD
    elif arm == "wp":
        c[s >= 0] = THIRD
    elif arm == "po":
        c[(s < 0) | (s >= E)] = THIRD
    elif arm in ("ww", "rand0", "rand1"):
        c[s >= E] = THIRD
    elif arm == "late":
        c[((s >= 0) & (s < E)) | (s >= 2 * E)] = THIRD
    elif arm == "none":
        c[s >= E] = NOTHING
    elif arm != "null":
        raise ValueError(arm)
    return c


class Replay:
    """Wraps the model's attention function. With `arm` None the model runs unchanged."""

    def __init__(self, model, k_layer, keep_ratio, chunk=256):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as F
        lm = model.model.language_model
        self.layer = {id(b.self_attn): i for i, b in enumerate(lm.layers)}
        self.model, self.k, self.ratio, self.chunk, self.arm = model, k_layer, keep_ratio, chunk, None
        impl = lm.config._attn_implementation
        if impl != "sdpa":
            raise RuntimeError(f"expected sdpa attention, got {impl}")
        self.base = F["sdpa"]
        F["sdpa"] = self.attend

    def set(self, arm, vs, ve, P, n, E, seed=0):
        import torch
        self.arm, self.vs, self.ve, self.P = arm, vs, ve, P
        self.cls = row_classes(arm, P, n, E)
        self.n_keep = min(ve - vs, max(1, round(self.ratio * (ve - vs))))
        self.keep = None
        if arm.startswith("rand"):
            g = torch.Generator().manual_seed(1000 * seed + int(arm[4:]))
            self.keep = torch.zeros(ve - vs, dtype=torch.bool)
            self.keep[torch.randperm(ve - vs, generator=g)[:self.n_keep]] = True

    def rank(self, module, q, k):
        """FastV's set: the last prompt token's attention over the prompt, softmax per head, averaged over heads."""
        import torch
        q1, k1 = q[0, :, self.P - 1].float(), k[0, :, :self.P].float()
        H, d = q1.shape
        G = k1.shape[0]
        logits = float(getattr(module, "scaling", d ** -0.5)) * torch.einsum("gid,gnd->gin", q1.reshape(G, H // G, d), k1)
        score = torch.softmax(logits.reshape(H, -1), dim=-1).mean(0)[self.vs:self.ve]
        self.keep = torch.zeros(self.ve - self.vs, dtype=torch.bool)
        self.keep[torch.topk(score, self.n_keep).indices.cpu()] = True

    def attend(self, module, q, k, v, attention_mask=None, **kw):
        import torch
        mask = attention_mask
        l = self.layer.get(id(module))
        if l is None or self.arm is None:
            return self.base(module, q, k, v, mask, **kw)
        n, L, dev = q.shape[2], k.shape[2], q.device
        if q.shape[0] != 1 or n != L or n != len(self.cls):
            raise RuntimeError("a replay pass reads one whole sequence at once")
        if l == self.k - 1 and self.keep is None:
            self.rank(module, q, k)
        c = self.cls if l >= self.k else torch.where(self.cls == NOTHING, self.cls, 0)
        rows = torch.nonzero(c).flatten()
        if self.arm == "null":
            a0 = self.P - 1
        elif len(rows) == 0:
            return self.base(module, q, k, v, mask, **kw)
        else:
            a0 = int(rows[0])
        hide = torch.zeros(3, L, dtype=torch.bool)
        if self.keep is not None:
            hide[THIRD, self.vs:self.ve] = ~self.keep
        hide[NOTHING, self.vs:self.ve] = True
        hide, c, pos = hide.to(dev), c.to(dev), torch.arange(L, device=dev)
        out, w = self.base(module, q, k, v, mask, **kw) if a0 > 0 else (None, None)
        parts = []
        for a in range(a0, n, self.chunk):
            b = min(n, a + self.chunk)
            ok = (pos[None] <= pos[a:b, None]) & ~hide[c[a:b]]
            if mask is not None:
                m = mask[0, 0, a:b, :L]
                ok &= m if m.dtype == torch.bool else m == 0
            parts.append(self.base(module, q[:, :, a:b], k, v, ok[None, None], **kw)[0])
        new = torch.cat(parts, dim=1)
        if out is None:
            return new, w
        out = out.clone()
        out[:, a0:] = new
        return out, w

    def hidden(self, kw, P, T):
        import torch
        with torch.no_grad():
            return self.model.model(**kw, use_cache=False).last_hidden_state[0, P - 1:P - 1 + T]


def kl_steps(head, h_ref, h, chunk=512):
    """KL(unmasked, masked) of the next-token distribution at every step."""
    import torch
    out = []
    with torch.no_grad():
        for a in range(0, len(h), chunk):
            r = torch.log_softmax(head(h_ref[a:a + chunk]).float(), -1)
            m = torch.log_softmax(head(h[a:a + chunk]).float(), -1)
            out.append((r.exp() * (r - m)).sum(-1).clamp_min(0).double().cpu())
    return torch.cat(out)


def replay_inputs(inputs, ids):
    """The prompt and the trace without its last token. Other per-token inputs are extended for text tokens."""
    import torch
    P, extra = inputs["input_ids"].shape[1], len(ids) - 1
    kw = {}
    for name, t in inputs.items():
        if name == "input_ids":
            kw[name] = torch.cat([t, t.new_tensor([ids[:-1]])], 1)
        elif torch.is_tensor(t) and t.shape == (1, P):
            kw[name] = torch.cat([t, t.new_full((1, extra), 1 if name == "attention_mask" else 0)], 1)
        else:
            kw[name] = t
    return kw


def measure(kl, end, E, bin_):
    """Mean KL over thinking steps, by segment and in bins."""
    mean = lambda a, b: float(kl[a:min(b, end)].mean()) if a < end else None
    edges = [(0, 64), (64, E), (E, 2 * E), (2 * E, 4 * E), (4 * E, 10 ** 9)]
    return {"from_E": mean(E, end), "from_2E": mean(2 * E, end),
            "seg": {f"{a}-{b if b < 10 ** 9 else 'end'}": mean(a, b) for a, b in edges},
            "bins": [float(f"{kl[a:min(a + bin_, end)].mean():.4g}") for a in range(0, end, bin_)]}


def replay_trace(rep, inputs, ids, image_id, close_id, cfg, seed):
    """Every arm on one trace. Returns the row to store."""
    import torch
    where = torch.where(inputs["input_ids"][0] == image_id)[0]
    vs, ve = int(where[0]), int(where[-1]) + 1
    if ve - vs != len(where):
        raise RuntimeError("the image tokens are not one block")
    P, T, E = inputs["input_ids"].shape[1], len(ids), cfg["opening"]
    end = ids.index(close_id) if close_id in ids else T
    kw, head = replay_inputs(inputs, ids), rep.model.lm_head
    rep.arm = None
    h_ref = rep.hidden(kw, P, T)
    if not bool(torch.isfinite(h_ref).all()):
        raise RuntimeError("the unmasked pass has values that are not finite")
    tgt = torch.tensor(ids, device=h_ref.device)
    with torch.no_grad():
        agree = sum(int((head(h_ref[a:a + 512]).argmax(-1) == tgt[a:a + 512]).sum()) for a in range(0, T, 512)) / T
    row = {"T": T, "P": P, "n_vis": ve - vs, "think_end": end, "closed": close_id in ids, "agree": agree, "arms": {}}
    for arm in ARMS:
        rep.set(arm, vs, ve, P, P + T - 1, E, seed)
        kl = kl_steps(head, h_ref, rep.hidden(kw, P, T))
        if not bool(torch.isfinite(kl).all()):
            raise RuntimeError(f"{arm}: KL is not finite")
        row["arms"][arm] = measure(kl, end, E, cfg["bin"])
        row["n_keep"] = rep.n_keep
    rep.arm = None
    return row


def dev_problems(ds, n):
    """The first n problems of the project's development split, Vision Dominant version."""
    pidx, ver = [str(p) for p in ds["problem_index"]], list(ds["problem_version"])
    row_of = {p: i for i, (p, v) in enumerate(zip(pidx, ver)) if v == "Vision Dominant"}
    problems = sorted(set(pidx), key=lambda s: (int(s) if s.isdigit() else float("inf"), s))
    order = list(range(len(problems)))
    random.Random(20261112).shuffle(order)
    return [row_of[problems[i]] for i in order[:150][:n]]


def script_hash():
    """SHA-256 of the script from its docstring on. The one line put above it on Kaggle, which picks the run, is left
    out, so the hash is the one of the file in the repository."""
    import hashlib
    src = Path(__file__).read_bytes()
    return hashlib.sha256(src[src.index(b'"""E032'):]).hexdigest()


def worker(cfg, shard, shards):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor
    out = Path(cfg["out"])
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(cfg["model"], revision=cfg["revision"], device_map=cfg["device_map"],
                                                        dtype=getattr(torch, cfg["dtype"]), attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(cfg["model"], revision=cfg["revision"])
    ds = load_dataset("AI4Math/MathVerse", "testmini", split="testmini", revision=cfg["data_revision"])
    rep = Replay(model, cfg["k_layer"], cfg["keep_ratio"])
    close_id = proc.tokenizer.convert_tokens_to_ids("</think>")
    todo = list(enumerate(dev_problems(ds, cfg["n_problems"])))[shard::shards]
    tag = f"{cfg['model'].split('/')[-1]}_{cfg['dtype']}_{shard}"
    print(f"[{tag}] loaded in {time.time() - t0:.0f} s, close id {close_id}, {len(todo)} problems", flush=True)
    rows_file, bad = out / f"rows_{tag}.jsonl", 0
    done = {json.loads(x)["order"] for x in open(rows_file)} if rows_file.exists() else set()
    for j, i in todo:
        if j in done:
            continue
        if time.time() - t0 > cfg["hours"] * 3600:
            print(f"[{tag}] time limit, stopping before problem {j}", flush=True)
            break
        error = None
        try:
            one_problem(cfg, tag, j, ds[i], model, proc, rep, close_id)
        except Exception as e:                        # one bad problem must not cost the others. It is reported
            error = f"{type(e).__name__}: {str(e)[:300]}"
        if error:                                     # outside the except block, which still holds the GPU tensors
            bad += 1
            print(f"[{tag}] FAILED {j}: {error}", flush=True)
            with open(out / f"failed_{tag}.jsonl", "a") as f:
                f.write(json.dumps({"order": j, "error": error}) + "\n")
            rep.arm = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    print(f"[{tag}] finished, {bad} problems failed", flush=True)


def one_problem(cfg, tag, j, r, model, proc, rep, close_id):
    """Write the trace of one problem, replay it under every arm and store the row."""
    import torch
    out = Path(cfg["out"])
    msg = [{"role": "user", "content": [{"type": "image", "image": r["image"].convert("RGB")},
                                        {"type": "text", "text": r["query_cot"]}]}]
    inputs = proc.apply_chat_template(msg, tokenize=True, add_generation_prompt=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    t1 = time.time()
    rep.arm = None
    with torch.no_grad():
        g = model.generate(**inputs, do_sample=False, max_new_tokens=cfg["max_new_tokens"])
    ids = g[0, inputs["input_ids"].shape[1]:].tolist()
    t2 = time.time()
    row = {"id": f"mathverse-{r['sample_index']}", "order": j,
           **replay_trace(rep, inputs, ids, model.config.image_token_id, close_id, cfg, j)}
    row.update(gen_s=round(t2 - t1, 1), replay_s=round(time.time() - t2, 1), capped=len(ids) >= cfg["max_new_tokens"])
    with gzip.open(out / f"tokens_{tag}.jsonl.gz", "at") as f:
        f.write(json.dumps({"id": row["id"], "tokens": ids}) + "\n")
    with open(out / f"rows_{tag}.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    a = row["arms"]
    print(f"[{tag}] {j} {row['id']} T {row['T']} vis {row['n_vis']} agree {row['agree']:.4f} gen {len(ids) / (t2 - t1):.1f} tok/s "
          f"replay {row['replay_s']} s, KL from E: " + " ".join(f"{k} {v['from_E']:.4f}" for k, v in a.items() if v["from_E"] is not None)
          + f" peak {max(torch.cuda.max_memory_allocated(d) for d in range(torch.cuda.device_count())) / 1e9 if torch.cuda.is_available() else 0:.1f} GB", flush=True)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "worker":
        cfg = json.loads(os.environ["REPLAY_WORKER"])
        return worker(cfg, int(sys.argv[2]), int(sys.argv[3]))
    print("script sha256", script_hash(), flush=True)
    if CFG["transformers"]:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"transformers=={CFG['transformers']}"], check=True)
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi", "-L"])
    subprocess.run([sys.executable, "-c", "import torch, transformers, sys; print(sys.version.split()[0], torch.__version__, transformers.__version__)"])
    Path(CFG["out"]).mkdir(parents=True, exist_ok=True)
    Path(CFG["out"], "config.json").write_text(json.dumps({**CFG, "sha256": script_hash()}, indent=1))
    runs = CFG["smoke"] or [{}]                       # a smoke run is a list of settings, one after the other
    failed = 0
    for change in runs:
        cfg = {**CFG, **change}
        print("settings", json.dumps(cfg), flush=True)
        ps = []
        for s in range(cfg["shards"]):
            env = {**os.environ, "REPLAY_WORKER": json.dumps(cfg), "TOKENIZERS_PARALLELISM": "false"}
            if cfg["shards"] > 1:
                env["CUDA_VISIBLE_DEVICES"] = str(s)
            ps.append(subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "worker", str(s), str(cfg["shards"])], env=env))
        failed += sum(p.wait() != 0 for p in ps)
    print("workers that failed:", failed, flush=True)
    if failed and not CFG["smoke"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
