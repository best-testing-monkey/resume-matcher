"""usage: harness.py <1.7b|4b> <out.jsonl> resume... -- same numbers as --mode criteria, prefix reused."""
import copy, glob, json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "/home/ubuntu/resume-matcher")
import job_matcher as jm

backend, out, resumes = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
jobs = sorted(glob.glob(os.environ.get("JOBS", "jobs/*.md")))
if backend == "4b":
    gguf = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/*Q4_K_M.gguf"))[0]
    m = jm.LlamaMatcher(gguf)
else:
    m = jm.Matcher(model_id=jm.CPU_MODEL_ID)

def prompts(r, j):
    return [m._build_prompt(r, j, f"Is it true that {c}? Answer yes or no.") for c in jm.CRITERIA]

def common(lists):
    n = 0
    while all(len(x) > n + 1 for x in lists) and len({x[n] for x in lists}) == 1:
        n += 1
    return n

@torch.no_grad()
def score(r, j):
    res = {}
    if backend == "4b":
        import numpy as np
        toks = [m.llm.tokenize(p.encode(), add_bos=True, special=True) for p in prompts(r, j)]
        yn = [m.llm.tokenize(o.encode(), add_bos=False) for o in ("yes", "no")]
        assert all(len(t) == 1 for t in yn)
        n = common(toks)
        m.llm.reset(); m.llm.eval(toks[0][:n])
        for c, t in zip(jm.CRITERIA, toks):
            m.llm.n_tokens = n
            m.llm.eval(t[n:])
            row = np.asarray(m.llm.scores[m.llm.n_tokens - 1], dtype=np.float64)
            res[c] = float(torch.softmax(torch.tensor([row[yn[0][0]], row[yn[1][0]]]), 0)[0])
    else:
        toks = [m.tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts(r, j)]
        yn = [m.tokenizer.encode(o, add_special_tokens=False) for o in ("yes", "no")]
        assert all(len(t) == 1 for t in yn)
        n = common(toks)
        base = m.model(torch.tensor([toks[0][:n]]), use_cache=True, logits_to_keep=1).past_key_values
        for c, t in zip(jm.CRITERIA, toks):
            logits = m.model(torch.tensor([t[n:]]), past_key_values=copy.deepcopy(base), logits_to_keep=1).logits[0, -1]
            res[c] = torch.softmax(logits[[yn[0][0], yn[1][0]]].float(), 0)[0].item()
    return jm._combine_criteria(res)

done = set()
if out.exists():
    done = {(r["resume_file"], r["job_file"]) for r in map(json.loads, out.read_text().splitlines())}
with out.open("a") as f:
    for j in jobs:
        for r in resumes:
            if (r, j) in done:
                continue
            t = time.time()
            res = score(Path(r).read_text(), Path(j).read_text())
            f.write(json.dumps({"resume_file": r, "job_file": j, "probs": res["probs"],
                "top": max(res["probs"], key=res["probs"].get), "criteria": res["criteria"]}) + "\n")
            f.flush()
            print(f"{time.time()-t:.0f}s {r} {j}", flush=True)
