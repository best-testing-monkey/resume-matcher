"""Same numbers as --mode classify/category on 1.7B, with the prompt read once per pair."""
import copy, json, shutil, sys, time
from pathlib import Path
import torch
R = Path("/home/ubuntu/resume-matcher"); H = Path(__file__).parent
sys.path.insert(0, str(R))
import job_matcher as jm

m = jm.Matcher(model_id=jm.CPU_MODEL_ID)

@torch.no_grad()
def fast(prompt, options):
    ids = m.tokenizer(prompt, add_special_tokens=False)["input_ids"]
    base = m.model(torch.tensor([ids[:-1]]), use_cache=True, logits_to_keep=1).past_key_values
    out = []
    for o in options:
        oid = m.tokenizer.encode(o, add_special_tokens=False)
        logits = m.model(torch.tensor([[ids[-1]] + oid[:-1]]), past_key_values=copy.deepcopy(base)).logits[0]
        lp = torch.log_softmax(logits, dim=-1)
        out.append(lp[range(len(oid)), oid].mean().item())
    return out

slow = m._option_logprobs
def read(p): return (R / p).read_text(encoding="utf-8")
jobs = sorted(str(p.relative_to(R)) for p in (R / "jobs").glob("*.md"))
resumes = sorted(str(p.relative_to(R)) for p in (R / "resumes").glob("*.md"))

r, j = read("resumes/cv_250.md"), read(jobs[0])
for name, fn in (("classify", m.score), ("category", m.score_category)):
    res = {}
    for label, impl in (("unmodified", slow), ("fast", fast)):
        m._option_logprobs = impl
        t = time.time(); res[label] = fn(r, j)
        print(name, label, f"{time.time()-t:.0f}s", {k: round(v, 4) for k, v in res[label].items()}, flush=True)
    assert max(abs(res["fast"][k] - res["unmodified"][k]) for k in res["fast"]) < 0.01, "mismatch"

m._option_logprobs = fast
for mode, fn in (("classify", m.score), ("category", m.score_category)):
    out = H / f"results_{mode}.jsonl"
    done = set()
    if out.exists():
        done = {(x["resume_file"], x["job_file"]) for x in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as f:
        for job in jobs:
            for res_path in resumes:
                if (res_path, job) in done:
                    continue
                t = time.time()
                probs = fn(read(res_path), read(job))
                f.write(json.dumps({"resume_file": res_path, "job_file": job, "probs": probs,
                                    "top": max(probs, key=probs.get)}) + "\n")
                f.flush()
                print(f"{time.strftime('%T')} {time.time()-t:.0f}s {mode} {res_path} {job}", flush=True)
    shutil.copy(out, R / out.name)
    print(mode, "complete", flush=True)
