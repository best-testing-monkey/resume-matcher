import glob, json, os, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, "/home/ubuntu/resume-matcher")
import job_matcher as jm
H = Path(__file__).parent
R = Path("/home/ubuntu/resume-matcher")
G = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/*/*Q8_0.gguf"))[0]
m = jm.LlamaMatcher(G, tokenizer_id="Qwen/Qwen3.5-0.8B")
jobs = sorted((R / "jobs").glob("*.md"))
qa = [j for j in jobs if "test" in j.name]
long = [R / "resumes" / n for n in ("cv_tim_jansen_compact.md", "cv_1000.md")]
var = [H / n for n in ("no_tools.md", "junior.md", "no_dutch.md")]
rest = [p for p in sorted((R / "resumes").glob("*.md")) if p not in long]
yes, no = (m.llm.tokenize(o.encode(), add_bos=False) for o in ("yes", "no"))
assert len(yes) == 1 and len(no) == 1
head = m.llm.tokenize(m._build_prompt("a", "b").encode(), add_bos=True, special=True)
print("first tokens", head[:4], flush=True)

def criteria(r, j):
    res = {}
    for c in jm.CRITERIA:
        p = m._build_prompt(r, j, f"Is it true that {c}? Answer yes or no.")
        t = m.llm.tokenize(p.encode(), add_bos=True, special=True)
        m.llm.reset(); m.llm.eval(t)
        row = np.asarray(m.llm.scores[m.llm.n_tokens - 1], dtype=np.float64)
        res[c] = float(torch.softmax(torch.tensor([row[yes[0]], row[no[0]]]), 0)[0])
    y = float(np.prod(list(res.values()))); n = float(np.prod([1 - v for v in res.values()]))
    return {"criteria": res, "probs": {"strong match": y, "possible match": max(0.0, 1 - y - n), "no match": n}}

def run(mode, resumes, js):
    out = H / f"{mode}.jsonl"
    done = set()
    if out.exists():
        done = {(x["resume_file"], x["job_file"]) for x in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as f:
        for r in resumes:
            for j in js:
                if (str(r), str(j)) in done:
                    continue
                t = time.time()
                if mode == "classify":
                    probs, extra = m.score(r.read_text(), j.read_text()), {}
                else:
                    res = criteria(r.read_text(), j.read_text())
                    probs, extra = res["probs"], {"criteria": res["criteria"]}
                f.write(json.dumps({"resume_file": str(r), "job_file": str(j), "probs": probs,
                    "top": max(probs, key=probs.get), **extra}) + "\n")
                f.flush()
                v = " ".join(f"{x:.2f}" for x in extra.get("criteria", probs).values())
                print(f"{time.strftime('%T')} {time.time()-t:.0f}s {mode} {r.stem} {j.stem[-22:]} [{v}]", flush=True)

run("classify", long, jobs); run("classify", var, qa)
run("criteria", long[:1], jobs); run("criteria", var, qa)
run("classify", rest, jobs); run("criteria", long[1:] + rest, jobs)
print("done", flush=True)
