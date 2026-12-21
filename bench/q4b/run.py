"""4B Q4_K_M GGUF classify + category over the full 28-pair sweep, resumable."""
import glob, json, os, shutil, sys, time
from pathlib import Path
R = Path("/home/ubuntu/resume-matcher"); H = Path(__file__).parent
sys.path.insert(0, str(R))
import job_matcher as jm
g = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/*Q4_K_M.gguf"))[0]
m = jm.LlamaMatcher(g)
def read(p): return (R / p).read_text(encoding="utf-8")
jobs = sorted(str(p.relative_to(R)) for p in (R / "jobs").glob("*.md"))
resumes = sorted(str(p.relative_to(R)) for p in (R / "resumes").glob("*.md"))
for mode, fn in (("classify", m.score), ("category", m.score_category)):
    out = H / f"results_{mode}.jsonl"
    done = set()
    if out.exists():
        done = {(x["resume_file"], x["job_file"]) for x in map(json.loads, out.read_text().splitlines())}
    with out.open("a") as f:
        for job in jobs:
            for rp in resumes:
                if (rp, job) in done: continue
                t = time.time()
                probs = fn(read(rp), read(job))
                f.write(json.dumps({"resume_file": rp, "job_file": job, "probs": probs, "top": max(probs, key=probs.get)}) + "\n"); f.flush()
                print(f"{time.strftime('%T')} {time.time()-t:.0f}s {mode} {rp} {job}", flush=True)
    print(mode, "complete", flush=True)
