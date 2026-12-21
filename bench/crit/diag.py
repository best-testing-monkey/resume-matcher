import glob, os, sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, "/home/ubuntu/resume-matcher")
import job_matcher as jm
m = jm.LlamaMatcher(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3-4B-Instruct-2507-GGUF/snapshots/*/*Q4_K_M.gguf"))[0])
r = Path("resumes/cv_250.md").read_text(); j = Path(glob.glob("jobs/*java*")[0]).read_text()
p = m._build_prompt(r, j, f"Is it true that {jm.CRITERIA[2]}? Answer yes or no.")
t = m.llm.tokenize(p.encode(), add_bos=True, special=True)
y, n = (m.llm.tokenize(o.encode(), add_bos=False)[0] for o in ("yes", "no"))
def read():
    row = np.asarray(m.llm.scores[m.llm.n_tokens - 1], dtype=np.float64)
    return float(torch.softmax(torch.tensor([row[y], row[n]]), 0)[0])
for name, cut, extra in [("full", None, []), ("full+yes(real)", None, [y]), ("split-40", len(t) - 40, []), ("split-10", len(t) - 10, [])]:
    m.llm.reset()
    if cut is None:
        m.llm.eval(t + extra)
    else:
        m.llm.eval(t[:cut]); m.llm.eval(t[cut:])
    if extra:
        row = np.asarray(m.llm.scores[len(t) - 1], dtype=np.float64)
        print(name, float(torch.softmax(torch.tensor([row[y], row[n]]), 0)[0]))
    else:
        print(name, read())
