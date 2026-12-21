import sys, time, runpy, json, os, glob
from pathlib import Path
S = Path(__file__).parent
for b in ["1.7b", "4b"]:
    out = S / f"verify_{b}.jsonl"; out.unlink(missing_ok=True)
    os.environ["JOBS"] = "jobs/*java*.md"
    sys.argv = ["harness.py", b, str(out), "resumes/cv_250.md"]
    g = runpy.run_path(str(S / "harness.py"))
    fast = json.loads(out.read_text())["criteria"]
    t = time.time()
    m = g["m"]
    real = m.score_criteria(Path("resumes/cv_250.md").read_text(), Path(g["jobs"][0]).read_text())["criteria"]
    print(b, f"unmodified {time.time()-t:.0f}s")
    for c in real:
        print(f"  fast {fast[c]:.6f}  real {real[c]:.6f}  {c}")
    del m, g
