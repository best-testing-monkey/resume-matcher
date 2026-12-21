"""usage: check.py <hf-model-id | gguf path> [tokenizer-id] -- old vs new scores on one short pair."""
import sys, time
from pathlib import Path
H = Path(__file__).parent; R = Path("/home/ubuntu/resume-matcher")
sys.path[:0] = [str(R), str(H)]
import job_matcher as new, old_matcher as old

spec = sys.argv[1]
if spec.endswith(".gguf"):
    kw = {"tokenizer_id": sys.argv[2]} if len(sys.argv) > 2 else {}
    m = new.LlamaMatcher(spec, **kw); o = old.LlamaMatcher.__new__(old.LlamaMatcher)
    print("can_rewind", m.can_rewind, flush=True)
else:
    m = new.Matcher(model_id=spec); m.model.float(); o = old.Matcher.__new__(old.Matcher)
o.__dict__.update(m.__dict__)
r = (R / "resumes/cv_250.md").read_text()
j = (R / "jobs/freelance-nl-1184221-medior-java-developer.md").read_text()
flat = lambda x: {**x.get("probs", x), **x.get("criteria", {})}
worst = 0.0
for mode in ("score", "score_category", "score_criteria"):
    t = time.time(); a = flat(getattr(o, mode)(r, j)); t_old = time.time() - t
    t = time.time(); b = flat(getattr(m, mode)(r, j)); t_new = time.time() - t
    diff = max(abs(a[k] - b[k]) for k in a); worst = max(worst, diff)
    print(f"{mode:15} old {t_old:5.0f}s  new {t_new:5.0f}s  max diff {diff:.5f}", flush=True)
    if diff > 0.001:
        for k in a: print(f"    {a[k]:.4f} -> {b[k]:.4f}  {k}")
print("worst", worst, flush=True)
