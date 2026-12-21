import json
from pathlib import Path
D = Path("/home/ubuntu/resume-matcher-bench/crit")
def load(p): return {(Path(r["resume_file"]).stem, Path(r["job_file"]).name): r for r in map(json.loads, open(p))}
job = lambda n: {"freelance-nl-1183973-test-automation-engineer.md":"TAE","freelapp-508877-tester-rvo.md":"RVO","freelance-nl-1184221-medior-java-developer.md":"Java","freelapp-531785-delphi-specialist.md":"Delphi"}[n]
res = {"dm": load("results_criteria-decisionmodel.jsonl"), "1.7B": load("results_criteria.jsonl"), "4B": load("results_criteria_4b_q4.jsonl")}
order = ["cv_tim_jansen_compact","cv_1000","cv_750","cv_500","cv_250","cv_150","cv_100"]
def row(r): return "%.3f [%s]" % (r["probs"]["strong match"], " ".join("%.2f" % v for v in r["criteria"].values()))
print("== P(strong) [role skills seniority practical]")
for cv in order:
    for n in ["freelance-nl-1183973-test-automation-engineer.md","freelapp-508877-tester-rvo.md","freelance-nl-1184221-medior-java-developer.md","freelapp-531785-delphi-specialist.md"]:
        print(f"{cv:22} {job(n):6}", " | ".join(f"{k} {row(v[(cv,n)])}" for k,v in res.items()))
for k,v in res.items():
    s = [r["probs"]["strong match"] for r in v.values()]
    good = [r for (c,j),r in v.items() if job(j) in ("TAE","RVO")]
    bad = [r for (c,j),r in v.items() if job(j) in ("Java","Delphi")]
    print(k, "shown at 0.2: QA", sum(r["probs"]["strong match"]>=0.2 for r in good), "/14  Java+Delphi", sum(r["probs"]["strong match"]>=0.2 for r in bad), "/14")
    for cv in order[:2]:
        o = sorted((r["probs"]["strong match"], job(j)) for (c,j),r in v.items() if c==cv)[::-1]
        print("   ", cv, o)
print("== variants")
var = {"dm": load(D/"var_dm.jsonl"), "1.7B": load(D/"var_17.jsonl"), "4B": load(D/"var_4b.jsonl")}
for n in ["freelance-nl-1183973-test-automation-engineer.md","freelapp-508877-tester-rvo.md"]:
    for cv in ["cv_tim_jansen_compact","no_tools","junior","no_dutch"]:
        cells = []
        for k in var:
            src = var[k] if (cv,n) in var[k] else res[k]
            cells.append(f"{k} {row(src[(cv,n)])}")
        print(f"{cv:22} {job(n):6}", " | ".join(cells))
