import glob, os, sys, time
sys.path.insert(0, "/home/ubuntu/resume-matcher")
import job_matcher as jm
def say(*a): print(time.strftime("%T"), *a, flush=True)
G = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3.5-0.8B-GGUF/snapshots/*/*Q8_0.gguf"))[0]
m = jm.LlamaMatcher(G, tokenizer_id="Qwen/Qwen3.5-0.8B")
say("loaded")
r = open("/home/ubuntu/resume-matcher/resumes/cv_tim_jansen_compact.md").read()
j = open("/home/ubuntu/resume-matcher/jobs/freelance-nl-1184221-medior-java-developer.md").read()
say(m.score(r, j)); say(m.score(r, j))
