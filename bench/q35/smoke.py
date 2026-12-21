import sys, time, faulthandler
faulthandler.dump_traceback_later(240, repeat=True)
def say(*a): print(time.strftime("%T"), *a, flush=True)
sys.path.insert(0, "/home/ubuntu/resume-matcher")
import job_matcher as jm, torch
say("imported")
m = jm.Matcher(model_id="Qwen/Qwen3.5-0.8B")
say("loaded", type(m.model).__name__, m.model.num_parameters() / 1e9, torch.get_num_threads())
p = m._build_prompt("Python developer", "Java developer")
say(repr(p[-150:]))
ids = m.tokenizer(p, add_special_tokens=False, return_tensors="pt").input_ids
with torch.no_grad():
    for n in (1, 2):
        out = m.model(ids, logits_to_keep=1)
        say("forward", n, ids.shape[1], "tokens")
