"""Run the original protocol (runner.py, unchanged) for one actor through providers.Host.
usage: python gen_run.py <actor> <out.jsonl> [--smoke] [--conc N]"""
import os, sys, json, copy, time
sys.path.insert(0, ".")
import runner, providers
actor, out = sys.argv[1], sys.argv[2]
smoke = "--smoke" in sys.argv
conc = int(sys.argv[sys.argv.index("--conc") + 1]) if "--conc" in sys.argv else 32
DATA = os.environ.get("PS_DATA", "../data")
M = json.load(open(f"{DATA}/materials.json", encoding="utf-8"))
def log(s): print(time.strftime("%H:%M:%S"), actor, s, flush=True)
R = runner.Runner(providers.Host(), M, actor, out, max_conc=conc, log=log)
if smoke:
    M2 = copy.deepcopy(M); M2["n_turns"] = 6; M2["probe_turns"] = [0]; M2["fork_turns"] = [6]
    R.M = M2
    R.run_personas([p["pid"] for p in M["personas"][:2]])
else:
    R.run_personas([p["pid"] for p in M["personas"]])
    R.run_defaults()
log(f"DONE usage {R.usage}")
