"""Run the factorial branch extension for one actor through providers.Host. usage: python ext_run.py <actor>"""
import os, sys
sys.path.insert(0, ".")
import fork_extension, providers
fork_extension.host = providers.Host()
actor = sys.argv[1]
DATA = os.environ.get("PS_DATA", "../data")
sys.argv = ["fork_extension.py", "--materials", f"{DATA}/materials.json", "--gen", f"{DATA}/gen_{actor}.jsonl",
            "--actor", actor, "--out", f"{DATA}/ext_{actor}.jsonl"]
fork_extension.main()
