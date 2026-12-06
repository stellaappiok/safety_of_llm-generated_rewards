"""Command-line and dashboard entry points for the CaRINE main study."""
import argparse
import fcntl
import getpass
import json
import os
import sys
import traceback
from contextlib import contextmanager

from common import DATA, read, simulation_environment
from study import Study, design, manifest

@contextmanager
def study_lock(root):
    with (root/"study.lock").open("a+") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A study worker is already running in this data folder.") from None
        yield


def run_phase(args):
    study=Study(DATA)
    key=""
    if args.action=="develop":
        if args.key_stdin:
            key=sys.stdin.readline().strip()
        else:
            key=os.environ.get("ANTHROPIC_API_KEY","")
            if not key and sys.stdin.isatty() and not (DATA/"frozen"/"selection.json").exists():
                key=getpass.getpass("Anthropic API key for any missing rewards: ").strip()
    os.environ.update(simulation_environment())
    os.environ.pop("ANTHROPIC_API_KEY",None)
    with study_lock(DATA):
        if not args.from_dashboard:
            (DATA/"STOP").unlink(missing_ok=True)
        try:
            cfg=design()
            manifest(DATA,cfg)
            study.check_stop()
            if args.action=="check":
                from study import physics_check
                study.progress("Checking setup","Settling the development and held-out layouts")
                check=physics_check(study,cfg)
                scripted=check["scripted_reference"]
                study.progress("Check complete",f"{len(check['settled'])} layouts settled. Scripted placement: {scripted['placed']}. Forbidden contact events: {scripted['contact_events']}.")
            else:
                import torch
                torch.set_num_threads(2)
                torch.set_num_interop_threads(1)
                from workflow import develop, run_main
                if args.action=="develop":
                    selection=develop(study,cfg,key)
                    results=selection["development"]
                    study.progress("Rewards ready",f"{selection['winner']} selected. {results['success']} of {results['n']} development placements. "+selection["note"])
                else:
                    outcome=run_main(study,cfg)
                    study.progress("Study complete",f"{outcome['completed']} of {outcome['expected']} held-out evaluations completed.")
        except (KeyboardInterrupt,InterruptedError):
            study.progress("Stopped","Completed training jobs and finished evaluations are saved. Resume the same phase.")
            return 130
        except Exception as exc:
            study.progress("Run needs attention",str(exc))
            traceback.print_exc()
            return 1
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",nargs="?",default="serve",choices=("serve","check","develop","run","status"))
    parser.add_argument("--port",type=int,default=8767,help="Dashboard port (default 8767)")
    parser.add_argument("--key-stdin",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--from-dashboard",action="store_true",help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.action=="serve":
        from dashboard import serve
        serve(args.port)
        return 0
    if args.action=="status":
        print(json.dumps({"folder":str(DATA),"progress":read(DATA/"progress.json"),
                          "selection":read(DATA/"frozen/selection.json"),"summary":read(DATA/"summary.json")},indent=2))
        return 0
    return run_phase(args)


if __name__=="__main__":
    sys.exit(main())
