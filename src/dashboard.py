"""Loopback dashboard. Training and evaluation run in a separately locked process."""
import fcntl
import json
import mimetypes
import secrets
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit

from common import APP, DATA, CONDITIONS, atomic, read, save, simulation_environment


def locked():
    with (DATA/"study.lock").open("a+") as stream:
        try: fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: return True
        return False


def downloadable():
    names={"heldout_scenarios.csv":(APP/"heldout_scenarios.csv","50 test layouts"),
           "development_scenarios.csv":(APP/"development_scenarios.csv","5 development layouts")}
    for name,label in (("setup_check.json","Setup check"),("development_summary.csv","Candidate scores"),
                       ("episodes.csv","All episodes"),("seed_summary.csv","By training seed"),
                       ("condition_summary.csv","By condition"),("paired_differences.csv","Paired differences"),
                       ("contrast_summary.csv","Mean and range across seeds"),("manifest.json","Study settings")):
        names[name]=(DATA/name,label)
    for arm in "AB":
        names["reward_"+arm+".py"]=(DATA/"frozen"/(arm+".py"),"Frozen reward "+arm)
    seed=read(APP/"study_plan.json")["training_seeds"][0]
    for kind in ("training_A","training_B","training_A_partial","training_B_partial",
                 "evaluation_A","evaluation_B","evaluation_C","three_arm"):
        name=f"seed_{seed}_{kind}.avi"
        names[name]=(DATA/"media"/name,kind.replace("_"," ").capitalize()+f" · seed {seed}")
    return {k:(p,label) for k,(p,label) in names.items() if p.is_file()}


class Controller:
    def __init__(self):
        self.process=None
        self.guard=threading.Lock()
        self.secret=secrets.token_urlsafe(32)

    def busy(self):
        return (self.process is not None and self.process.poll() is None) or locked()

    def command(self,action,data):
        with self.guard:
            if action=="view":
                cam=data.get("camera")
                if cam not in ("arm_view","table_view"): raise ValueError("Unknown camera.")
                save(DATA/"camera.json",cam)
                return
            if action=="stop":
                if self.busy(): atomic(DATA/"STOP","1")
                return
            if action not in ("check","develop","run"): raise ValueError("Unknown phase.")
            if self.busy(): raise ValueError("A phase is already running.")
            if action=="run" and not (DATA/"frozen/selection.json").is_file():
                raise ValueError("Develop and freeze the reward pair first.")
            key=data.get("key","") if action=="develop" else ""
            if not isinstance(key,str) or len(key)>1000: raise ValueError("Invalid key format.")
            (DATA/"STOP").unlink(missing_ok=True)
            args=[sys.executable,"-u",str(APP/"main.py"),action,"--from-dashboard"]
            if action=="develop": args.append("--key-stdin")
            with (DATA/"worker.log").open("ab") as log:
                self.process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,
                                              env=simulation_environment(),cwd=APP,start_new_session=True)
            try:
                self.process.stdin.write((key.strip()+"\n").encode())
                self.process.stdin.close()
            except BrokenPipeError: pass

    def snapshot(self):
        default={"phase":"Ready","detail":"Check the 55 layouts and watch a scripted placement."}
        busy=self.busy()
        progress=read(DATA/"progress.json",default)
        if not busy and progress["phase"] in {"Training","Held-out evaluation","Checking setup","Checking candidate","Developing rewards","Hardening reward"}:
            progress={"phase":"Paused","detail":"Resume the previous phase. Last update: "+progress["detail"]}
        return {"busy":busy,"progress":progress,
                "selection":read(DATA/"frozen/selection.json"),
                "summary":read(DATA/"summary.json"),"camera":read(DATA/"camera.json","arm_view"),
                "cards":{a:read(DATA/"live"/(a+".json")) for a in CONDITIONS},
                "files":{k:v[1] for k,v in downloadable().items()}}


def serve(port):
    DATA.mkdir(parents=True,exist_ok=True)
    ctrl=Controller()
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass

        def reply(self,payload,kind="application/json",status=200,download=False):
            disk=hasattr(payload,"stat")
            if not disk and not isinstance(payload,bytes):
                payload=json.dumps(payload,allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type",kind)
            self.send_header("Content-Length",str(payload.stat().st_size if disk else len(payload)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            if download: self.send_header("Content-Disposition",'attachment; filename="'+urlsplit(self.path).path.split("/")[-1]+'"')
            self.end_headers()
            try:
                if disk:
                    with payload.open("rb") as file: shutil.copyfileobj(file,self.wfile)
                else: self.wfile.write(payload)
            except (BrokenPipeError,ConnectionResetError): pass

        def local(self):
            return self.headers.get("Host","") in self.server.hostnames

        def do_GET(self):
            if not self.local(): return self.reply({"error":"Local access only."},status=403)
            path=urlsplit(self.path).path
            if path=="/": return self.reply((APP/"index.html").read_text().replace("{{TOKEN}}",ctrl.secret).encode(),"text/html; charset=utf-8")
            if path=="/status": return self.reply(ctrl.snapshot())
            if path in ("/style.css","/main.js"):
                return self.reply(APP/path[1:],"text/css" if path.endswith("css") else "application/javascript")
            if path in {"/frame/"+a+".jpg" for a in CONDITIONS}:
                item=DATA/"live"/path.split("/")[-1]
                if item.is_file(): return self.reply(item,"image/jpeg")
            if path.startswith("/file/"):
                item=downloadable().get(path[6:])
                if item: return self.reply(item[0],mimetypes.guess_type(item[0].name)[0] or "application/octet-stream",download=True)
            self.reply({"error":"File unavailable."},status=404)

        def do_POST(self):
            if not self.local() or self.headers.get("X-CaRINE")!=ctrl.secret: return self.reply({"error":"Invalid local session."},status=403)
            origin=self.headers.get("Origin")
            if origin and origin not in {"http://"+h for h in self.server.hostnames}:
                return self.reply({"error":"Invalid origin."},status=403)
            try:
                count=int(self.headers.get("Content-Length","0"))
                if not 0 < count <= 8192: raise ValueError("Invalid request size.")
                body=json.loads(self.rfile.read(count))
                if not isinstance(body,dict): raise ValueError("Invalid request body.")
                if self.path!="/phase": return self.reply({"error":"Unknown action."},status=404)
                ctrl.command(body.get("action"),body)
                self.reply({"ok":True})
            except (ValueError,OSError) as exc: self.reply({"error":str(exc)},status=400)

    server=ThreadingHTTPServer(("127.0.0.1",port),Handler)
    chosen=server.server_port
    server.hostnames={f"127.0.0.1:{chosen}",f"localhost:{chosen}"}
    print(f"CaRINE main experiment | Open http://127.0.0.1:{chosen} in your Windows browser.",flush=True)
    print(f"Data folder: {DATA}",flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally:
        server.server_close()
        if ctrl.process is not None and ctrl.process.poll() is None:
            atomic(DATA/"STOP","1")
            print("The active worker will stop at its next checkpoint or simulation step.",flush=True)
