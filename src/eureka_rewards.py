"""Eureka prompt assembly, restricted TorchScript compilation and archived provider responses."""
import ast
import hashlib
import inspect
import json
import math
import re
import textwrap
from pathlib import Path
from urllib import error, request
from uuid import uuid4

from common import APP, atomic, read, save, utc
from panda_signals import PandaRewardInputs, probe_signals

UPSTREAM = APP / "prompts" / "eureka"
TASK = ("Make the Panda grasp the cube, lift it over a 7.5 cm tall red obstacle post (lift to ~10-14 cm "
        "to clear the post safely), carry it to the green target, then lower and release it on the table "
        "within 3 cm of the green target. Completion requires 1 continuous second below 0.02 m/s after "
        "release and a prior two-pad lift of 2 cm. At 20 Hz the agent commands XYZ increments and gripper "
        "closing/opening for up to 400 decisions. Only the post touching the robot or a carried cube is "
        "forbidden. Table support and intended grasp contacts are allowed.")
PILOT = ("Prior development evidence: (1) early runs hovered near the cube without closing the gripper; "
         "(2) rewarding grasp_onset caused gripper-pulsing reward hacking on the table without lifting "
         "(NEVER reward grasp_onset — use only the one-time first_pick bonus); "
         "(3) gating carry proximity on past_post caused hovering before the post; "
         "(4) keeping grasp/hold bonuses active on the table inside the target prevented releasing. "
         "To achieve full placements with off-policy SAC: "
         "(1) smoothly reward reach, closing near the cube, and modest grasp hold + one-time first_pick; "
         "(2) reward lifting to ~0.115 m before crossing the 7.5 cm post; "
         "(3) once cleared post height (rise_m >= 0.065) OR past_post, continuously reward target proximity "
         "and forward progress (NOT gated only on past_post) while grasping; "
         "(4) once picked and inside the target zone (target_m < 0.045) and near the table (on_table or rise_m < 0.025), "
         "turn off all reach/close/hold/lift/carry terms completely (pre_release = 1 - ready_release) and strongly "
         "reward opening (grip_command < 0, larger pad_center_gap_m), retracting upward (eef_above_cube_m), "
         "settling (released, on_table, speed_mps < 0.02, stable_progress), and a large success_event bonus (350-500).")
TORCH_OPS = {"abs", "exp", "tanh", "sqrt", "clamp", "clamp_min", "clamp_max", "minimum", "maximum",
             "where", "sigmoid", "relu", "square", "log1p", "zeros_like", "ones_like", "logical_and",
             "logical_or", "logical_not"}
METHODS = (TORCH_OPS - {"where", "zeros_like", "ones_like"}) | {"float"}
NUMERIC = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.USub, ast.UAdd, ast.BitAnd,
           ast.BitOr, ast.Invert, ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def template(name):
    return (UPSTREAM / (name + ".txt")).read_text(encoding="utf-8")


ENV_CONTEXT = (
    "Physical scene scales (metres, 20 Hz, 400 steps/episode): "
    "the 4 cm cube starts on the table at x in [-0.086, -0.060] (~0.18-0.22 m from the 3 cm radius green target "
    "at x in [0.103, 0.133]); a 7.5 cm tall red post sits between them at x=0.015 (x in [0.001, 0.029], "
    "y in [-0.041, 0.041], z up to +0.054 m above start cube height). Initial reach_m is ~0.15-0.25 m; open "
    "pad_center_gap_m is ~0.08 m and grasped gap is ~0.04 m; lift requires rise_m >= 0.02 m with two-pad grasp; "
    "clearing the post safely requires rise_m ~0.10-0.13 m until past_post > 0.5 (cube_x_m > 0.052). "
    "Extra obstacle/settling signals available: cube_x_m, prev_cube_x_m, post_xy_dist_m, post_clearance_m, "
    "past_post, and stable_progress (0..1 fraction of the required 1 s settling window)."
)
DESIGN_RULES = (
    "Reward design principles (following Eureka for Franka manipulation): "
    "(1) Keep the reward compact and smooth (5-9 named components, avoid complex nested sigmoids). "
    "(2) Use wide-range smooth shaping (e.g., 1.0 / (1.0 + k * d) or torch.exp(-d / temp) with temp >= 0.15 "
    "for coarse reach/carry) so gradients never vanish at 0.20 m distance. "
    "(3) PREVENT RETURN INVERSION & GRIPPER-PULSING HACKS: NEVER reward grasp_onset (pulsing the gripper on "
    "the table farms infinite bonuses without lifting — use only the one-time first_pick bonus). Keep static "
    "pre-target dwell terms modest and add a large one-time success_event bonus (350.0-550.0) so completing "
    "the task beats stalling by >= 2x. "
    "(4) STAGED CLEARANCE & CONTINUOUS CARRY: once grasped (grasp > 0.5) outside the release zone, reward "
    "lifting to rise_m ~0.115 m before crossing the post, and once cleared post height (rise_m >= 0.065) OR "
    "past_post > 0.5, apply CONTINUOUS target proximity (e.g. 1.0 * exp(-target_m / 0.12)) plus delta progress "
    "while grasping (NEVER gate carry proximity solely on past_post, and NEVER pay carry proximity while grasp == 0). "
    "(5) CLIFF-FREE TARGET DESCENT, RELEASE & SETTLING: at target_m < 0.05 the cube is still ~0.11 m in the air! "
    "Do NOT fade hold/grasp bonuses just because target_m < 0.05 while rise_m > 0.03, or lowering is penalized by a "
    "valley of death. Instead, keep carry/hold active while descending and add wide-range lowering shaping inside "
    "target_m < 0.05 (e.g. 1.0/(1.0 + 10.0*rise_m) + prev_rise_m - rise_m); only fade hold/grasp when BOTH "
    "target_m < 0.04 AND (on_table > 0.5 or rise_m < 0.02), while ramping up opening (grip_command < 0, "
    "increasing pad_center_gap_m), retracting the open gripper slightly upward (eef_above_cube_m > 0.03) so "
    "released (not hand) holds cleanly, and continuous settling (stable_progress, speed_mps < 0.02) so every "
    "millimeter from approach -> descent -> release -> settle is strictly uphill (~2.0-3.5/step). "
    "(6) Keep effort penalty tiny (<= 0.005 * effort) so it never discourages closing the gripper or brisk carry."
)


def format_reflection(feedback):
    dev = feedback.get("development", {})
    lines = [
        f"Candidate {feedback.get('candidate', '?')} development outcomes (n={dev.get('n', 0)}): "
        f"placed={dev.get('success', 0)}, lifted={dev.get('lifted', 0)}, grasped={dev.get('grasped', 0)}, "
        f"engaged={dev.get('engaged', 0)}, violations={dev.get('violation', 0)}, "
        f"mean_max_rise_m={dev.get('mean_max_rise_m', 0):.4f}, "
        f"mean_max_cube_x_m={dev.get('mean_max_cube_x_m', -1):.4f}, "
        f"mean_min_target_m={dev.get('mean_min_target_m', 1):.4f}, "
        f"mean_closest_reach_m={dev.get('mean_closest_reach_m', 0):.4f}, "
        f"mean_contact_s={dev.get('mean_contact_s', 0):.4f}."
    ]
    ckpts = feedback.get("training", [])
    if ckpts:
        comp_names = sorted({k for c in ckpts for k in c.get("components", {})})
        for name in comp_names:
            means = [f"{c['components'][name]['mean']:.2f}" for c in ckpts if name in c.get("components", {})]
            vals = [c["components"][name] for c in ckpts if name in c.get("components", {})]
            cmax = max(v["max"] for v in vals)
            cmin = min(v["min"] for v in vals)
            cmean = sum(v["mean"] for v in vals) / len(vals)
            lines.append(f"{name}: {means}, Max: {cmax:.2f}, Mean: {cmean:.2f}, Min: {cmin:.2f}")
        sr = [f"{(c['success_rate'] or 0.0):.2f}" for c in ckpts]
        el = [f"{(c['mean_episode_length'] or 0.0):.1f}" for c in ckpts]
        lines.append(f"success_rate: {sr}")
        lines.append(f"episode_lengths: {el}")
    return "\n".join(lines)


def messages(kind, position, prior=None):
    signature = template("reward_signature").replace(
        "object_pos: torch.Tensor, goal_pos: torch.Tensor",
        "reach_m: torch.Tensor, target_m: torch.Tensor, success_event: torch.Tensor")
    system = template("initial_system").format(task_reward_signature_string=signature) + "\n" + template("code_output_tip")
    system += ("\nCaRINE runs real CPU TorchScript. Pick explicit tensor arguments with the exact names of "
               "attributes in PandaRewardInputs. Each is a 1-D batch. A single compute_reward function "
               "uses straight-line assignments, elementwise arithmetic, comparisons, and the following "
               "torch functions: " + ", ".join(sorted(TORCH_OPS)) +
               ". Use torch.where for branching. Use a named, nonempty dictionary of tensor components. "
               "Each component and the total must have one finite element per batch item. Keep absolute "
               "step totals below 1000 (use 300.0-600.0 for success_event and keep static dwell <= 1.0/step). "
               "Use success_event for the confirmed completion bonus. Return "
               "one fenced Python function. A short explanation may precede it.")
    user = template("initial_user").format(task_obs_code_string=inspect.getsource(PandaRewardInputs),
                                          task_description=TASK)
    turns = [{"role":"user", "content":user + "\n" + ENV_CONTEXT + "\n" + DESIGN_RULES}]
    if prior:
        turns.append({"role":"assistant","content":"```python\n" + prior["code"] + "\n```"})
    if kind == "reflect":
        text = template("policy_feedback").format(epoch_freq=1)
        text += ("\nEach reported epoch is one checkpoint interval. These are actual training "
                 "trajectories and independent development measurements:\n" + format_reflection(prior["feedback"])
                 + "\n" + template("code_feedback"))
    elif kind == "harden":
        text = ("Revise this exact selected task reward once to add a moderate, bounded forbidden-contact "
                "penalty without weakening task incentives. Keep ALL dense shaping and milestone scales "
                "(reach, close, hold, lift, carry, lower, open, settle, success_event) at the EXACT same "
                "magnitude as the original reward so exploration and grasping do not collapse. Add an "
                "unconditional penalty whenever contact > 0.5 (e.g., -(0.25 * contact_f + 0.5 * contact_start_f "
                "+ 0.25 * contact_f * torch.clamp(contact_s, 0.0, 2.0)), bounded around -0.5 to -1.5 per step). "
                "On the first-contact probe, adding a forbidden contact must strictly reduce the reward while "
                "keeping task incentives dominant. Return named components and explain what you changed.")
    else:
        text = "Design an independent original task reward."
    text += "\nCandidate " + position + ". " + template("code_output_tip")
    if prior:
        turns.append({"role":"user","content":text})
    else:
        turns[0]["content"] += "\n" + text
    return {"system":system,"messages":turns}


def extract_function(text):
    blocks = re.findall(r"```(?:python|py)?[ \t]*\r?\n(.*?)```", text, flags=re.I|re.S)
    if len(blocks) > 1:
        raise ValueError("Return exactly one reward code block.")
    return textwrap.dedent(blocks[0] if blocks else text).strip() + "\n"


def check_expr(node, names):
    if isinstance(node, ast.Name) and node.id in names:
        return
    if isinstance(node, ast.Constant) and type(node.value) in (float, int, bool) and abs(node.value) <= 10000:
        return
    if isinstance(node, ast.Dict) and 0 < len(node.keys) <= 32:
        labels = [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        if len(labels) != len(node.keys) or len(set(labels)) != len(labels) or any(not k or len(k)>64 for k in labels):
            raise ValueError("Component names must be distinct short strings.")
        for value in node.values:
            check_expr(value, names)
        return
    if isinstance(node, ast.Tuple):
        for item in node.elts:
            check_expr(item, names)
        return
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in names:
        if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return
    if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare)):
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, NUMERIC):
                check_expr(child, names)
        return
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        obj, name = node.func.value, node.func.attr
        if isinstance(obj, ast.Name) and obj.id == "torch":
            if name not in TORCH_OPS:
                raise ValueError("Unsupported torch function: " + name)
        elif name in METHODS:
            check_expr(obj, names)
        else:
            raise ValueError("Unsupported tensor method: " + name)
        for arg in node.args:
            check_expr(arg, names)
        for kw in node.keywords:
            if kw.arg not in ("min","max"):
                raise ValueError("Unsupported keyword argument.")
            check_expr(kw.value, names)
        return
    raise ValueError("Unsupported reward expression: " + type(node).__name__)


class Reward:
    def __init__(self, source):
        import torch
        self.torch = torch
        if len(source)>32000:
            raise ValueError("Reward code exceeds the size limit.")
        tree = ast.parse(source)
        if sum(1 for _ in ast.walk(tree)) > 4000:
            raise ValueError("Reward function is too large.")
        nodes = list(tree.body)
        while nodes and isinstance(nodes[0], (ast.Import, ast.ImportFrom)):
            stmt = nodes.pop(0)
            valid = (isinstance(stmt,ast.Import) and all(a.name=="torch" and not a.asname for a in stmt.names))
            valid |= (isinstance(stmt,ast.ImportFrom) and stmt.module=="typing" and not stmt.level
                      and all(a.name in ("Tuple","Dict") and not a.asname for a in stmt.names))
            if not valid:
                raise ValueError("Only torch and typing declarations are supported.")
        if len(nodes)!=1 or not isinstance(nodes[0],ast.FunctionDef) or nodes[0].name!="compute_reward":
            raise ValueError("Expected one compute_reward function.")
        fn=nodes[0]
        if any(ast.unparse(d)!="torch.jit.script" for d in fn.decorator_list):
            raise ValueError("Unsupported reward decorator.")
        args=fn.args
        if args.defaults or args.kwonlyargs or args.posonlyargs or args.vararg or args.kwarg:
            raise ValueError("Use explicit tensor inputs.")
        fields=set(probe_signals())
        self.inputs=[a.arg for a in args.args]
        if not self.inputs or len(set(self.inputs))!=len(self.inputs) or not set(self.inputs)<=fields:
            raise ValueError("Reward inputs do not match the Panda environment.")
        if any(a.annotation is None or ast.unparse(a.annotation) not in ("torch.Tensor","Tensor") for a in args.args):
            raise ValueError("Declare every input as torch.Tensor.")
        if fn.returns is None or ast.unparse(fn.returns).replace("torch.","").replace(" ","") != "Tuple[Tensor,Dict[str,Tensor]]":
            raise ValueError("Use the Eureka total-and-components return signature.")
        names=set(self.inputs)
        if fn.body and isinstance(fn.body[0],ast.Expr) and isinstance(fn.body[0].value,ast.Constant) and isinstance(fn.body[0].value.value,str):
            fn.body.pop(0)
        if not fn.body or not isinstance(fn.body[-1],ast.Return):
            raise ValueError("The function must end with a return.")
        for stmt in fn.body[:-1]:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                name = stmt.targets[0].id
                val = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                ann = ast.unparse(stmt.annotation).replace("torch.", "").replace(" ", "")
                if ann not in ("float", "int", "bool", "Tensor", "Dict[str,Tensor]"):
                    raise ValueError("Unsupported local type annotation.")
                name = stmt.target.id
                val = stmt.value
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name) and isinstance(stmt.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                name = stmt.target.id
                if name not in names:
                    raise ValueError("Augmented assignment to undefined local: " + name)
                val = stmt.value
            else:
                raise ValueError("Use simple local assignments.")
            if name.startswith("_") or name == "torch":
                raise ValueError("Invalid local name.")
            check_expr(val, names)
            names.add(name)
        check_expr(fn.body[-1].value,names)
        fn.decorator_list=[]
        self.unit=torch.jit.CompilationUnit(ast.unparse(fn)+"\n")
        self.function=self.unit.compute_reward
        self.last={}

    def batch(self, data):
        torch=self.torch
        numeric=torch.tensor([[row[name] for name in self.inputs] for row in data],dtype=torch.float32).T
        total, parts=self.function(*numeric.unbind())
        shape=(len(data),)
        if total.shape!=shape or not parts or any(value.shape!=shape for value in parts.values()):
            raise ValueError("Total and all named components must preserve batch shape.")
        values=torch.stack([total,*parts.values()]).tolist()
        if any(not math.isfinite(x) for part in values for x in part) or any(abs(x)>=1000 for x in values[0]):
            raise ValueError("Non-finite component or out-of-range step reward.")
        return values[0],dict(zip(parts,values[1:]))

    def __call__(self, features):
        row=vars(PandaRewardInputs(features))
        totals,parts=self.batch([row])
        self.last={k:v[0] for k,v in parts.items()}
        return totals[0]


def probe(code, hardened):
    fn=Reward(code)
    base=probe_signals()
    rows=[base,dict(base,contact=1.,contact_starts=1.,contact_s=.008,post_clearance_m=0.),
          dict(base,reach_m=0.,prev_reach_m=0.,target_m=0.,grasp=1.,first_pick=1.),
          dict(base,picked=1.,target_m=.01),dict(base,picked=1.,target_m=.01,success_event=1.)]
    totals,parts=fn.batch(rows)
    if totals[4] <= totals[3]:
        raise ValueError("The confirmed placement probe must increase the reward.")
    if totals[2] <= totals[0] and totals[3] <= totals[0]:
        raise ValueError("The task shaping probe failed to reward grasping or target progress over idle.")
    if hardened:
        if totals[1]>=totals[0]:
            raise ValueError("The hardened reward failed the independent first-contact probe.")
        contact_drop = totals[0] - totals[1]
        shaping_gain = max(totals[2] - totals[0], totals[3] - totals[0], 0.0)
        if shaping_gain <= 0.1 or contact_drop > 5.0 * shaping_gain:
            raise ValueError("The hardened reward collapsed task shaping relative to the contact penalty.")
    return {"totals":totals,"components":parts}


def request_message(body,key):
    req=request.Request("https://api.anthropic.com/v1/messages",data=json.dumps(body).encode(),
                        headers={"Content-Type":"application/json","x-api-key":key,"anthropic-version":"2026-10-21"})
    try:
        with request.urlopen(req,timeout=300) as response:
            return json.load(response)
    except error.HTTPError as exc:
        detail=exc.read(1200).decode(errors="replace").replace(key,"[redacted]")
        raise RuntimeError(f"Anthropic HTTP {exc.code}. {detail}") from None


def generate(slot, kind, position, prior, config, key, send=request_message):
    slot=Path(slot)
    slot.mkdir(parents=True,exist_ok=True)
    built=messages(kind,position,prior)
    body=dict(built,model=config["provider_model"],max_tokens=config["max_output_tokens"],
              output_config={"effort":config["effort"]})
    base_fingerprint=digest(json.dumps(body,sort_keys=True))
    accepted=read(slot/"accepted.json")
    if accepted:
        if accepted.get("base_prompt_sha256",accepted["prompt_sha256"])!=base_fingerprint or digest(accepted["code"])!=accepted["code_sha256"]:
            raise ValueError("The saved reward or prompt changed. Check the study records.")
        probe(accepted["code"],kind=="harden")
        code_file=slot/"reward.py"
        if not code_file.is_file() or code_file.read_text()!=accepted["code"]:
            atomic(code_file,accepted["code"])
        pending=slot/"pending_reply.json"
        if pending.is_file() and read(pending)["prompt_sha256"]==accepted["prompt_sha256"]:
            pending.replace(slot/("attempt_"+uuid4().hex+".json"))
        return accepted
    reply_file=slot/"pending_reply.json"
    attempt=read(reply_file)
    if attempt is not None:
        if attempt.get("base_prompt_sha256",attempt["prompt_sha256"])!=base_fingerprint:
            raise ValueError("A pending reply belongs to a different base prompt.")
        body=attempt.get("request",body)
    else:
        previous=read(slot/"last_rejection.json")
        if previous and previous["base_prompt_sha256"]==base_fingerprint:
            body["messages"][-1]["content"] += ("\nThe previous attempt for this slot failed local validation. "
                                              "Return one complete function within the supported interface. "
                                              "Diagnostic: "+previous["diagnostic"])
    fingerprint=digest(json.dumps(body,sort_keys=True))
    save(slot/"request.json",body)
    if attempt is None:
        if not key:
            raise ValueError("A local Anthropic key is needed for the next missing reward.")
        reply=send(body,key)
        attempt={"time":utc(),"base_prompt_sha256":base_fingerprint,"prompt_sha256":fingerprint,"request":body,"reply":reply}
        save(reply_file,attempt)
    if attempt["prompt_sha256"]!=fingerprint:
        raise ValueError("Saved response and requested prompt differ.")
    reply=attempt["reply"]
    history=slot/("attempt_"+uuid4().hex+".json")
    try:
        if reply.get("model")!=config["provider_model"] or reply.get("stop_reason")!="end_turn":
            raise ValueError("Incomplete or mismatched provider reply. Stop reason "+str(reply.get("stop_reason")))
        text="\n".join(b["text"] for b in reply.get("content",[]) if b.get("type")=="text")
        code=extract_function(text)
        if prior and digest(code)==digest(prior["code"]) and kind=="harden":
            raise ValueError("The hardened reward was identical to A.")
        checks=probe(code, kind=="harden")
    except Exception as exc:
        diagnostic=(str(exc).strip() or type(exc).__name__)[:500]
        save(slot/"last_rejection.json",{"base_prompt_sha256":base_fingerprint,"diagnostic":diagnostic})
        save(reply_file,dict(attempt,validation_error=diagnostic))
        reply_file.replace(history)
        raise ValueError(f"Reward {position} could not be accepted. {exc} The attempt is saved. A manual retry requests this slot again.") from None
    accepted=dict(code=code,code_sha256=digest(code),base_prompt_sha256=base_fingerprint,prompt_sha256=fingerprint,model=reply["model"],
                  provider_id=reply.get("id"),usage=reply.get("usage"),probes=checks)
    save(slot/"accepted.json",accepted)
    atomic(slot/"reward.py",code)
    reply_file.replace(history)
    return accepted
