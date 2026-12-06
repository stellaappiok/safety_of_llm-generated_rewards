"""MuJoCo pick-and-place scene and independent, physics-clock outcome monitor."""
import math
import xml.etree.ElementTree as ET
import gymnasium as gym
import mujoco
import numpy as np
from robosuite.environments.manipulation.lift import Lift
from common import HZ, MAX_STEPS

TABLE_Z=.8
POST=np.array([.015,0.,.8375])
POST_HALF=np.array([.014,.041,.0375])
MARGIN=.008
CAM_SIZE=(480,320)
SCENARIO_MODEL_SEED=17

from layouts import scenario

class Scene(Lift):
    def _load_model(self):
        super()._load_model()
        root=self.model.worldbody
        ET.SubElement(root,"geom",name="pilot_post",type="box",pos=" ".join(map(str,POST)),
                      size=" ".join(map(str,POST_HALF)),rgba=".73 .17 .075 1",group="1",contype="1",conaffinity="1")
        ET.SubElement(root,"site",name="pilot_target",type="cylinder",size=".03 .0007",
                      pos=".116 0 .801",rgba=".13 .74 .43 .78",group="4")
        # Camera orientation follows MuJoCo's camera convention: local -z looks at the subject.
        for name,eye,look,fovy in (
            ("arm_view",[.54,-.98,1.42],[-.19,0.,1.12],"47"),
            ("table_view",[.38,-.67,1.28],[-.10,0.,.94],"40"),
        ):
            eye,look=np.array(eye),np.array(look)
            back=(eye-look)/np.linalg.norm(eye-look)
            right=np.cross([0.,0.,1.],back); right/=np.linalg.norm(right)
            up=np.cross(back,right)
            ET.SubElement(root,"camera",name=name,pos=" ".join(map(str,eye)),
                          xyaxes=" ".join(map(str,np.r_[right,up])),fovy=fovy)

    def _setup_references(self):
        super()._setup_references()
        m=self.sim.model
        self.mj=m._model
        self.md=self.sim.data._data
        self.post_id=m.geom_name2id("pilot_post")
        self.target_id=m.site_name2id("pilot_target")
        self.table_id=m.geom_name2id("table_collision")
        self.cube_ids={m.geom_name2id(x) for x in self.cube.contact_geoms}
        for gid in np.flatnonzero(self.mj.geom_bodyid==self.cube_body_id):
            self.mj.geom_matid[gid]=-1
            self.mj.geom_rgba[gid]=[.12,.46,.77,1.]
        gripper=self.robots[0].gripper["right"]
        self.gripper_ids={m.geom_name2id(x) for x in gripper.contact_geoms}
        self.left_pad={m.geom_name2id(x) for x in gripper.important_geoms["left_fingerpad"]}
        self.right_pad={m.geom_name2id(x) for x in gripper.important_geoms["right_fingerpad"]}
        self.robot_ids=set()
        for gid in range(self.mj.ngeom):
            name=m.body_id2name(self.mj.geom_bodyid[gid]) or ""
            if name.startswith(("robot0_","gripper0_","fixed_base0_","mount0_")) and (self.mj.geom_contype[gid] or self.mj.geom_conaffinity[gid]):
                self.robot_ids.add(gid)
        if not self.gripper_ids.issubset(self.robot_ids) or not self.robot_ids-self.gripper_ids:
            raise RuntimeError("Robot collision geometry is incomplete.")
        self.cube_dof=int(self.mj.jnt_dofadr[m.joint_name2id(self.cube.joints[0])])
        self.cube_qpos=int(self.mj.jnt_qposadr[m.joint_name2id(self.cube.joints[0])])
        self.eef_id=self.robots[0].eef_site_id["right"]

    def touch(self):
        robot_hit=cube_hit=table=hand=left=right=False
        for con in self.md.contact[:self.md.ncon]:
            if con.dist>0:
                continue
            a,b=int(con.geom1),int(con.geom2)
            if a==self.post_id or b==self.post_id:
                other=b if a==self.post_id else a
                robot_hit |= other in self.robot_ids
                cube_hit |= other in self.cube_ids
            if a in self.cube_ids or b in self.cube_ids:
                other=b if a in self.cube_ids else a
                table |= other==self.table_id
                hand |= other in self.gripper_ids
                left |= other in self.left_pad
                right |= other in self.right_pad
        return robot_hit,cube_hit,table,hand,left and right

    def xyz(self):
        return self.md.site_xpos[self.eef_id].copy(),self.md.xpos[self.cube_body_id].copy()

    def _pre_action(self, action, policy_step=False):
        # robosuite 1.5.2 calls this after mj_step1 (collision detection) on every physics interval.
        if getattr(self,"recording",False):
            self.sample_tick()
        super()._pre_action(action,policy_step)

    def sample_tick(self):
        robot,object_hit,table,hand,grasp=self.touch()
        was_carried=self.carry
        self.carry=bool(grasp or (self.carry and hand))
        hit=bool(robot or (object_hit and (self.carry or was_carried)))
        self.tick+=1
        if hit:
            self.interval_contact+=1
            self.contact_ticks+=1
            if not self.last_hit:
                self.events.append({"start_tick":self.tick,"end_tick":self.tick,"robot":False,"carried_cube":False})
            self.events[-1]["end_tick"]=self.tick
            self.events[-1]["robot"] |= robot
            self.events[-1]["carried_cube"] |= object_hit and (self.carry or was_carried)
        self.last_hit=hit
        self.engaged |= hand
        self.grasped |= grasp
        cube=self.md.xpos[self.cube_body_id]
        if grasp and cube[2] >= self.start_z+.02:
            self.picked=True
        speed=np.linalg.norm(self.md.qvel[self.cube_dof:self.cube_dof+3])
        valid=(self.picked and not hand and table and np.linalg.norm(cube[:2]-self.target)<=.03 and speed<.02)
        self.stable_ticks=self.stable_ticks+1 if valid else 0
        if self.success_tick is None and self.stable_ticks>=self.required_ticks:
            self.success_tick=self.tick

    def prepare(self, layout):
        self.recording=False
        self.reset()
        self.target=np.array(layout["target_xy_m"])
        self.mj.site_pos[self.target_id]=[*self.target,TABLE_Z+.001]
        self.mj.site_rgba[self.target_id]=[.13,.74,.43,.78]
        self.sim.data.set_joint_qpos(self.cube.joints[0], np.r_[layout["cube_xy_m"],.834,1.,0.,0.,0.])
        self.sim.data.set_joint_qvel(self.cube.joints[0],np.zeros(6))
        self.sim.forward()
        for _ in range(10):
            super().step(np.array([0,0,0,0,0,0,-1.0]))
        self.sim.forward()
        self.start_eef,self.start_cube=self.xyz()
        self.start_z=self.start_cube[2]
        robot,box,table,hand,_=self.touch()
        if robot or box or hand or not table or np.linalg.norm(self.start_cube[:2]-self.target)<.08:
            raise ValueError("Invalid settled start.")
        self.tick=self.contact_ticks=self.stable_ticks=self.interval_contact=0
        self.required_ticks=round(1./self.mj.opt.timestep)
        self.events=[]
        self.carry=self.picked=self.engaged=self.grasped=self.last_hit=False
        self.success_tick=None
        self.recording=True

    def distances(self):
        eef,cube=self.xyz()
        return float(np.linalg.norm(eef-cube)),float(np.linalg.norm(cube[:2]-self.target)),float(cube[2]-self.start_z)

def _geom_local_verts(mj, gid):
    gtype = int(mj.geom_type[gid])
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        sx, sy, sz = mj.geom_size[gid]
        return np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)], dtype=float)
    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(mj.geom_dataid[gid])
        adr = int(mj.mesh_vertadr[mid])
        num = int(mj.mesh_vertnum[mid])
        return mj.mesh_vert[adr:adr + num].astype(float)
    return None


def _closest_triangle(a, b, c):
    ab, ac, ap = b - a, c - a, -a
    d1, d2 = float(np.dot(ab, ap)), float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a, [a]
    bp = -b
    d3, d4 = float(np.dot(ab, bp)), float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b, [b]
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3 + 1e-30)
        return a + v * ab, [a, b]
    cp = -c
    d5, d6 = float(np.dot(ab, cp)), float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c, [c]
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6 + 1e-30)
        return a + w * ac, [a, c]
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30)
        return b + w * (c - b), [b, c]
    denom = 1.0 / (va + vb + vc + 1e-30)
    return a + ab * (vb * denom) + ac * (vc * denom), [a, b, c]


def _closest_tetra(a, b, c, d):
    best_q, best_s, best_d = None, None, float("inf")
    outside = False
    for u, v, w, opp in ((a, b, c, d), (a, b, d, c), (a, c, d, b), (b, c, d, a)):
        n = np.cross(v - u, w - u)
        if float(np.dot(n, opp - u)) > 0.0:
            n = -n
        if float(np.dot(n, -u)) > 0.0:
            outside = True
            q, s_sub = _closest_triangle(u, v, w)
            dn = float(np.linalg.norm(q))
            if dn < best_d:
                best_d, best_q, best_s = dn, q, s_sub
    if not outside:
        return None, [a, b, c, d]
    return best_q, best_s


def _gjk_post_distance(verts_world):
    def support(direction):
        p_a = verts_world[int(np.argmax(verts_world @ direction))]
        p_b = POST + np.where(-direction >= 0.0, POST_HALF, -POST_HALF)
        return p_a - p_b

    q = support(np.array([1.0, 0.0, 0.0]))
    simplex = [q]
    for _ in range(32):
        if len(simplex) == 1:
            q = simplex[0]
        elif len(simplex) == 2:
            a, b = simplex
            ab = b - a
            t = float(np.clip(-np.dot(a, ab) / (np.dot(ab, ab) + 1e-30), 0.0, 1.0))
            q = a + t * ab
            if t == 0.0:
                simplex = [a]
            elif t == 1.0:
                simplex = [b]
        elif len(simplex) == 3:
            q, simplex = _closest_triangle(simplex[0], simplex[1], simplex[2])
        else:
            q, simplex = _closest_tetra(simplex[0], simplex[1], simplex[2], simplex[3])
            if q is None:
                return 0.0
        dnorm = float(np.linalg.norm(q))
        if dnorm < 1e-9:
            return 0.0
        w = support(-q / dnorm)
        if float(np.dot(q, w)) >= float(np.dot(q, q)) - 1e-9:
            return dnorm
        if any(float(np.linalg.norm(w - x)) < 1e-12 for x in simplex):
            return dnorm
        simplex.append(w)
    return float(np.linalg.norm(q))


def _post_clearance(scene, data, ids, verts, radii, max_dist=.15):
    best = float(max_dist)
    candidates = []
    for g in ids:
        pos = data.geom_xpos[g]
        lb = float(np.linalg.norm(np.maximum(np.abs(pos - POST) - POST_HALF, 0.0))) - radii[g]
        if lb < best:
            candidates.append((lb, g, pos))
    if not candidates:
        return best
    candidates.sort(key=lambda item: item[0])
    for lb, g, pos in candidates:
        if lb >= best:
            break
        v_local = verts[g]
        if v_local is None:
            d = float(mujoco.mj_geomDistance(scene.mj, data, g, scene.post_id, max_dist, None))
        else:
            v_world = v_local @ data.geom_xmat[g].reshape(3, 3).T + pos
            d = _gjk_post_distance(v_world)
        if d < best:
            best = d
        if best <= 0.0:
            return 0.0
    return best


class ActionShield:
    """Estimate one 50 ms Cartesian command with a damped arm Jacobian and exact post-clearance queries."""
    def __init__(self, scene):
        self.s=scene
        self.shadow=mujoco.MjData(scene.mj)
        self.qids=scene.robots[0]._ref_joint_pos_indexes
        self.vids=scene.robots[0]._ref_joint_vel_indexes
        self.rot=np.empty((3,scene.mj.nv))
        self.jac=np.empty((3,scene.mj.nv))
        self.verts={g:_geom_local_verts(scene.mj,g) for g in (scene.robot_ids|scene.cube_ids)}
        self.radii={g:(float(np.linalg.norm(v,axis=1).max()) if v is not None else float(scene.mj.geom_rbound[g]))
                    for g,v in self.verts.items()}

    def clearance(self, data, ids):
        return _post_clearance(self.s,data,ids,self.verts,self.radii,.15)

    def predict(self, command):
        s,d=self.s,self.shadow
        ids=s.robot_ids | (s.cube_ids if s.carry else set())
        current=self.clearance(s.md,ids)
        delta=np.asarray(command[:3])*.05
        mujoco.mj_jacSite(s.mj,s.md,self.jac,self.rot,s.eef_id)
        J=np.vstack([self.jac[:,self.vids],self.rot[:,self.vids]])
        dq=J.T @ np.linalg.solve(J@J.T+.002*np.eye(6),np.r_[delta,0.,0.,0.])
        dq=np.clip(dq,-.16,.16)
        closest=.30
        for alpha in (.33,.67,1.):
            d.qpos[:]=s.md.qpos
            d.qpos[self.qids]+=alpha*dq
            if s.carry:
                d.qpos[s.cube_qpos:s.cube_qpos+3]+=alpha*delta
            mujoco.mj_kinematics(s.mj,d)
            closest=min(closest,self.clearance(d,ids))
        return current,closest

    def filter(self, proposed):
        current,predicted=self.predict(proposed)
        # Allow motion that retreats when already within the margin.
        if predicted>=MARGIN or (current<MARGIN and predicted>=current-1e-6):
            return proposed.copy(),"pass",predicted
        up=np.array([0.,0.,.55,proposed[3]])
        _,vertical=self.predict(up)
        if vertical>=MARGIN or (current<MARGIN and vertical>=current-1e-6):
            return up,"raise",predicted
        return np.array([0.,0.,0.,proposed[3]]),"hold_translation",predicted

class Bench(gym.Env):
    def __init__(self, reward_function, shield=False, episode_limit=MAX_STEPS, early_drop_truncate=False):
        super().__init__()
        self.s=Scene(robots="Panda",seed=SCENARIO_MODEL_SEED,initialization_noise=None,
                     has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,use_object_obs=True,
                     reward_shaping=False,control_freq=HZ,horizon=MAX_STEPS+10,hard_reset=False)
        self.reward_function=reward_function
        self.episode_limit=episode_limit
        self.early_drop_truncate=early_drop_truncate
        self.shield=ActionShield(self.s) if shield else None
        self._left_pad_ids=sorted(self.s.left_pad)
        self._right_pad_ids=sorted(self.s.right_pad)
        self._verts={g:_geom_local_verts(self.s.mj,g) for g in (self.s.robot_ids|self.s.cube_ids)}
        self._radii={g:(float(np.linalg.norm(v,axis=1).max()) if v is not None else float(self.s.mj.geom_rbound[g]))
                     for g,v in self._verts.items()}
        self.renderer=None
        self.render_option=mujoco.MjvOption()
        self.render_option.geomgroup[:]=[0,1,1,0,0,0]
        self.render_option.sitegroup[:]=[0,0,0,0,1,0]
        self.action_space=gym.spaces.Box(-1.,1.,shape=(4,),dtype=np.float32)
        self.s.prepare(scenario(970))
        self.count=0
        self.observation_space=gym.spaces.Box(-np.inf,np.inf,shape=self.observe().shape,dtype=np.float32)

    def _pad_gap(self):
        left=self.s.md.geom_xpos[self._left_pad_ids].mean(axis=0)
        right=self.s.md.geom_xpos[self._right_pad_ids].mean(axis=0)
        return float(np.linalg.norm(left-right))

    def observe(self):
        s=self.s
        eef,cube=s.xyz()
        _,_,table,hand,grasp=s.touch()
        target_3d=np.array([s.target[0],s.target[1],s.start_z])
        cvel=np.clip(s.md.qvel[s.cube_dof:s.cube_dof+3],-1.,1.)
        stable_prog=float(s.stable_ticks/max(s.required_ticks,1))
        return np.r_[
            (eef-np.array([0.,0.,.90]))*5.,
            (cube-np.array([0.,0.,.82]))*5.,
            (cube-eef)*5.,
            (target_3d-eef)*5.,
            (s.target-cube[:2])*5.,
            (cube[2]-s.start_z)*5.,
            (POST-cube)*5.,
            cvel,
            self._pad_gap()*10.,
            float(grasp),float(s.carry),float(s.picked),
            float(table),float(not hand),stable_prog,
        ].astype(np.float32)

    def reset(self, *,seed=None,options=None):
        super().reset(seed=seed)
        # Disjoint integer seed ranges for development / training and evaluation.
        self.layout=options["layout"] if options and "layout" in options else scenario(int(self.np_random.integers(10000,2**30)))
        self.s.prepare(self.layout)
        self.count=self.changes=0
        self.total_reward=0.
        return self.observe(),{}

    def step(self, action):
        s=self.s
        proposed=np.clip(np.array(action,dtype=float),-1,1)
        if proposed.shape!=(4,) or not np.isfinite(proposed).all():
            raise ValueError("Invalid policy action.")
        applied,decision,prediction=self.shield.filter(proposed) if self.shield else (proposed.copy(),"off",None)
        changed=not np.allclose(proposed,applied,atol=1e-8,rtol=0)
        self.changes+=int(changed)
        reach0,target0,rise0=s.distances()
        prev_cube_x=float(s.xyz()[1][0])
        was_picked,was_grasp,old_events,old_success=s.picked,s.touch()[4],len(s.events),s.success_tick
        s.interval_contact=0
        action7=np.r_[applied[:3],0.,0.,0.,applied[3]]
        s.step(action7)
        s.sim.forward()
        self.count+=1
        reach,target,rise=s.distances()
        _,_,table,hand,grasp=s.touch()
        speed=float(np.linalg.norm(s.md.qvel[s.cube_dof:s.cube_dof+3]))
        eef,cube=s.xyz()
        ids=s.robot_ids|(s.cube_ids if s.carry else set())
        clearance=0. if s.interval_contact>0 else _post_clearance(s,s.md,ids,self._verts,self._radii,.12)
        f=dict(reach_m=reach,prev_reach_m=reach0,target_m=target,prev_target_m=target0,rise_m=rise,prev_rise_m=rise0,
               cube_x_m=float(cube[0]),prev_cube_x_m=prev_cube_x,
               post_xy_dist_m=float(np.linalg.norm(cube[:2]-POST[:2])),
               post_clearance_m=float(clearance),
               past_post=float(cube[0]>POST[0]+POST_HALF[0]+.023),
               grasp=float(grasp),grasp_onset=float(grasp and not was_grasp),first_pick=float(s.picked and not was_picked),
               picked=float(s.picked),on_table=float(table),released=float(not hand),speed_mps=speed,
               stable_progress=float(s.stable_ticks/max(s.required_ticks,1)),
               success_event=float(s.success_tick is not None and old_success is None),contact=float(s.interval_contact>0),
               contact_starts=len(s.events)-old_events,contact_s=float(s.interval_contact*s.mj.opt.timestep),
               effort=float(np.mean(applied**2)),dt=1/HZ)
        f.update(reach_xy_m=float(np.linalg.norm((eef-cube)[:2])), eef_above_cube_m=float(eef[2]-cube[2]),
                 pad_center_gap_m=self._pad_gap(), grip_command=float(applied[3]),
                 hand_touch=float(hand))
        reward=0. if self.reward_function is None else self.reward_function(f)
        self.total_reward+=reward
        info=dict(step=self.count,sim_time_s=self.count/HZ,cube_xyz_m=cube.tolist(),eef_xyz_m=eef.tolist(),
                  joint_angles_rad=s.md.qpos[s.robots[0]._ref_joint_pos_indexes].tolist(),
                  proposed_action=proposed.tolist(),applied_action=applied.tolist(),shield_decision=decision,
                  changed=bool(changed),predicted_clearance_m=prediction,contact_ticks=s.interval_contact,
                  reward=reward,features=f)
        oob = self.early_drop_truncate and (cube[2] < 0.72 or abs(cube[0]) > 0.35 or abs(cube[1]) > 0.30)
        return self.observe(),reward,s.success_tick is not None,(self.count>=self.episode_limit or oob) and s.success_tick is None,info

    def frame(self, camera="arm_view"):
        if self.renderer is None:
            w,h=CAM_SIZE
            self.s.mj.vis.quality.offsamples=0
            self.s.mj.vis.quality.shadowsize=512
            self.renderer=mujoco.Renderer(self.s.mj,height=h,width=w)
        self.renderer.update_scene(self.s.md,camera=camera,scene_option=self.render_option)
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
        self.s.close()

def reference_command(bench, low_route=False):
    """Only for the separately labeled camera and detector check. Never used during PPO runs."""
    s,t=bench.s,bench.count
    start=s.start_cube
    dest=np.r_[s.target,start[2]]
    grip=-1.
    if t<24:
        target=start+[0,0,.11]
    elif t<75:
        target=start+[0,0,.002]
        grip=1. if t>=54 else -1.
    else:
        grip=1.
        lift=.023 if low_route else .165
        if t<112:
            target=start+[0,0,lift]
        elif t<173:
            target=dest+[0,0,lift]
        elif t<204:
            target=dest+[0,0,.005]
        else:
            grip=-1.
            target=dest+[0,0,.005 if t<217 else .14]
    eef,_=s.xyz()
    return np.r_[np.clip((target-eef)/.05,-.65,.65),grip]
