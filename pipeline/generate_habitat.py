#!/usr/bin/env python3
"""Coverage-driven single-scene HSSD dataset builder for Habitat-Sim 0.3.3.

The script deliberately separates the human-navigable base path, camera optical
poses, the high-quality observation pool, and sparse model inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import time

import habitat_sim
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def sensor(uuid, sensor_type, camera):
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = uuid
    spec.sensor_type = sensor_type
    spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    spec.resolution = [camera["height"], camera["width"]]
    spec.position = [0.0, camera["height_m"], 0.0]
    spec.hfov = float(camera["hfov_degrees"])
    spec.near = float(camera["near_m"])
    spec.far = float(camera["far_m"])
    return spec


def make_simulator(cfg, source: Path):
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_dataset_config_file = str(source / cfg["dataset_config"])
    sim_cfg.scene_id = str(source / "scenes" / f'{cfg["scene_id"]}.scene_instance.json')
    sim_cfg.gpu_device_id = int(cfg.get("gpu_device_id", 0))
    sim_cfg.enable_physics = True
    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.height = cfg["candidate_positions"]["navmesh_agent_height_m"]
    agent_cfg.radius = cfg["candidate_positions"]["navmesh_agent_radius_m"]
    camera = cfg["camera"]
    agent_cfg.sensor_specifications = [
        sensor("rgb", habitat_sim.SensorType.COLOR, camera),
        sensor("depth", habitat_sim.SensorType.DEPTH, camera),
        sensor("semantic", habitat_sim.SensorType.SEMANTIC, camera),
    ]
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-12)


def rotation_from_forward(forward):
    """World-from-camera rotation; local camera forward is -Z."""
    forward = normalize(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    if np.linalg.norm(right) < 1e-8:
        right = np.array([1.0, 0.0, 0.0])
    right = normalize(right)
    up = normalize(np.cross(right, forward))
    return np.column_stack([right, up, -forward])


def matrix_to_quaternion_wxyz(m):
    m = np.asarray(m, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = normalize([w, x, y, z])
    return q


def q_to_rotation(q):
    w, x, y, z = normalize(q)
    return np.array([
        [1 - 2 * (y*y + z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ])


def slerp(q0, q1, t):
    q0, q1 = normalize(q0), normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        return normalize(q0 + t * (q1 - q0))
    theta = math.acos(np.clip(dot, -1.0, 1.0))
    return math.sin((1-t)*theta)/math.sin(theta)*q0 + math.sin(t*theta)/math.sin(theta)*q1


def quaternion_angle_degrees(q0, q1):
    return math.degrees(2 * math.acos(np.clip(abs(float(np.dot(normalize(q0), normalize(q1)))), -1, 1)))


def set_camera_pose(sim, base, eye, q):
    state = habitat_sim.AgentState()
    state.position = np.asarray(base, dtype=np.float32)
    state.rotation = np.quaternion(1, 0, 0, 0)
    pose = habitat_sim.SixDOFPose(position=np.asarray(eye, dtype=np.float32), rotation=np.quaternion(*map(float, q)))
    state.sensor_states = {name: pose for name in ("rgb", "depth", "semantic")}
    sim.get_agent(0).set_state(state, reset_sensors=False, infer_sensor_states=False)


def intrinsics(camera):
    fx = camera["width"] / (2 * math.tan(math.radians(camera["hfov_degrees"]) / 2))
    return np.array([[fx, 0, camera["width"]/2], [0, fx, camera["height"]/2], [0, 0, 1]], dtype=float)


def geometric_labels(points, eye, rotation, cfg):
    camera = cfg["camera"]
    viscfg = cfg["visibility"]
    xyz = np.asarray([p["position_world"] for p in points], dtype=float)
    normals = np.asarray([p["normal_world"] for p in points], dtype=float)
    pc = (rotation.T @ (xyz - eye).T).T
    depth = -pc[:, 2]
    k = intrinsics(camera)
    pixels = np.full((len(points), 2), np.nan)
    front = depth > 1e-6
    pixels[front, 0] = k[0,0] * pc[front,0] / depth[front] + k[0,2]
    pixels[front, 1] = -k[1,1] * pc[front,1] / depth[front] + k[1,2]
    margin = viscfg["border_margin_pixels"]
    inside = front & (pixels[:,0] >= margin) & (pixels[:,0] < camera["width"]-margin) & (pixels[:,1] >= margin) & (pixels[:,1] < camera["height"]-margin)
    distances = np.linalg.norm(xyz-eye, axis=1)
    view = (eye-xyz) / np.maximum(distances[:,None], 1e-9)
    normal_ok = np.sum(normals*view, axis=1) >= math.cos(math.radians(viscfg["maximum_normal_view_angle_degrees"]))
    distance_ok = (distances >= viscfg["minimum_distance_m"]) & (distances <= viscfg["maximum_distance_m"])
    keep = inside & normal_ok & distance_ok
    return pixels, depth, distances, keep


def rendered_visibility(points, eye, rotation, depth_image, semantic, cfg, semantic_field="semantic_instance_id"):
    pixels, depths, distances, geometric = geometric_labels(points, eye, rotation, cfg)
    vcfg = cfg["visibility"]
    height, width = depth_image.shape
    labels = []
    for i, point in enumerate(points):
        reason = None
        if not np.isfinite(pixels[i]).all() or depths[i] <= 0:
            reason = "behind_camera"
        elif not geometric[i]:
            u, v = pixels[i]
            margin = vcfg["border_margin_pixels"]
            if not (margin <= u < width-margin and margin <= v < height-margin): reason = "outside_or_border_margin"
            elif not (vcfg["minimum_distance_m"] <= distances[i] <= vcfg["maximum_distance_m"]): reason = "distance"
            else: reason = "back_facing"
        visible = False
        depth_error = None
        semantic_value = None
        if reason is None:
            u, v = int(round(pixels[i,0])), int(round(pixels[i,1]))
            r = vcfg["pixel_neighborhood_radius"]
            x0, x1, y0, y1 = max(0,u-r), min(width,u+r+1), max(0,v-r), min(height,v+r+1)
            d = np.asarray(depth_image[y0:y1,x0:x1], dtype=float)
            s = np.asarray(semantic[y0:y1,x0:x1], dtype=int)
            valid = np.isfinite(d) & (d > 0)
            if not np.any(valid):
                reason = "invalid_depth"
            else:
                errors = np.abs(d-depths[i]); depth_error = float(np.min(errors[valid]))
                tol = max(vcfg["depth_absolute_tolerance_m"], vcfg["depth_relative_tolerance"]*float(depths[i]))
                expected = int(point[semantic_field])
                semantic_value = int(semantic[min(max(v,0),height-1),min(max(u,0),width-1)])
                matching = valid & (errors <= tol) & (s == expected)
                if np.any(matching): visible = True
                elif depth_error > tol: reason = "occluded"
                else: reason = "instance_or_class_mismatch"
        labels.append({
            "point_id": point["point_id"], "object_id": point["object_id"],
            "semantic_id": int(point.get("semantic_id",0)), "semantic_instance_id":int(point.get("semantic_instance_id",point.get("semantic_id",0))), "pixel": pixels[i].tolist() if np.isfinite(pixels[i]).all() else None,
            "camera_depth_m": float(depths[i]), "distance_m": float(distances[i]),
            "depth_error_m": depth_error, "semantic_pixel_value": semantic_value,
            "visible": visible, "reason": None if visible else reason,
        })
    return labels


def load_navmesh(sim, output: Path, cfg):
    navdir = output / "navmesh"; navdir.mkdir(parents=True, exist_ok=True)
    ncfg=cfg["candidate_positions"]
    navpath = navdir / f'{cfg["scene_id"]}_static_r{ncfg["navmesh_revision"]}.navmesh'
    metapath=navpath.with_suffix('.settings.json')
    expected={"scene_id":cfg["scene_id"],"revision":ncfg["navmesh_revision"],"agent_height_m":ncfg["navmesh_agent_height_m"],"agent_radius_m":ncfg["navmesh_agent_radius_m"],"include_static_objects":bool(ncfg["include_static_objects"])}
    cached=read_json(metapath) if metapath.is_file() else None
    loaded = navpath.is_file() and cached==expected and bool(sim.pathfinder.load_nav_mesh(str(navpath)))
    generated = False
    if not loaded:
        settings = habitat_sim.NavMeshSettings(); settings.set_defaults()
        settings.agent_height = cfg["candidate_positions"]["navmesh_agent_height_m"]
        settings.agent_radius = cfg["candidate_positions"]["navmesh_agent_radius_m"]
        settings.include_static_objects = bool(cfg["candidate_positions"]["include_static_objects"])
        loaded = bool(sim.recompute_navmesh(sim.pathfinder, settings))
        if loaded:
            generated = bool(sim.pathfinder.save_nav_mesh(str(navpath)))
            if generated: write_json(metapath,expected)
    if not sim.pathfinder.is_loaded: raise RuntimeError("navmesh unavailable")
    areas = [float(sim.pathfinder.island_area(i)) for i in range(sim.pathfinder.num_islands)]
    main_island = int(np.argmax(areas))
    return navpath, loaded, generated, areas, main_island


def sample_bases(pathfinder, cfg, main_island, rng):
    target = cfg["candidate_positions"]["maximum_positions"]
    spacing = cfg["candidate_positions"]["global_spacing_m"]
    bases = []
    for _ in range(target * 100):
        p = np.asarray(pathfinder.get_random_navigable_point(100, main_island), dtype=float)
        if not np.isfinite(p).all(): continue
        if bases and min(np.linalg.norm((p-np.asarray(x))[[0,2]]) for x in bases) < spacing: continue
        bases.append(p.tolist())
        if len(bases) >= target: break
    return bases


def enumerate_pose_candidates(bases, points, cfg):
    poses = []
    height = cfg["camera"]["height_m"]
    for base_id, base in enumerate(bases):
        eye = np.asarray(base) + [0, height, 0]
        for yaw in np.arange(0, 360, cfg["camera"]["yaw_step_degrees"]):
            for pitch in cfg["camera"]["pitch_candidates_degrees"]:
                yr, pr = math.radians(yaw), math.radians(pitch)
                forward = np.array([math.sin(yr)*math.cos(pr), math.sin(pr), -math.cos(yr)*math.cos(pr)])
                rotation = rotation_from_forward(forward)
                _, _, _, keep = geometric_labels(points, eye, rotation, cfg)
                score = int(np.sum(keep))
                if score:
                    poses.append({"base_id":base_id,"base":list(map(float,base)),"eye":eye.tolist(),"yaw_degrees":float(yaw),"pitch_degrees":float(pitch),"q_wxyz":matrix_to_quaternion_wxyz(rotation).tolist(),"geometric_score":score})
    poses.sort(key=lambda x:(-x["geometric_score"],x["base_id"],x["yaw_degrees"],x["pitch_degrees"]))
    selected=[]; per_base=Counter()
    for pose in poses:
        if per_base[pose["base_id"]] >= 3: continue
        selected.append(pose); per_base[pose["base_id"]]+=1
        if len(selected)>=cfg["candidate_positions"]["maximum_render_candidates"]: break
    for i,p in enumerate(selected): p["candidate_pose_id"]=i
    return selected


def has_multiview(point, pose_ids, poses, vcfg):
    if len(pose_ids) < vcfg["minimum_observations"]: return False
    xyz = np.asarray(point["position_world"], dtype=float)
    for a,b in itertools.combinations(pose_ids,2):
        ea,eb=np.asarray(poses[a]["eye"]),np.asarray(poses[b]["eye"])
        baseline=float(np.linalg.norm(ea-eb))
        va,vb=normalize(ea-xyz),normalize(eb-xyz)
        angle=math.degrees(math.acos(np.clip(float(np.dot(va,vb)),-1,1)))
        if baseline>=vcfg["minimum_baseline_m"] and angle>=vcfg["minimum_ray_angle_degrees"]: return True
    return False


def balanced_points(qualified, point_views, budget, cfg, objects_by_id):
    ocfg=cfg["objects"];by_obj=defaultdict(list)
    for p in qualified:by_obj[p["object_id"]].append(p)
    ranked={};quota={};quality={};anchors={}
    for oid,items in by_obj.items():
        meta=objects_by_id[oid];diag=float(np.linalg.norm(meta["extent_m"]))
        q=1 if diag<ocfg["small_object_diagonal_m"] else 3 if diag>=ocfg["large_object_diagonal_m"] else 2
        quota[oid]=min(q,ocfg["maximum_points_per_object"]);quality[oid]=max(len(point_views[p["point_id"]]) for p in items);anchors[oid]=np.asarray(meta["anchor_world"],float)
        first=max(items,key=lambda p:(len(point_views[p["point_id"]]),p["point_id"]));selected=[first]
        spacing=float(np.clip(ocfg["minimum_point_spacing_fraction_of_diagonal"]*diag,ocfg["minimum_point_spacing_floor_m"],ocfg["minimum_point_spacing_ceiling_m"]))
        while len(selected)<quota[oid]:
            remaining=[p for p in items if p["point_id"] not in {x["point_id"] for x in selected}]
            scored=[]
            for p in remaining:
                distance=min(np.linalg.norm(np.asarray(p["position_world"])-np.asarray(x["position_world"])) for x in selected)
                if distance+1e-9<spacing:continue
                scored.append((distance,len(point_views[p["point_id"]]),p["point_id"],p))
            if not scored:break
            selected.append(max(scored,key=lambda x:(x[0],x[1],x[2]))[-1])
        ranked[oid]=selected;quota[oid]=len(selected)
    object_ids=[oid for oid in ranked if quota[oid]>0];selected_objects=[];category_objects=Counter();scene_span=max(np.linalg.norm(np.ptp(np.asarray(list(anchors.values()))[:,[0,2]],axis=0)),1e-6);max_quality=max(quality.values(),default=1)
    target_objects=min(ocfg["maximum_represented_objects"],max(ocfg["minimum_represented_objects"],math.ceil(budget/ocfg["target_points_per_object"])))
    while object_ids and len(selected_objects)<ocfg["maximum_represented_objects"]:
        candidates=[]
        for oid in object_ids:
            category=objects_by_id[oid]["semantic_category"]
            if category_objects[category]>=ocfg["maximum_objects_per_category"]:continue
            spatial=1.0 if not selected_objects else min(np.linalg.norm((anchors[oid]-anchors[x])[[0,2]]) for x in selected_objects)/scene_span
            score=.50*quality[oid]/max_quality+.35*min(spatial,1)+.15/(1+category_objects[category])
            candidates.append((score,oid))
        if not candidates:break
        oid=max(candidates)[1];selected_objects.append(oid);object_ids.remove(oid);category_objects[objects_by_id[oid]["semantic_category"]]+=1
        if len(selected_objects)>=target_objects and sum(quota[x] for x in selected_objects)>=budget:break
    chosen=[]
    for point_rank in range(ocfg["maximum_points_per_object"]):
        for oid in selected_objects:
            if point_rank<len(ranked[oid]):chosen.append(ranked[oid][point_rank])
            if len(chosen)>=budget:return chosen
    return chosen


def greedy_multicover(points, point_views, poses, max_poses):
    deficits={p["point_id"]:3 for p in points}; chosen=[]
    while any(v>0 for v in deficits.values()) and len(chosen)<max_poses:
        best=None; best_score=-1
        for pose_id in range(len(poses)):
            if pose_id in chosen: continue
            gain=sum(1 for pid,d in deficits.items() if d>0 and pose_id in point_views[pid])
            if chosen:
                minbase=min(np.linalg.norm(np.asarray(poses[pose_id]["eye"])-np.asarray(poses[j]["eye"])) for j in chosen)
            else: minbase=1.0
            score=gain+0.05*min(minbase,2)
            if score>best_score: best,best_score=pose_id,score
        if best is None or best_score<=0: break
        chosen.append(best)
        for pid in deficits:
            if best in point_views[pid] and deficits[pid]>0: deficits[pid]-=1
    return chosen, {pid:d for pid,d in deficits.items() if d>0}


def augment_for_multiview(points, pose_ids, point_views, poses, cfg):
    chosen=list(pose_ids)
    while len(chosen)<cfg["trajectory"]["maximum_keyframes_search"]:
        invalid=[p for p in points if not has_multiview(p,[i for i in chosen if i in point_views[p["point_id"]]],poses,cfg["visibility"])]
        if not invalid:return chosen,[]
        best=None;best_gain=0
        for candidate in range(len(poses)):
            if candidate in chosen:continue
            gain=sum(has_multiview(p,[i for i in chosen+[candidate] if i in point_views[p["point_id"]]],poses,cfg["visibility"]) for p in invalid)
            if gain>best_gain:best,best_gain=candidate,gain
        if best is None:break
        chosen.append(best)
    invalid=[p["point_id"] for p in points if not has_multiview(p,[i for i in chosen if i in point_views[p["point_id"]]],poses,cfg["visibility"])]
    return chosen,invalid


def optical_segment_clear(sim,a,b,radius):
    a,b=np.asarray(a,float),np.asarray(b,float);direction=b-a;length=float(np.linalg.norm(direction))
    if length<1e-6:return True,None
    direction/=length
    offsets=([0,0,0],[radius,0,0],[-radius,0,0],[0,radius,0],[0,-radius,0],[0,0,radius],[0,0,-radius])
    for offset in offsets:
        origin=(a+np.asarray(offset,float)).astype(np.float32)
        ray=habitat_sim.geo.Ray(origin,direction.astype(np.float32));result=sim.cast_ray(ray,length,0.0)
        hits=[float(h.ray_distance) for h in result.hits if float(h.ray_distance)>=0]
        if hits and min(hits)<length-0.01:return False,{"offset":offset,"hit_distance_m":min(hits),"segment_length_m":length}
    return True,None


def geodesic(pathfinder, start, end):
    path=habitat_sim.ShortestPath(); path.requested_start=np.asarray(start,dtype=np.float32); path.requested_end=np.asarray(end,dtype=np.float32)
    ok=bool(pathfinder.find_path(path))
    return ok,float(path.geodesic_distance) if ok else math.inf,[np.asarray(p,dtype=float).tolist() for p in path.points] if ok else []


def order_keyposes(pathfinder, pose_ids, poses):
    pose_ids=list(dict.fromkeys(pose_ids)); distances={}; polylines={}
    for a,b in itertools.combinations(pose_ids,2):
        ok,d,poly=geodesic(pathfinder,poses[a]["base"],poses[b]["base"])
        if not ok: raise RuntimeError("selected key poses are not continuously connected")
        distances[a,b]=distances[b,a]=d;polylines[a,b]=poly;polylines[b,a]=list(reversed(poly))
    def length(order): return sum(distances[a,b] for a,b in zip(order,order[1:]))
    routes=[]
    for start in pose_ids:
        remaining=set(pose_ids);remaining.remove(start);order=[start]
        while remaining:
            nxt=min(remaining,key=lambda j:distances[order[-1],j]);order.append(nxt);remaining.remove(nxt)
        routes.append(order)
    ordered=min(routes,key=length)
    improved=True
    while improved:
        improved=False;best_length=length(ordered)
        for i in range(1,len(ordered)-2):
            for j in range(i+1,len(ordered)-1):
                trial=ordered[:i]+list(reversed(ordered[i:j+1]))+ordered[j+1:]
                trial_length=length(trial)
                if trial_length+1e-6<best_length:
                    ordered=trial;best_length=trial_length;improved=True
    segments=[{"from":a,"to":b,"geodesic_distance_m":distances[a,b],"polyline":polylines[a,b]} for a,b in zip(ordered,ordered[1:])]
    return ordered,segments


def interpolate_trajectory(ordered, segments, poses, cfg):
    states=[]
    first=poses[ordered[0]]
    states.append({"state_id":0,"base":first["base"],"eye":first["eye"],"q_wxyz":first["q_wxyz"],"key_pose_id":ordered[0],"state_type":"keyframe"})
    step=cfg["trajectory"]["max_position_step_m"]; rotstep=cfg["trajectory"]["max_rotation_step_degrees"]
    for seg in segments:
        a,b=poses[seg["from"]],poses[seg["to"]]; poly=[np.asarray(x,float) for x in seg["polyline"]]
        lengths=[np.linalg.norm(y-x) for x,y in zip(poly,poly[1:])]; total=sum(lengths)
        n=max(1,math.ceil(total/step),math.ceil(quaternion_angle_degrees(a["q_wxyz"],b["q_wxyz"])/rotstep))
        cumulative=np.cumsum([0]+lengths)
        for k in range(1,n+1):
            t=k/n; target=t*total; idx=min(np.searchsorted(cumulative,target,side="right")-1,len(poly)-2)
            local=(target-cumulative[idx])/max(lengths[idx],1e-9); base=poly[idx]*(1-local)+poly[idx+1]*local
            q=slerp(a["q_wxyz"],b["q_wxyz"],t); eye=base+np.array([0,cfg["camera"]["height_m"],0])
            states.append({"state_id":len(states),"base":base.tolist(),"eye":eye.tolist(),"q_wxyz":q.tolist(),"key_pose_id":seg["to"] if k==n else None,"state_type":"keyframe" if k==n else "transition"})
    return states


def select_sparse_sets(keyframes, final_points, sequence_count, cfg):
    sizes=cfg["sparse_inputs"]["sizes"]; max_size=max(sizes)
    frame_sets={f["frame_id"]:{x["point_id"] for x in f["labels"] if x["visible"]} for f in keyframes}
    point_obj={p["point_id"]:p["object_id"] for p in final_points}
    rng=np.random.default_rng(cfg["seed"]+900)
    sequences=[];global_usage=Counter()
    for seq in range(sequence_count):
        ids=list(frame_sets); rng.shuffle(ids)
        pairs=[]
        for a,b in itertools.combinations(ids,2):
            shared=frame_sets[a]&frame_sets[b]
            objs={point_obj[x] for x in shared}
            baseline=np.linalg.norm(np.asarray(keyframes[a]["eye"])-np.asarray(keyframes[b]["eye"]))
            if len(shared)>=cfg["sparse_inputs"]["minimum_shared_points"] or len(objs)>=cfg["sparse_inputs"]["minimum_shared_objects"]:
                pairs.append((len(frame_sets[a]|frame_sets[b])+0.1*baseline+rng.random()*0.01,a,b))
        if not pairs: pairs=[(len(frame_sets[a]|frame_sets[b]),a,b) for a,b in itertools.combinations(ids,2)]
        pairs.sort(reverse=True)
        _,a,b=pairs[min(seq,len(pairs)-1)]; chosen=[a,b]; covered=frame_sets[a]|frame_sets[b]
        while len(chosen)<min(max_size,len(ids)):
            candidates=[]
            for j in ids:
                if j in chosen: continue
                overlaps=[len(frame_sets[j]&frame_sets[x]) for x in chosen]
                if max(overlaps,default=0)==0: continue
                gain=len(frame_sets[j]-covered)
                candidates.append((gain+0.05*max(overlaps)-2.0*global_usage[j]+rng.random()*0.01,j))
            if not candidates:
                candidates=[(len(frame_sets[j]-covered),j) for j in ids if j not in chosen]
            _,j=max(candidates);chosen.append(j);covered|=frame_sets[j]
        groups=[]
        for size in sizes:
            subset=chosen[:min(size,len(chosen))]; union=set().union(*(frame_sets[x] for x in subset))
            groups.append({"size":size,"frame_ids":subset,"actual_size":len(subset),"covered_keypoints":len(union),"coverage_fraction":len(union)/max(1,len(final_points))})
        sequences.append({"sequence_id":seq,"groups":groups})
        global_usage.update(chosen[:max_size])
    return sequences


def color_for_object(object_id):
    value=(int(object_id.split("_")[-1])*2654435761)&0xFFFFFF
    return (64+(value&127),64+((value>>8)&127),64+((value>>16)&127))


def overlay_frame(rgb, semantic, labels, point_by_id, out_path):
    image=Image.fromarray(rgb).convert("RGB"); draw=ImageDraw.Draw(image)
    visible=[x for x in labels if x["visible"]]
    for oid in sorted({x["object_id"] for x in visible}):
        point=next(point_by_id[x["point_id"]] for x in visible if x["object_id"]==oid)
        mask=np.asarray(semantic==int(point["semantic_instance_id"]),dtype=bool)
        outline=mask ^ ndimage.binary_erosion(mask,iterations=1)
        ys,xs=np.nonzero(outline)
        color=color_for_object(oid)
        for x,y in zip(xs[::2],ys[::2]): draw.point((int(x),int(y)),fill=color)
    for item in visible:
        u,v=item["pixel"]; color=color_for_object(item["object_id"])
        draw.ellipse((u-4,v-4,u+4,v+4),fill=color,outline=(255,255,255),width=1)
        parts=item["point_id"].split("_");short=f"o{parts[1]}:{parts[-1]}"
        draw.text((u+5,v-8),short,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
    image.save(out_path)


def configure_instance_ids(sim, objects, points):
    rom=sim.get_rigid_object_manager();handles=rom.get_object_handles();mapping={};by_template=defaultdict(list)
    for index,obj in enumerate(objects):by_template[obj["template_handle"]].append((index,obj))
    for template,group in by_template.items():
        available=[h for h in handles if h.startswith(template+"_")]
        if len(available)!=len(group):raise RuntimeError(f"rigid count mismatch {template}: json={len(group)} rigid={len(available)}")
        # Asset and rigid origins can differ. Within one template, solve a small
        # exhaustive minimum-distance assignment (duplicates are few in HSSD).
        best=None
        for permutation in itertools.permutations(available):
            cost=sum(np.linalg.norm(np.asarray(rom.get_object_by_handle(h).translation,float)-np.asarray(obj["translation_world"],float)) for (_,obj),h in zip(group,permutation))
            if best is None or cost<best[0]:best=(cost,permutation)
        for (index,obj),handle in zip(group,best[1]):
            target=np.asarray(obj["translation_world"],float);rigid=rom.get_object_by_handle(handle);distance=float(np.linalg.norm(np.asarray(rigid.translation,float)-target))
            instance_id=1000+index;mapping[obj["object_id"]]={"rigid_handle":handle,"instance_render_id":instance_id,"category_semantic_id":int(obj["semantic_id"]),"origin_offset_m":distance}
            obj["instance_render_id"]=instance_id;obj["rigid_handle"]=handle
    for point in points:point["semantic_instance_id"]=mapping[point["object_id"]]["instance_render_id"]
    return mapping


def set_semantic_mode(sim, mapping, mode):
    rom=sim.get_rigid_object_manager()
    for item in mapping.values():
        rigid=rom.get_object_by_handle(item["rigid_handle"])
        rigid.semantic_id=item["instance_render_id"] if mode=="instance" else item["category_semantic_id"]


def export_navmesh_obj(pathfinder,path):
    vertices=np.asarray(pathfinder.build_navmesh_vertices(),float)
    with path.open('w',encoding='utf-8') as f:
        for x,y,z in vertices:f.write(f"v {x} {y} {z}\n")
        for i in range(0,len(vertices),3):f.write(f"f {i+1} {i+2} {i+3}\n")
    return vertices


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,required=True); args=parser.parse_args()
    started=time.perf_counter(); cfg=read_json(args.config); source=Path(cfg["hssd_root_wsl"]); scene_root=Path(cfg["output_root_wsl"])/cfg["scene_id"];output=scene_root/cfg["output_version"]
    output.mkdir(parents=True,exist_ok=True); audit=output/"audit"; audit.mkdir(exist_ok=True)
    objects=read_json(scene_root/"objects.json")["objects"]; points=read_json(scene_root/"keypoints_candidates.json")["keypoints"]
    objects_by_id={x["object_id"]:x for x in objects}; points=[p for p in points if objects_by_id[p["object_id"]].get("eligible_for_keypoints",False)]
    sim=make_simulator(cfg,source)
    try:
        instance_mapping=configure_instance_ids(sim,objects,points);set_semantic_mode(sim,instance_mapping,"instance")
        write_json(output/"objects_v4.json",{"schema_version":"0.4.0","version":"V4","objects":objects,"instance_mapping":instance_mapping})
        write_json(output/"keypoints_candidates_v4.json",{"schema_version":"0.4.0","version":"V4","keypoints":points})
        navpath,loaded,generated,island_areas,main_island=load_navmesh(sim,output,cfg)
        navmesh_vertices=export_navmesh_obj(sim.pathfinder,output/"navmesh"/"navmesh_visualization.obj")
        rng=np.random.default_rng(cfg["seed"]); bases=sample_bases(sim.pathfinder,cfg,main_island,rng)
        if len(bases)<12: raise RuntimeError(f"only {len(bases)} spaced navigable bases")
        candidates=enumerate_pose_candidates(bases,points,cfg)
        if len(candidates)<16: raise RuntimeError(f"only {len(candidates)} pose candidates")
        point_views=defaultdict(list); candidate_summary=[]
        for i,pose in enumerate(candidates):
            set_camera_pose(sim,pose["base"],pose["eye"],pose["q_wxyz"]); obs=sim.get_sensor_observations()
            depth=np.asarray(obs["depth"],dtype=np.float32); sem=np.asarray(obs["semantic"],dtype=np.int32)
            labels=rendered_visibility(points,np.asarray(pose["eye"]),q_to_rotation(pose["q_wxyz"]),depth,sem,cfg,"semantic_instance_id")
            visible=[x["point_id"] for x in labels if x["visible"]]
            pose["rendered_visible_count"]=len(visible);pose["visible_point_ids"]=visible
            for pid in visible: point_views[pid].append(i)
            candidate_summary.append({k:pose[k] for k in ("candidate_pose_id","base_id","base","eye","yaw_degrees","pitch_degrees","geometric_score","rendered_visible_count")})
            if (i+1)%20==0: print(f"candidate_render {i+1}/{len(candidates)}",flush=True)
        qualified=[p for p in points if has_multiview(p,point_views[p["point_id"]],candidates,cfg["visibility"])]
        budget_diagnostics=[]; feasible=[]
        for budget in cfg["keypoints"]["budgets"]:
            chosen=balanced_points(qualified,point_views,budget,cfg,objects_by_id)
            pose_ids,deficits=greedy_multicover(chosen,point_views,candidates,cfg["trajectory"]["maximum_keyframes_search"])
            pose_ids,multiview_invalid=augment_for_multiview(chosen,pose_ids,point_views,candidates,cfg)
            valid=len(chosen)==budget and not deficits and not multiview_invalid
            path_length=None;state_count=None;trajectory_feasible=False
            if valid:
                try:
                    trial_order,trial_segments=order_keyposes(sim.pathfinder,pose_ids,candidates);trial_states=interpolate_trajectory(trial_order,trial_segments,candidates,cfg)
                    path_length=sum(x["geodesic_distance_m"] for x in trial_segments);state_count=len(trial_states)
                    trajectory_feasible=True
                except RuntimeError:trajectory_feasible=False
            valid=valid and trajectory_feasible
            budget_diagnostics.append({"budget":budget,"selected_points":len(chosen),"represented_objects":len({p['object_id'] for p in chosen}),"key_poses":len(pose_ids),"uncovered_or_undercovered":len(deficits),"selected_pool_multiview_invalid":len(multiview_invalid),"path_length_m":path_length,"continuous_states":state_count,"feasible":valid})
            if valid: feasible.append((budget,chosen,pose_ids))
        if not feasible: raise RuntimeError("no point budget satisfies three-view coverage within key-pose limit")
        reference=cfg["keypoints"]["reference_count"]
        # Information utility is finalized below after every feasible ablation is available.
        max_budget=max(x[0] for x in feasible)
        utilities=[]
        max_objects=max(len({p['object_id'] for p in x[1]}) for x in feasible);max_categories=max(len({p['semantic_category'] for p in x[1]}) for x in feasible)
        for b,pts,pids in feasible:
            bycat=Counter(p['semantic_category'] for p in pts);balance=1-max(bycat.values())/len(pts)
            robustness=float(np.mean([min(len(point_views[p['point_id']])/10,1) for p in pts]))
            utility=.35*len({p['object_id'] for p in pts})/max_objects+.20*len(bycat)/max_categories+.25*b/max_budget+.10*robustness+.10*balance
            utilities.append((b,utility,pts,pids))
        max_utility=max(x[1] for x in utilities);eligible_choice=[x for x in utilities if x[1]>=.9*max_utility]
        budget,selected_utility,final_points,pose_ids=min(eligible_choice,key=lambda x:x[0])
        # Ensure at least 16 frames exist for the largest sparse protocol.
        required_pool=max(cfg["trajectory"]["preferred_minimum_keyframes"],max(cfg["sparse_inputs"]["sizes"]))
        remaining=sorted((i for i in range(len(candidates)) if i not in pose_ids),key=lambda i:(-len(set(candidates[i]["visible_point_ids"])&{p["point_id"] for p in final_points}),i))
        pose_ids=pose_ids+remaining[:max(0,required_pool-len(pose_ids))]
        ordered,segments=order_keyposes(sim.pathfinder,pose_ids,candidates)
        states=interpolate_trajectory(ordered,segments,candidates,cfg)
        # Render the ordered observation pool and final labels.
        collision_failures=[]
        for a,b in zip(states,states[1:]):
            clear,detail=optical_segment_clear(sim,a["eye"],b["eye"],cfg["trajectory"]["optical_collision_probe_radius_m"])
            if not clear:collision_failures.append({"from_state":a["state_id"],"to_state":b["state_id"],**detail})
        if collision_failures:raise RuntimeError(f"optical trajectory collision segments: {collision_failures[:5]}")
        tdir=output/"keyframe_pool"
        for name in ("rgb","depth","semantic_category","semantic_instance","labels"): (tdir/name).mkdir(parents=True,exist_ok=True)
        overlay_dir=audit/"frame_overlays";overlay_dir.mkdir(exist_ok=True)
        point_by_id={p["point_id"]:p for p in final_points}; keyframes=[]
        for frame_id,pose_id in enumerate(ordered):
            pose=candidates[pose_id];set_camera_pose(sim,pose["base"],pose["eye"],pose["q_wxyz"]);obs=sim.get_sensor_observations()
            rgb=np.asarray(obs["rgb"])[...,:3].astype(np.uint8);depth=np.asarray(obs["depth"],dtype=np.float32);sem=np.asarray(obs["semantic"],dtype=np.int32)
            labels=rendered_visibility(final_points,np.asarray(pose["eye"]),q_to_rotation(pose["q_wxyz"]),depth,sem,cfg,"semantic_instance_id")
            set_semantic_mode(sim,instance_mapping,"category");sem_category=np.asarray(sim.get_sensor_observations()["semantic"],dtype=np.int32);set_semantic_mode(sim,instance_mapping,"instance")
            imageio.imwrite(tdir/"rgb"/f"{frame_id:06d}.png",rgb);np.save(tdir/"depth"/f"{frame_id:06d}.npy",depth)
            positive=depth[np.isfinite(depth)&(depth>0)];dvis=np.clip(depth/max(float(np.percentile(positive,99)),1e-6)*255,0,255).astype(np.uint8)
            imageio.imwrite(tdir/"depth"/f"{frame_id:06d}.png",dvis);svis=((sem.astype(np.uint64)*2654435761)%255).astype(np.uint8);imageio.imwrite(tdir/"semantic_instance"/f"{frame_id:06d}.png",svis);np.save(tdir/"semantic_instance"/f"{frame_id:06d}.npy",sem);cvis=((sem_category.astype(np.uint64)*2654435761)%255).astype(np.uint8);imageio.imwrite(tdir/"semantic_category"/f"{frame_id:06d}.png",cvis);np.save(tdir/"semantic_category"/f"{frame_id:06d}.npy",sem_category)
            label_doc={"frame_id":frame_id,"candidate_pose_id":pose_id,"labels":labels};write_json(tdir/"labels"/f"{frame_id:06d}.json",label_doc)
            overlay_frame(rgb,sem,labels,point_by_id,overlay_dir/f"{frame_id:06d}.png")
            keyframes.append({"frame_id":frame_id,"candidate_pose_id":pose_id,"base":pose["base"],"eye":pose["eye"],"q_wxyz":pose["q_wxyz"],"labels":labels})
        sequences=select_sparse_sets(keyframes,final_points,cfg["sparse_inputs"]["sequence_count"],cfg)
        ablation_dir=output/"point_density_ablations";ablation_dir.mkdir(exist_ok=True);ablation_sets={}
        largest_points=max(feasible,key=lambda x:x[0])[1]
        for b in cfg["keypoints"]["budgets"]:
            if b<=len(largest_points):
                pts=largest_points[:b];write_json(ablation_dir/f"points_{b}.json",{"schema_version":"0.3.0","point_count":b,"nested_source_budget":len(largest_points),"keypoints":pts});ablation_sets[b]={p['point_id'] for p in pts}
        nested_checks={f"{a}_subset_{b}":ablation_sets.get(a,set()).issubset(ablation_sets.get(b,set())) for a,b in zip(cfg["keypoints"]["budgets"],cfg["keypoints"]["budgets"][1:]) if a in ablation_sets and b in ablation_sets}
        write_json(ablation_dir/"ablation_statistics.json",{"schema_version":"0.3.0","recommended_budget":budget,"recommended_utility":selected_utility,"maximum_utility":max_utility,"selection_threshold_fraction":.9,"utilities":[{"budget":b,"utility":u} for b,u,_,_ in utilities],"nested_checks":nested_checks,"budget_diagnostics":budget_diagnostics})
        write_json(output/"keypoints.json",{"schema_version":"0.3.0","scene_id":cfg["scene_id"],"target_policy":"minimum_budget_reaching_90pct_max_information_utility","selected_budget":budget,"keypoints":final_points})
        visibility_stats={"candidate_points":len(points),"qualified_multiview_points":len(qualified),"final_points":len(final_points),"objects_with_final_points":len({p['object_id'] for p in final_points}),"categories":dict(Counter(p["semantic_category"] for p in final_points)),"points":{p["point_id"]:{"candidate_visible_poses":len(point_views[p["point_id"]])} for p in final_points}}
        write_json(output/"visibility_statistics.json",visibility_stats);write_json(output/"sparse_inputs.json",{"schema_version":"0.3.0","scene_id":cfg["scene_id"],"nested":True,"sequences":sequences})
        trajectory={"schema_version":"0.2.0","scene_id":cfg["scene_id"],"backend":"Habitat-Sim 0.3.3 WSL2 D3D12","keyframe_count":len(keyframes),"continuous_state_count":len(states),"path_length_m":sum(x["geodesic_distance_m"] for x in segments),"ordered_candidate_pose_ids":ordered,"segments":segments,"states":states,"camera_convention":{"up":"+Y","forward":"-Z","T_world_camera":True}}
        write_json(output/"trajectory_000.json",trajectory)
        write_json(audit/"optimization_diagnostics.json",{"base_count":len(bases),"pose_candidates_rendered":len(candidates),"budget_diagnostics":budget_diagnostics,"selected_budget":budget,"actual_handheld_offset_m":0.0,"local_025m_refinement_triggered":False,"candidate_poses":candidate_summary})
        # Static top-down and 3-D summaries.
        fig,ax=plt.subplots(figsize=(9,9));navtris=navmesh_vertices.reshape(-1,3,3)[:,:,[0,2]];ax.add_collection(PolyCollection(navtris,facecolors="#7fcdbb",edgecolors="none",alpha=.25,label="navmesh"));ax.scatter([o["anchor_world"][0] for o in objects],[o["anchor_world"][2] for o in objects],s=8,c="lightgray",label="object anchors")
        ax.scatter([p["position_world"][0] for p in points],[p["position_world"][2] for p in points],s=2,c="silver",alpha=.25,label="candidates")
        ax.scatter([p["position_world"][0] for p in final_points],[p["position_world"][2] for p in final_points],s=18,c="tab:blue",label="final points")
        ax.plot([s["base"][0] for s in states],[s["base"][2] for s in states],"-r",lw=1,label="human base path");ax.scatter([f["eye"][0] for f in keyframes],[f["eye"][2] for f in keyframes],s=16,c="orange",label="key cameras")
        ax.axis("equal");ax.set_xlabel("X (m)");ax.set_ylabel("Z (m)");ax.legend();ax.set_title(f'HSSD {cfg["scene_id"]} coverage-driven trajectory');fig.tight_layout();fig.savefig(audit/"trajectory_topdown.png",dpi=180);plt.close(fig)
        fig=plt.figure(figsize=(10,8));ax=fig.add_subplot(111,projection="3d");xyz=np.asarray([p["position_world"] for p in final_points]);ax.scatter(xyz[:,0],xyz[:,2],xyz[:,1],s=18,c="tab:blue");path=np.asarray([s["eye"] for s in states]);ax.plot(path[:,0],path[:,2],path[:,1],c="red");ax.set_xlabel("X");ax.set_ylabel("Z");ax.set_zlabel("Y");ax.set_title("Final surface points and optical trajectory");fig.tight_layout();fig.savefig(audit/"scene_overview_3d.png",dpi=180);plt.close(fig)
        video_encoded=False
        try:
            writer=imageio.get_writer(audit/"preview.mp4",fps=4,codec="libx264",quality=7)
            for frame_id in range(len(keyframes)): writer.append_data(imageio.imread(overlay_dir/f"{frame_id:06d}.png"))
            writer.close();video_encoded=True
        except (ValueError,RuntimeError):
            # Windows finalizer uses the bundled FFmpeg backend. Video encoding
            # is not allowed to invalidate already audited geometry/rendering.
            video_encoded=False
        snap_errors=[float(np.linalg.norm(np.asarray(s["base"])-np.asarray(sim.pathfinder.snap_point(np.asarray(s["base"],dtype=np.float32),main_island)))) for s in states]
        checks={
            "main_navmesh_island_sampled":all(sim.pathfinder.get_island(np.asarray(b,dtype=np.float32))==main_island for b in bases),
            "continuous_states_navigable":all(sim.pathfinder.is_navigable(np.asarray(s["base"],dtype=np.float32)) for s in states),
            "snap_error_below_2cm":max(snap_errors,default=0)<cfg["candidate_positions"]["maximum_snap_error_m"],
            "continuous_states_nonempty":len(states)>0,
            "at_least_16_keyframes":len(keyframes)>=16,
            "final_points_nonempty":len(final_points)>0,
            "all_final_points_three_view":all(sum(x["visible"] for f in keyframes for x in f["labels"] if x["point_id"]==p["point_id"])>=3 for p in final_points),
            "all_final_points_selected_pool_baseline_angle":all(has_multiview(p,[ordered[f["frame_id"]] for f in keyframes if any(x["point_id"]==p["point_id"] and x["visible"] for x in f["labels"])],candidates,cfg["visibility"]) for p in final_points),
            "optical_segments_collision_free":not collision_failures,
            "nested_sparse_sets":all(all(set(seq["groups"][i]["frame_ids"]).issubset(seq["groups"][i+1]["frame_ids"]) for i in range(3)) for seq in sequences),
            "frame_outputs_complete":all(len(list((tdir/name).glob("*.png")))==len(keyframes) for name in ("rgb","depth","semantic_category","semantic_instance")) and len(list((tdir/"labels").glob("*.json")))==len(keyframes),
            "static_visualizations_exist":all((audit/name).stat().st_size>0 for name in ("trajectory_topdown.png","scene_overview_3d.png")),
        }
        status="passed_v3" if all(checks.values()) else "failed_quality"
        report={"status":status,"scene_id":cfg["scene_id"],"version":"V4","backend":"Habitat-Sim 0.3.3 / WSL2 D3D12 NVIDIA","elapsed_seconds":time.perf_counter()-started,"navmesh":{"path":str(navpath),"loaded":loaded,"generated":generated,"include_static_objects":True,"island_areas_m2":island_areas,"main_island":main_island},"counts":{"objects":len(objects),"eligible_objects":sum(o.get("eligible_for_keypoints",False) for o in objects),"candidate_points":len(points),"qualified_points":len(qualified),"final_points":len(final_points),"candidate_bases":len(bases),"rendered_pose_candidates":len(candidates),"keyframes":len(keyframes),"continuous_states":len(states)},"trajectory_length_m":trajectory["path_length_m"],"actual_camera_policy":{"handheld_offset_m":0.0,"local_025m_refinement_triggered":False},"video_encoded_in_wsl":video_encoded,"semantic_note":"V4 uses unique runtime object-instance semantic IDs; category semantic IDs are rendered separately.","checks":checks}
        write_json(audit/"validation_report.json",report);write_json(output/"dataset_index.json",{"schema_version":"0.3.0","scene_id":cfg["scene_id"],"keypoints":"keypoints.json","point_density_ablations":"point_density_ablations/","trajectory":"trajectory_000.json","keyframe_pool":"keyframe_pool/","sparse_inputs":"sparse_inputs.json","audit":"audit/validation_report.json"})
        print("FINAL_REPORT="+json.dumps(report,ensure_ascii=False),flush=True)
        if status=="failed_quality": raise RuntimeError("validation failed")
    finally:
        sim.close()


if __name__=="__main__": main()
