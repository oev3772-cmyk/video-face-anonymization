import os
import csv
import json
import runpy
import itertools
import cv2
import numpy as np

BASE = os.getcwd()
DIAG_SCRIPT = os.path.join(BASE, "tracklet_reid_ephemeral_helper.py")
OUT_JSON = os.path.join(BASE, "privacy_face_tracks_split_stitched.json")
OUT_CSV = os.path.join(BASE, "privacy_track_summary_split_stitched.csv")
OUT_REPORT = os.path.join(BASE, "split_stitch_report.json")
OUT_PAIRS = os.path.join(BASE, "split_stitch_pairs.csv")

# Conservative thresholds: false merge is worse than missed merge.
MIN_SPLIT_SAMPLES = 6
MIN_SIDE = 3
SPLIT_WITHIN_MIN = 0.50
SPLIT_CROSS_MAX = 0.32
SPLIT_SEPARATION_MIN = 0.22

INTERNAL_STABLE_MIN = 0.42
MIN_STITCH_SAMPLES = 3
MAX_STITCH_GAP = 300

STITCH_ROBUST_MIN = 0.56
STITCH_MEAN_MIN = 0.52
STITCH_SUP55_MIN = 0.70

STRICT_ROBUST_MIN = 0.68
STRICT_MEAN_MIN = 0.60
STRICT_SUP55_MIN = 0.55

# Production policy:
# no relaxed stable-pair bypass.
# False merge is considered worse than a missed reconnect.

# Fine split-boundary localization between the two coarse sample anchors.
REFINE_SPLIT_BOUNDARY = True
REFINE_SIDE_MARGIN = 0.05
REFINE_MIN_VALID_FRAMES = 6
# Generic temporal hysteresis for exact switch localization.
# No video-specific frame number or person_id is hard-coded.
REFINE_SMOOTH_RADIUS = 1       # 3-frame median smoothing
REFINE_PERSIST_FRAMES = 3      # require sustained evidence on both sides
REFINE_LOCAL_MARGIN = 0.03
REFINE_OBS_CSV = os.path.join(BASE, "split_refine_observations.csv")

print("[1/5] Running RAM-only Re-ID diagnostics...")
state = runpy.run_path(DIAG_SCRIPT)

frame_tracks = state["frame_tracks"]
all_pids = state["all_pids"]
tracklet_embeddings = state["tracklet_embeddings"]
tracklet_sample_frames = state["tracklet_sample_frames"]
extract_embedding = state["extract_embedding"]
IMG_DIR = state["IMG_DIR"]


def pid_num(pid):
    return int(pid.split("_")[-1])


def frame_num(fn):
    return int(os.path.splitext(fn)[0].split("_")[-1])


def internal_stats(embs):
    if len(embs) < 2:
        return {"median": -1.0, "p10": -1.0, "stable": False}
    A = np.stack(embs, axis=0)
    S = A @ A.T
    vals = []
    for i in range(len(embs)):
        for j in range(i + 1, len(embs)):
            vals.append(float(S[i, j]))
    med = float(np.median(vals))
    p10 = float(np.percentile(vals, 10))
    return {
        "median": med,
        "p10": p10,
        "stable": bool(med >= INTERNAL_STABLE_MIN),
    }


def best_temporal_split(frames, embs):
    n = len(embs)
    if n < MIN_SPLIT_SAMPLES:
        return None

    E = np.stack(embs, axis=0)
    S = E @ E.T
    best = None

    for k in range(MIN_SIDE, n - MIN_SIDE + 1):
        left = S[:k, :k]
        right = S[k:, k:]
        cross = S[:k, k:]

        li = np.triu_indices(k, 1)
        ri = np.triu_indices(n - k, 1)
        lv = left[li]
        rv = right[ri]

        if len(lv) == 0 or len(rv) == 0 or cross.size == 0:
            continue

        lmed = float(np.median(lv))
        rmed = float(np.median(rv))
        cmed = float(np.median(cross))
        sep = min(lmed, rmed) - cmed

        accepted = (
            lmed >= SPLIT_WITHIN_MIN
            and rmed >= SPLIT_WITHIN_MIN
            and cmed <= SPLIT_CROSS_MAX
            and sep >= SPLIT_SEPARATION_MIN
        )

        score = sep + 0.10 * (lmed + rmed)
        row = {
            "k": k,
            "left_median": lmed,
            "right_median": rmed,
            "cross_median": cmed,
            "separation": sep,
            "score": score,
            "accepted": accepted,
        }
        if best is None or row["score"] > best["score"]:
            best = row

    if best is None or not best["accepted"]:
        return None

    k = best["k"]
    lf = frame_num(frames[k - 1])
    rf = frame_num(frames[k])
    best["left_anchor"] = lf
    best["right_anchor"] = rf
    best["boundary"] = (lf + rf) // 2
    return best


def normalize_vec(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        return None
    return v / n


def mean_prototype(embs):
    if not embs:
        return None
    return normalize_vec(np.mean(np.stack(embs, axis=0), axis=0))


def refine_split_boundary(pid, coarse_split, left_embs, right_embs):
    """Refine a coarse sampled split using every usable actual frame
    between the left/right sample anchors.

    Generic strategy:
      1) compare every frame against left/right prototypes;
      2) median-smooth the per-frame identity margin;
      3) require a persistent left-dominant run immediately before the
         boundary and a persistent right-dominant run immediately after;
      4) among valid transitions, minimize a clipped assignment loss so a
         few frames from the old identity cannot be silently assigned to
         the new segment merely because global medians still look good.

    Embeddings are RAM-only and are never written to disk.
    """
    if not REFINE_SPLIT_BOUNDARY:
        return coarse_split["boundary"], []

    left_proto = mean_prototype(left_embs)
    right_proto = mean_prototype(right_embs)
    if left_proto is None or right_proto is None:
        return coarse_split["boundary"], []

    lo = int(coarse_split["left_anchor"])
    hi = int(coarse_split["right_anchor"])
    observations = []

    for fn, records in frame_tracks.items():
        n = frame_num(fn)
        if n < lo or n > hi:
            continue

        rec = None
        for r in records:
            if r["person_id"] == pid and not r.get("predicted", False):
                rec = r
                break
        if rec is None:
            continue

        img = cv2.imread(os.path.join(IMG_DIR, fn))
        if img is None:
            continue

        emb = extract_embedding(img, rec["bbox"])
        if emb is None:
            continue

        sim_l = float(np.dot(emb, left_proto))
        sim_r = float(np.dot(emb, right_proto))
        delta = sim_l - sim_r
        observations.append({
            "frame": int(n),
            "sim_left": sim_l,
            "sim_right": sim_r,
            "delta": delta,
        })

    observations.sort(key=lambda x: x["frame"])
    if len(observations) < REFINE_MIN_VALID_FRAMES:
        return coarse_split["boundary"], observations

    raw = np.asarray([x["delta"] for x in observations], dtype=np.float32)

    # Median smoothing is deliberately tiny: it removes isolated bad-pose
    # frames without smearing a genuine abrupt identity switch for many frames.
    smooth = np.empty_like(raw)
    for i in range(len(raw)):
        a = max(0, i - REFINE_SMOOTH_RADIUS)
        b = min(len(raw), i + REFINE_SMOOTH_RADIUS + 1)
        smooth[i] = float(np.median(raw[a:b]))
        observations[i]["smooth_delta"] = float(smooth[i])

    persist = REFINE_PERSIST_FRAMES
    best = None

    # Boundary lies between observations[k-1] and observations[k].
    for k in range(persist, len(observations) - persist + 1):
        pre = smooth[k - persist:k]
        post = smooth[k:k + persist]

        pre_med = float(np.median(pre))
        post_med = float(np.median(post))

        # A real switch should be locally persistent, not a single-frame dip.
        if pre_med < REFINE_LOCAL_MARGIN:
            continue
        if post_med > -REFINE_LOCAL_MARGIN:
            continue

        # Global side preference is still required, but now used as a guard,
        # not as the objective. This avoids early/late split failures where a few wrongly assigned
        # frames barely change global medians.
        left_global = float(np.median(smooth[:k]))
        right_global = float(np.median(smooth[k:]))
        if left_global < REFINE_SIDE_MARGIN:
            continue
        if right_global > -REFINE_SIDE_MARGIN:
            continue

        # Clipped hinge loss: frames before the split should prefer left;
        # frames after the split should prefer right. Clipping prevents one
        # extreme frame from dominating the decision.
        clip = 0.50
        left_loss = np.clip(REFINE_LOCAL_MARGIN - smooth[:k], 0.0, clip)
        right_loss = np.clip(REFINE_LOCAL_MARGIN + smooth[k:], 0.0, clip)
        loss = float(np.sum(left_loss) + np.sum(right_loss))

        local_sep = pre_med - post_med
        row = {
            "k": k,
            "boundary": int(observations[k - 1]["frame"]),
            "next_frame": int(observations[k]["frame"]),
            "pre_median": pre_med,
            "post_median": post_med,
            "left_global": left_global,
            "right_global": right_global,
            "local_separation": local_sep,
            "loss": loss,
        }

        if best is None:
            best = row
        else:
            # Primary objective: assignment loss. Tie-break with sharper local
            # separation, then prefer the later transition to avoid cutting
            # several still-left frames into the right segment.
            key = (row["loss"], -row["local_separation"], -row["boundary"])
            best_key = (best["loss"], -best["local_separation"], -best["boundary"])
            if key < best_key:
                best = row

    if best is None:
        return coarse_split["boundary"], observations

    print(
        f"[SPLIT REFINE V3] {pid} coarse={coarse_split['boundary']} "
        f"-> exact={best['boundary']}|{best['next_frame']} "
        f"local=({best['pre_median']:.3f},{best['post_median']:.3f}) "
        f"global=({best['left_global']:.3f},{best['right_global']:.3f}) "
        f"loss={best['loss']:.3f}"
    )
    return best["boundary"], observations


def cross_stats(A, B):
    if not A or not B:
        return None
    AA = np.stack(A, axis=0)
    BB = np.stack(B, axis=0)
    S = AA @ BB.T
    a_best = np.max(S, axis=1)
    b_best = np.max(S, axis=0)
    return {
        "robust": min(float(np.median(a_best)), float(np.median(b_best))),
        "mean": 0.5 * (float(np.mean(a_best)) + float(np.mean(b_best))),
        "max": float(np.max(S)),
        "sup50": min(float(np.mean(a_best >= 0.50)), float(np.mean(b_best >= 0.50))),
        "sup55": min(float(np.mean(a_best >= 0.55)), float(np.mean(b_best >= 0.55))),
    }


# Actual lifetimes of provisional IDs.
life = {}
for pid in all_pids:
    nums = []
    for fn, records in frame_tracks.items():
        for r in records:
            if r["person_id"] == pid and not r.get("predicted", False):
                nums.append(frame_num(fn))
    life[pid] = (min(nums), max(nums)) if nums else (10**9, -1)

print("\n[2/5] Detecting genuinely mixed tracklets...")
segments = {}
split_reports = []
all_refine_observations = []
sibling_blocks = set()

for pid in all_pids:
    frames = tracklet_sample_frames.get(pid, [])
    embs = tracklet_embeddings.get(pid, [])
    pairs = sorted(zip(frames, embs), key=lambda x: frame_num(x[0]))
    frames = [x[0] for x in pairs]
    embs = [x[1] for x in pairs]

    split = best_temporal_split(frames, embs)
    start, end = life[pid]

    if split is None:
        node = f"{pid}#1"
        segments[node] = {
            "original_pid": pid,
            "start": start,
            "end": end,
            "frames": frames,
            "embs": embs,
        }
        continue

    k = split["k"]
    coarse_boundary = split["boundary"]
    boundary, refine_obs = refine_split_boundary(
        pid, split, embs[:k], embs[k:]
    )
    left_node = f"{pid}#1"
    right_node = f"{pid}#2"

    segments[left_node] = {
        "original_pid": pid,
        "start": start,
        "end": boundary,
        "frames": frames[:k],
        "embs": embs[:k],
    }
    segments[right_node] = {
        "original_pid": pid,
        "start": boundary + 1,
        "end": end,
        "frames": frames[k:],
        "embs": embs[k:],
    }
    sibling_blocks.add(frozenset([left_node, right_node]))
    for obs in refine_obs:
        all_refine_observations.append({
            "person_id": pid,
            "coarse_boundary": coarse_boundary,
            "chosen_boundary": boundary,
            **obs,
        })

    split_reports.append({
        "original_pid": pid,
        "boundary": boundary,
        "coarse_boundary": coarse_boundary,
        "left_anchor": split["left_anchor"],
        "right_anchor": split["right_anchor"],
        "left_median": split["left_median"],
        "right_median": split["right_median"],
        "cross_median": split["cross_median"],
        "separation": split["separation"],
        "left_node": left_node,
        "right_node": right_node,
        "refine_frames": len(refine_obs),
    })
    print(
        f"[SPLIT] {pid} boundary={boundary} "
        f"within=({split['left_median']:.3f},{split['right_median']:.3f}) "
        f"cross={split['cross_median']:.3f} sep={split['separation']:.3f}"
    )


def node_for(pid, fnum):
    cand = [
        (node, s) for node, s in segments.items()
        if s["original_pid"] == pid
    ]
    if len(cand) == 1:
        return cand[0][0]
    cand.sort(key=lambda x: x[1]["start"])
    for node, s in cand:
        if s["start"] <= fnum <= s["end"]:
            return node
    return cand[-1][0]


# Segment stats + actual frame sets.
for node, s in segments.items():
    s["internal"] = internal_stats(s["embs"])
    s["actual_frames"] = set()

for fn, records in frame_tracks.items():
    fnum = frame_num(fn)
    for r in records:
        if r.get("predicted", False):
            continue
        node = node_for(r["person_id"], fnum)
        segments[node]["actual_frames"].add(fnum)

print("\nSEGMENTS")
for node in sorted(segments, key=lambda n: (segments[n]["start"], n)):
    s = segments[node]
    st = s["internal"]
    print(
        f"{node:14s} {s['start']:4d}~{s['end']:4d} "
        f"samples={len(s['embs']):2d} median={st['median']:.3f} "
        f"stable={int(st['stable'])}"
    )

print("\n[3/5] Building conservative stitch candidates...")
nodes = sorted(segments, key=lambda n: (segments[n]["start"], n))
pair_rows = []
candidates = []

for a, b in itertools.combinations(nodes, 2):
    A = segments[a]
    B = segments[b]

    if frozenset([a, b]) in sibling_blocks:
        continue
    if A["actual_frames"] & B["actual_frames"]:
        continue

    if A["end"] < B["start"]:
        gap = B["start"] - A["end"] - 1
    elif B["end"] < A["start"]:
        gap = A["start"] - B["end"] - 1
    else:
        continue

    if gap > MAX_STITCH_GAP:
        continue
    if len(A["embs"]) < MIN_STITCH_SAMPLES or len(B["embs"]) < MIN_STITCH_SAMPLES:
        continue

    st = cross_stats(A["embs"], B["embs"])
    if st is None:
        continue

    stable_pair = A["internal"]["stable"] and B["internal"]["stable"]
    if stable_pair:
        normal_accept = (
            st["robust"] >= STITCH_ROBUST_MIN
            and st["mean"] >= STITCH_MEAN_MIN
            and st["sup55"] >= STITCH_SUP55_MIN
        )
        # Production safety policy:
        # false merge is worse than a missed reconnect.
        #
        # Only the conservative normal multi-frame rule is allowed.
        # No relaxed / strong-evidence bypass.
        accept = normal_accept
        rule = "stable"
    else:
        accept = (
            st["robust"] >= STRICT_ROBUST_MIN
            and st["mean"] >= STRICT_MEAN_MIN
            and st["sup55"] >= STRICT_SUP55_MIN
        )
        rule = "unstable_strict"

    row = {
        "node_a": a,
        "node_b": b,
        "gap": gap,
        "stable_a": int(A["internal"]["stable"]),
        "stable_b": int(B["internal"]["stable"]),
        "robust": st["robust"],
        "mean": st["mean"],
        "max": st["max"],
        "sup50": st["sup50"],
        "sup55": st["sup55"],
        "rule": rule,
        "accepted": int(accept),
    }
    pair_rows.append(row)
    if accept:
        candidates.append(row)

# Persist only scalar diagnostic margins, never embeddings.
with open(REFINE_OBS_CSV, "w", newline="", encoding="utf-8") as f:
    fields = [
        "person_id", "coarse_boundary", "chosen_boundary",
        "frame", "sim_left", "sim_right", "delta", "smooth_delta"
    ]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for row in all_refine_observations:
        w.writerow({k: row.get(k, "") for k in fields})

with open(OUT_PAIRS, "w", newline="", encoding="utf-8") as f:
    fields = list(pair_rows[0].keys()) if pair_rows else [
        "node_a", "node_b", "gap", "stable_a", "stable_b",
        "robust", "mean", "max", "sup50", "sup55", "rule", "accepted"
    ]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(pair_rows)

# Union-find with same-frame hard veto and split-sibling hard veto.
parent = {n: n for n in nodes}


def find(x):
    if parent[x] != x:
        parent[x] = find(parent[x])
    return parent[x]


def group_members(root):
    return [n for n in nodes if find(n) == root]


def group_frames(root):
    out = set()
    for n in group_members(root):
        out |= segments[n]["actual_frames"]
    return out


def sibling_conflict(ra, rb):
    for a in group_members(ra):
        for b in group_members(rb):
            if frozenset([a, b]) in sibling_blocks:
                return True
    return False


candidates.sort(key=lambda r: (-r["robust"], -r["sup55"], r["gap"]))
merge_report = []

for row in candidates:
    a, b = row["node_a"], row["node_b"]
    ra, rb = find(a), find(b)
    if ra == rb:
        continue

    if sibling_conflict(ra, rb):
        merge_report.append({**row, "decision": "REJECT", "reason": "split_sibling_conflict"})
        continue

    if group_frames(ra) & group_frames(rb):
        merge_report.append({**row, "decision": "REJECT", "reason": "same_frame_actual_conflict"})
        continue

    ea = min(segments[n]["start"] for n in group_members(ra))
    eb = min(segments[n]["start"] for n in group_members(rb))
    if ea <= eb:
        parent[rb] = ra
    else:
        parent[ra] = rb

    merge_report.append({**row, "decision": "MERGED", "reason": "strong_multiframe_support"})
    print(
        f"[MERGE] {a} <-> {b} robust={row['robust']:.3f} "
        f"mean={row['mean']:.3f} sup55={row['sup55']:.2f} gap={row['gap']}"
    )

print("\n[4/5] Rewriting corrected tracking JSON...")
components = {}
for n in nodes:
    components.setdefault(find(n), []).append(n)

groups = list(components.values())
groups.sort(key=lambda g: (
    min(segments[n]["start"] for n in g),
    min(pid_num(segments[n]["original_pid"]) for n in g),
))

node_to_final = {}
component_report = []
for idx, group in enumerate(groups, start=1):
    final_pid = f"person_{idx}"
    for n in group:
        node_to_final[n] = final_pid
    component_report.append({
        "final_person_id": final_pid,
        "nodes": sorted(group),
        "original_person_ids": sorted(
            {segments[n]["original_pid"] for n in group}, key=pid_num
        ),
        "first_frame": min(segments[n]["start"] for n in group),
        "last_frame": max(segments[n]["end"] for n in group),
    })

out = {}
for fn, records in frame_tracks.items():
    fnum = frame_num(fn)
    nr = []
    for r in records:
        old_pid = r["person_id"]
        node = node_for(old_pid, fnum)
        x = dict(r)
        x["provisional_person_id"] = old_pid
        x["segment_node"] = node
        x["person_id"] = node_to_final[node]
        nr.append(x)
    out[fn] = sorted(nr, key=lambda r: pid_num(r["person_id"]))

# Hard safety validation.
conflicts = []
for fn, records in out.items():
    seen = {}
    for r in records:
        if r.get("predicted", False):
            continue
        pid = r["person_id"]
        if pid in seen:
            conflicts.append((fn, pid, seen[pid], r["provisional_person_id"]))
        else:
            seen[pid] = r["provisional_person_id"]

if conflicts:
    raise RuntimeError(f"SAFETY VALIDATION FAILED: {conflicts[:10]}")

with open(OUT_JSON, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)

summary = {}
for fn, records in out.items():
    fnum = frame_num(fn)
    for r in records:
        pid = r["person_id"]
        s = summary.setdefault(pid, {
            "first": fnum, "last": fnum, "actual": 0, "pred": 0
        })
        s["first"] = min(s["first"], fnum)
        s["last"] = max(s["last"], fnum)
        if r.get("predicted", False):
            s["pred"] += 1
        else:
            s["actual"] += 1

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["person_id", "first_frame", "last_frame", "actual_frames", "predicted_frames"])
    for pid in sorted(summary, key=pid_num):
        s = summary[pid]
        w.writerow([pid, s["first"], s["last"], s["actual"], s["pred"]])

report = {
    "mode": "V2_PRODUCTION_SPLIT_STITCH_V1",
    "privacy_note": (
        "Original-face embeddings were used only ephemerally in RAM for "
        "within-video split/stitch association. No embedding/gallery was saved."
    ),
    "input_provisional_count": len(all_pids),
    "input_provisional_ids": all_pids,
    "splits": split_reports,
    "merges": merge_report,
    "components": component_report,
    "output_final_count": len(groups),
    "safety_validation": "PASS",
}
with open(OUT_REPORT, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

print("\n[5/5] DONE")
print("input IDs =", len(all_pids))
print("final IDs =", len(groups))
print("splits    =", len(split_reports))
print("merges    =", sum(1 for x in merge_report if x["decision"] == "MERGED"))
print("json      =", OUT_JSON)
print("summary   =", OUT_CSV)
print("pairs     =", OUT_PAIRS)
print("refine    =", REFINE_OBS_CSV)
print("report    =", OUT_REPORT)
print("[PASS] no final ID contains two actual faces in the same frame")
print("[PRIVACY] no embedding was saved")
