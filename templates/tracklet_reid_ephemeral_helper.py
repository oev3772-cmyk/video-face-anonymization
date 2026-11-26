import os
import cv2
import csv
import json
import itertools
import numpy as np
import onnxruntime as ort

# ONNX Runtime CUDA/cuDNN preload
try:
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
        print("[GPU] ONNX Runtime CUDA/cuDNN libraries preloaded")
except Exception as e:
    print("[GPU PRELOAD WARNING]", repr(e))

from insightface.model_zoo import get_model
from insightface.utils import face_align


# ============================================================
# PATHS
# ============================================================

BASE = os.getcwd()

IMG_DIR = os.path.join(
    BASE,
    "images_raw"
)

TRACK_JSON = os.path.join(
    BASE,
    "privacy_face_tracks.json"
)

PAIR_CSV = os.path.join(
    BASE,
    "tracklet_reid_pairs.csv"
)

INTERNAL_CSV = os.path.join(
    BASE,
    "tracklet_reid_internal.csv"
)


DET_MODEL = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "insightface",
    "buffalo_l",
    "det_10g.onnx",
)

REID_MODEL = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "insightface",
    "buffalo_l",
    "w600k_r50.onnx",
)


# ============================================================
# PARAMETERS
# ============================================================

DET_SIZE = (1280, 1280)

# 只取比较清楚的真实检测帧
TRACK_SCORE_MIN = 0.55

MIN_FACE_SIZE = 65

# 每个tracklet最多取几张
MAX_SAMPLES_PER_ID = 8

# 内部一致性低于这个值先标记为可疑
INTERNAL_WARN = 0.42


# ============================================================
# PROVIDERS
# ============================================================

available = ort.get_available_providers()

if "CUDAExecutionProvider" in available:

    PROVIDERS = [
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]

    CTX_ID = 0

else:

    PROVIDERS = [
        "CPUExecutionProvider"
    ]

    CTX_ID = -1


print("providers =", PROVIDERS)


# ============================================================
# MODELS
# ============================================================

detector = get_model(
    DET_MODEL,
    providers=PROVIDERS
)

detector.prepare(
    ctx_id=CTX_ID,
    input_size=DET_SIZE,
    det_thresh=0.12
)


recognizer = get_model(
    REID_MODEL,
    providers=PROVIDERS
)

recognizer.prepare(
    ctx_id=CTX_ID
)


print("[OK] SCRFD loaded")
print("[OK] ArcFace loaded")
print("[PRIVACY] embeddings are RAM-only")


# ============================================================
# BASIC FUNCTIONS
# ============================================================

def pid_num(pid):

    return int(
        pid.split("_")[-1]
    )


def frame_num(fn):

    try:

        return int(
            os.path.splitext(fn)[0]
            .split("_")[-1]
        )

    except Exception:

        return 0


def bbox_wh(b):

    x1, y1, x2, y2 = [
        float(x)
        for x in b
    ]

    return (
        max(1.0, x2 - x1),
        max(1.0, y2 - y1)
    )


def bbox_area(b):

    w, h = bbox_wh(b)

    return w * h


def bbox_center(b):

    x1, y1, x2, y2 = [
        float(x)
        for x in b
    ]

    return np.asarray(
        [
            0.5 * (x1 + x2),
            0.5 * (y1 + y2)
        ],
        dtype=np.float32
    )


def bbox_iou(a, b):

    ax1, ay1, ax2, ay2 = [
        float(x)
        for x in a
    ]

    bx1, by1, bx2, by2 = [
        float(x)
        for x in b
    ]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)

    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(
        0.0,
        ix2 - ix1
    )

    ih = max(
        0.0,
        iy2 - iy1
    )

    inter = iw * ih

    aa = max(
        1.0,
        (ax2 - ax1)
        *
        (ay2 - ay1)
    )

    bb = max(
        1.0,
        (bx2 - bx1)
        *
        (by2 - by1)
    )

    return (
        inter
        /
        max(
            1.0,
            aa + bb - inter
        )
    )


def normalize_embedding(e):

    e = np.asarray(
        e,
        dtype=np.float32
    ).reshape(-1)

    n = float(
        np.linalg.norm(e)
    )

    if n < 1e-8:

        return None

    return e / n


# ============================================================
# READ TRACKING
# ============================================================

with open(
    TRACK_JSON,
    "r",
    encoding="utf-8"
) as f:

    frame_tracks = json.load(f)


per_pid = {}

cooccur_pairs = set()


for fn, records in frame_tracks.items():

    real_ids = []


    for r in records:

        pid = r["person_id"]

        # predicted frame不作为Re-ID模板
        if r.get(
            "predicted",
            False
        ):
            continue


        real_ids.append(
            pid
        )


        b = r["bbox"]

        w, h = bbox_wh(
            b
        )

        score = float(
            r.get(
                "score",
                0.0
            )
        )


        if (
            score
            <
            TRACK_SCORE_MIN
        ):
            continue


        if (
            w < MIN_FACE_SIZE
            or
            h < MIN_FACE_SIZE
        ):
            continue


        q = (
            score
            *
            np.sqrt(
                max(
                    1.0,
                    bbox_area(b)
                )
            )
        )


        per_pid.setdefault(
            pid,
            []
        ).append(
            {
                "frame":
                    fn,

                "frame_num":
                    frame_num(fn),

                "bbox":
                    b,

                "score":
                    score,

                "quality":
                    float(q)
            }
        )


    # 同一帧真实出现的两个ID绝不能自动合并
    real_ids = sorted(
        set(real_ids),
        key=pid_num
    )

    for a, b in itertools.combinations(
        real_ids,
        2
    ):

        cooccur_pairs.add(
            tuple(
                sorted(
                    [a, b],
                    key=pid_num
                )
            )
        )


all_pids = sorted(
    {
        r["person_id"]
        for records
        in frame_tracks.values()
        for r
        in records
    },
    key=pid_num
)


print(
    "[INFO] provisional IDs =",
    len(all_pids)
)


# ============================================================
# SAMPLE DIVERSE HIGH-QUALITY FRAMES
# ============================================================

def select_samples(items, max_n):

    if len(items) <= max_n:

        return sorted(
            items,
            key=lambda x:
                x["frame_num"]
        )


    items = sorted(
        items,
        key=lambda x:
            x["frame_num"]
    )


    # 按时间分成多个区间，
    # 每个区间取质量最好的一张。
    edges = np.linspace(
        0,
        len(items),
        max_n + 1,
        dtype=int
    )


    selected = []


    for i in range(max_n):

        part = items[
            edges[i]:
            edges[i + 1]
        ]

        if not part:
            continue


        best = max(
            part,
            key=lambda x:
                x["quality"]
        )

        selected.append(
            best
        )


    return selected


# ============================================================
# MATCH SCRFD FACE TO TRACK BBOX
# ============================================================

def detect_matching_face(
    img,
    track_bbox
):

    bboxes, kpss = detector.detect(
        img,
        input_size=DET_SIZE,
        max_num=0,
        metric="default"
    )


    if (
        bboxes is None
        or
        len(bboxes) == 0
        or
        kpss is None
    ):

        return None


    tc = bbox_center(
        track_bbox
    )

    tw, th = bbox_wh(
        track_bbox
    )

    diag = max(
        30.0,
        float(
            np.hypot(
                tw,
                th
            )
        )
    )


    best = None
    best_value = -1e9


    for i, row in enumerate(
        bboxes
    ):

        db = row[:4]

        ov = bbox_iou(
            track_bbox,
            db
        )

        dc = bbox_center(
            db
        )

        center_ratio = (
            float(
                np.linalg.norm(
                    tc - dc
                )
            )
            /
            diag
        )


        # 太远直接不认为是同一张脸
        if (
            ov < 0.12
            and
            center_ratio > 0.32
        ):

            continue


        value = (
            0.75 * ov
            -
            0.25 * center_ratio
            +
            0.05 * float(row[4])
        )


        if value > best_value:

            best_value = value

            best = {
                "bbox":
                    db.copy(),

                "kps":
                    np.asarray(
                        kpss[i],
                        dtype=np.float32
                    ),

                "score":
                    float(row[4]),

                "iou":
                    float(ov),

                "center_ratio":
                    float(center_ratio)
            }


    return best


# ============================================================
# EMBEDDING EXTRACTION
# ============================================================

def extract_embedding(
    img,
    track_bbox
):

    face = detect_matching_face(
        img,
        track_bbox
    )


    if face is None:

        return None


    try:

        aligned = face_align.norm_crop(
            img,
            landmark=face["kps"],
            image_size=112
        )


        feat = recognizer.get_feat(
            aligned
        )


        if feat is None:

            return None


        return normalize_embedding(
            feat[0]
        )


    except Exception as e:

        print(
            "[EMB ERROR]",
            repr(e)
        )

        return None


# ============================================================
# BUILD TRACKLET EMBEDDINGS
# ============================================================

tracklet_embeddings = {}

tracklet_sample_frames = {}


for pid in all_pids:

    items = per_pid.get(
        pid,
        []
    )


    selected = select_samples(
        items,
        MAX_SAMPLES_PER_ID
    )


    embs = []
    used_frames = []


    for item in selected:

        path = os.path.join(
            IMG_DIR,
            item["frame"]
        )

        img = cv2.imread(
            path
        )


        if img is None:

            continue


        emb = extract_embedding(
            img,
            item["bbox"]
        )


        if emb is None:

            continue


        embs.append(
            emb
        )

        used_frames.append(
            item["frame"]
        )


    tracklet_embeddings[
        pid
    ] = embs

    tracklet_sample_frames[
        pid
    ] = used_frames


    print(
        f"[TRACKLET] "
        f"{pid:10s} "
        f"samples={len(embs)} "
        f"frames={used_frames}"
    )


# ============================================================
# INTERNAL CONSISTENCY
# ============================================================

internal_rows = []


for pid in all_pids:

    embs = tracklet_embeddings.get(
        pid,
        []
    )


    sims = []


    if len(embs) >= 2:

        A = np.stack(
            embs,
            axis=0
        )

        S = A @ A.T


        for i in range(
            len(embs)
        ):

            for j in range(
                i + 1,
                len(embs)
            ):

                sims.append(
                    float(
                        S[i, j]
                    )
                )


    if sims:

        internal_median = float(
            np.median(sims)
        )

        internal_p10 = float(
            np.percentile(
                sims,
                10
            )
        )

        internal_min = float(
            np.min(sims)
        )

    else:

        internal_median = -1.0
        internal_p10 = -1.0
        internal_min = -1.0


    unstable = (
        len(embs) >= 3
        and
        internal_median
        <
        INTERNAL_WARN
    )


    internal_rows.append(
        {
            "person_id":
                pid,

            "samples":
                len(embs),

            "internal_median":
                internal_median,

            "internal_p10":
                internal_p10,

            "internal_min":
                internal_min,

            "unstable":
                int(unstable),

            "frames":
                "|".join(
                    tracklet_sample_frames.get(
                        pid,
                        []
                    )
                )
        }
    )


with open(
    INTERNAL_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "person_id",
            "samples",
            "internal_median",
            "internal_p10",
            "internal_min",
            "unstable",
            "frames"
        ]
    )

    writer.writeheader()

    writer.writerows(
        internal_rows
    )


# ============================================================
# PAIRWISE MULTI-FRAME COMPARISON
# ============================================================

pair_rows = []


for pid_a, pid_b in itertools.combinations(
    all_pids,
    2
):

    A = tracklet_embeddings.get(
        pid_a,
        []
    )

    B = tracklet_embeddings.get(
        pid_b,
        []
    )


    pair_key = tuple(
        sorted(
            [pid_a, pid_b],
            key=pid_num
        )
    )


    cooccur = (
        pair_key
        in
        cooccur_pairs
    )


    if (
        len(A) == 0
        or
        len(B) == 0
    ):

        robust = -1.0
        mean_best = -1.0
        max_sim = -1.0
        support_050 = 0.0
        support_055 = 0.0

    else:

        AA = np.stack(
            A,
            axis=0
        )

        BB = np.stack(
            B,
            axis=0
        )


        S = AA @ BB.T


        a_best = np.max(
            S,
            axis=1
        )

        b_best = np.max(
            S,
            axis=0
        )


        # 两边都必须稳定支持，
        # 防止单张异常帧把结果拉高。
        robust = min(
            float(
                np.median(
                    a_best
                )
            ),
            float(
                np.median(
                    b_best
                )
            )
        )


        mean_best = (
            float(
                np.mean(
                    a_best
                )
            )
            +
            float(
                np.mean(
                    b_best
                )
            )
        ) * 0.5


        max_sim = float(
            np.max(S)
        )


        support_050 = min(
            float(
                np.mean(
                    a_best >= 0.50
                )
            ),
            float(
                np.mean(
                    b_best >= 0.50
                )
            )
        )


        support_055 = min(
            float(
                np.mean(
                    a_best >= 0.55
                )
            ),
            float(
                np.mean(
                    b_best >= 0.55
                )
            )
        )


    pair_rows.append(
        {
            "person_a":
                pid_a,

            "person_b":
                pid_b,

            "samples_a":
                len(A),

            "samples_b":
                len(B),

            "cooccur":
                int(cooccur),

            "robust_similarity":
                robust,

            "mean_best_similarity":
                mean_best,

            "max_similarity":
                max_sim,

            "support_ge_050":
                support_050,

            "support_ge_055":
                support_055
        }
    )


pair_rows.sort(
    key=lambda x:
        (
            x["cooccur"],
            -x[
                "robust_similarity"
            ]
        )
)


with open(
    PAIR_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "person_a",
            "person_b",
            "samples_a",
            "samples_b",
            "cooccur",
            "robust_similarity",
            "mean_best_similarity",
            "max_similarity",
            "support_ge_050",
            "support_ge_055"
        ]
    )

    writer.writeheader()

    writer.writerows(
        pair_rows
    )


# ============================================================
# PRINT DIAGNOSTICS
# ============================================================

print()
print("==========================================")
print("INTERNAL TRACKLET CONSISTENCY")
print("==========================================")


for row in internal_rows:

    print(
        f"{row['person_id']:10s} "
        f"samples={row['samples']} "
        f"median={row['internal_median']:.3f} "
        f"p10={row['internal_p10']:.3f} "
        f"unstable={row['unstable']}"
    )


print()
print("==========================================")
print("TOP NON-COOCCURRING Re-ID CANDIDATES")
print("==========================================")


shown = 0


for row in pair_rows:

    if row["cooccur"]:
        continue

    if row[
        "robust_similarity"
    ] < 0:
        continue


    print(
        f"{row['person_a']:10s} "
        f"<-> "
        f"{row['person_b']:10s} "
        f"robust="
        f"{row['robust_similarity']:.3f} "
        f"mean="
        f"{row['mean_best_similarity']:.3f} "
        f"max="
        f"{row['max_similarity']:.3f} "
        f"sup50="
        f"{row['support_ge_050']:.2f} "
        f"sup55="
        f"{row['support_ge_055']:.2f}"
    )


    shown += 1

    if shown >= 30:

        break


print()
print("[DONE]")
print("internal:", INTERNAL_CSV)
print("pairs   :", PAIR_CSV)
print()
print(
    "[NOTE] No person_id was changed."
)
print(
    "[NOTE] No embedding was saved."
)
print("==========================================")
