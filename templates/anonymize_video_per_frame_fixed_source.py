import os
import glob
import json
import cv2
import onnxruntime as ort

from insightface.app import FaceAnalysis
from insightface.model_zoo import get_model


# ============================================================
# CUDA
# ============================================================

if hasattr(ort, "preload_dlls"):
    ort.preload_dlls(directory="")
    print("[GPU] ONNX Runtime CUDA/cuDNN libraries preloaded")


PROVIDERS = [
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]

CTX_ID = 0


# ============================================================
# PATHS
#
# run_pipeline.sh 会把这个 BASE 占位符替换成本次 RUN_DIR
# ============================================================

BASE = "/root/dataset/video_test/test_006"

IMAGE_DIR = os.path.join(
    BASE,
    "images_raw"
)

TRACK_JSON = os.path.join(
    BASE,
    "privacy_face_tracks.json"
)

SOURCE_DIR = os.path.join(
    BASE,
    "anonymous_sources_privacy_final"
)

OUT_DIR = os.path.join(
    BASE,
    "privacy_per_frame_fixed_source_results"
)

REPORT_JSON = os.path.join(
    BASE,
    "privacy_per_frame_fixed_source_report.json"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


MAX_FRAMES = int(
    os.environ.get(
        "MAX_FRAMES",
        "0"
    )
)


# ============================================================
# MODELS
# ============================================================

MODEL_ROOT = (
    "/root/rivermind-data/dataset/models/"
    "insightface"
)

REC_MODEL = (
    "/root/rivermind-data/dataset/models/"
    "insightface/models/buffalo_l/"
    "w600k_r50.onnx"
)

SWAPPER_MODEL = (
    "/root/rivermind-data/dataset/models/"
    "insightface/models/inswapper/"
    "inswapper_128.onnx"
)


# ============================================================
# SETTINGS
#
# 正式渲染策略：
#
# 最终 tracking bbox
#       ↓
# 当前帧重新检测
#       ↓
# IoU 匹配当前 target face
#       ↓
# 固定 person_id anonymous source
#       ↓
# 每帧独立 InSwapper
#
# 不使用：
# - Every5
# - anchor propagation
# - landmark propagation
# - scheduled refresh
# ============================================================

DET_THRESH = 0.05
IOU_MIN = 0.15
DET_SIZE = (1280, 1280)


print("============================================================")
print("[PER-FRAME FIXED-SOURCE ANONYMIZATION]")
print("fixed anonymous identity = ENABLED")
print("per-frame InSwapper      = ENABLED")
print("Every5 refresh           = DISABLED")
print("anchor propagation       = DISABLED")
print("============================================================")


# ============================================================
# HELPERS
# ============================================================

def bbox_iou(a, b):

    ax1, ay1, ax2, ay2 = [
        float(x) for x in a
    ]

    bx1, by1, bx2, by2 = [
        float(x) for x in b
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

    area_a = max(
        0.0,
        ax2 - ax1
    ) * max(
        0.0,
        ay2 - ay1
    )

    area_b = max(
        0.0,
        bx2 - bx1
    ) * max(
        0.0,
        by2 - by1
    )

    union = (
        area_a
        +
        area_b
        -
        inter
        +
        1e-6
    )

    return inter / union


def blur_bbox(img, bbox):

    out = img.copy()

    H, W = out.shape[:2]

    x1, y1, x2, y2 = [
        int(round(float(x)))
        for x in bbox
    ]

    x1 = max(0, min(W - 1, x1))
    y1 = max(0, min(H - 1, y1))

    x2 = max(
        x1 + 1,
        min(W, x2)
    )

    y2 = max(
        y1 + 1,
        min(H, y2)
    )

    roi = out[
        y1:y2,
        x1:x2
    ]

    if roi.size == 0:
        return out

    h, w = roi.shape[:2]

    k = max(
        11,
        int(
            min(h, w)
            *
            0.20
        )
    )

    if k % 2 == 0:
        k += 1

    k = min(
        k,
        99
    )

    roi = cv2.GaussianBlur(
        roi,
        (k, k),
        0
    )

    out[
        y1:y2,
        x1:x2
    ] = roi

    return out


# ============================================================
# LOAD FINAL TRACKS
#
# 这里读取的是 Split + Stitch 后已经提升到 canonical
# filename 的最终 person_id。
# ============================================================

with open(
    TRACK_JSON,
    "r",
    encoding="utf-8"
) as f:

    tracks = json.load(f)


frame_files = sorted(
    tracks.keys()
)

if MAX_FRAMES > 0:

    frame_files = frame_files[
        :MAX_FRAMES
    ]


print(
    "[INFO] frames =",
    len(frame_files)
)


# ============================================================
# TARGET FACE DETECTOR
#
# 对原始真人：
# ONLY detection
# NO recognition
# NO persistent identity embedding
# ============================================================

print("[LOAD] target face detector")

detector = FaceAnalysis(
    name="buffalo_l",
    root=MODEL_ROOT,
    allowed_modules=[
        "detection"
    ],
    providers=PROVIDERS
)

detector.prepare(
    ctx_id=CTX_ID,
    det_size=DET_SIZE,
    det_thresh=DET_THRESH
)


# ============================================================
# SOURCE RECOGNIZER
#
# recognition ONLY processes AI anonymous sources.
# ============================================================

print("[LOAD] synthetic-source recognizer")

recognizer = get_model(
    REC_MODEL,
    providers=PROVIDERS
)

recognizer.prepare(
    ctx_id=CTX_ID
)


# ============================================================
# INSWAPPER
# ============================================================

print("[LOAD] InSwapper")

swapper = get_model(
    SWAPPER_MODEL,
    providers=PROVIDERS
)


# ============================================================
# LOAD FIXED ANONYMOUS SOURCE FOR EACH FINAL PERSON_ID
# ============================================================

source_faces = {}

source_paths = sorted(
    glob.glob(
        os.path.join(
            SOURCE_DIR,
            "person_*_source.*"
        )
    )
)


for src_path in source_paths:

    name = os.path.basename(
        src_path
    )

    pid = name.split(
        "_source"
    )[0]

    src_img = cv2.imread(
        src_path
    )

    if src_img is None:

        print(
            "[SOURCE SKIP]",
            pid,
            "read failed"
        )

        continue


    faces = detector.get(
        src_img
    )

    if not faces:

        print(
            "[SOURCE SKIP]",
            pid,
            "no face"
        )

        continue


    face = max(
        faces,
        key=lambda f:
            float(
                (
                    f.bbox[2]
                    -
                    f.bbox[0]
                )
                *
                (
                    f.bbox[3]
                    -
                    f.bbox[1]
                )
            )
    )


    # embedding仅针对AI生成匿名source
    recognizer.get(
        src_img,
        face
    )


    if (
        not hasattr(
            face,
            "normed_embedding"
        )
        or
        face.normed_embedding is None
    ):

        print(
            "[SOURCE SKIP]",
            pid,
            "embedding failed"
        )

        continue


    source_faces[
        pid
    ] = face

    print(
        "[SOURCE OK]",
        pid
    )


print(
    "[INFO] usable anonymous sources =",
    len(source_faces)
)


# ============================================================
# MAIN
# ============================================================

stats = {
    "frames": 0,
    "track_records": 0,

    "swap_success": 0,

    "no_source": 0,
    "no_detection_match": 0,
    "swap_error": 0,

    "predicted_track_records": 0,
}


for frame_index, fn in enumerate(
    frame_files,
    start=1
):

    path = os.path.join(
        IMAGE_DIR,
        fn
    )

    original = cv2.imread(
        path
    )

    if original is None:

        print(
            "[FRAME SKIP]",
            fn
        )

        continue


    result = original.copy()


    # 每一帧重新检测当前真实脸
    detected_faces = detector.get(
        original
    )


    records = tracks.get(
        fn,
        []
    )


    stats[
        "frames"
    ] += 1

    stats[
        "track_records"
    ] += len(
        records
    )


    # --------------------------------------------------------
    # 同一 detection 不能同时分给两个 person
    # --------------------------------------------------------

    used_faces = set()


    # 大脸优先匹配
    records = sorted(
        records,
        key=lambda r:
            (
                float(r["bbox"][2])
                -
                float(r["bbox"][0])
            )
            *
            (
                float(r["bbox"][3])
                -
                float(r["bbox"][1])
            ),
        reverse=True
    )


    for r in records:

        pid = r[
            "person_id"
        ]

        track_bbox = r[
            "bbox"
        ]


        if r.get(
            "predicted",
            False
        ):

            stats[
                "predicted_track_records"
            ] += 1


        # ----------------------------------------------------
        # source不存在 -> privacy fallback
        # ----------------------------------------------------

        if pid not in source_faces:

            result = blur_bbox(
                result,
                track_bbox
            )

            stats[
                "no_source"
            ] += 1

            continue


        # ----------------------------------------------------
        # 当前track bbox 与当前SCRFD detection做IoU匹配
        # ----------------------------------------------------

        best_idx = None
        best_face = None
        best_iou = 0.0


        for idx, face in enumerate(
            detected_faces
        ):

            if idx in used_faces:
                continue


            iou = bbox_iou(
                track_bbox,
                face.bbox
            )


            if iou > best_iou:

                best_iou = iou
                best_face = face
                best_idx = idx


        # ----------------------------------------------------
        # 没有可靠当前脸 -> blur
        # ----------------------------------------------------

        if (
            best_face is None
            or
            best_iou < IOU_MIN
        ):

            result = blur_bbox(
                result,
                track_bbox
            )

            stats[
                "no_detection_match"
            ] += 1

            continue


        # 当前 detection 已归属于这个 person
        used_faces.add(
            best_idx
        )


        # ----------------------------------------------------
        # FIXED IDENTITY + PER-FRAME RE-SYNTHESIS
        # ----------------------------------------------------

        try:

            result = swapper.get(
                result,
                best_face,
                source_faces[
                    pid
                ],
                paste_back=True
            )

            stats[
                "swap_success"
            ] += 1


        except Exception as e:

            print(
                "[SWAP ERROR]",
                fn,
                pid,
                repr(e)
            )

            result = blur_bbox(
                result,
                track_bbox
            )

            stats[
                "swap_error"
            ] += 1


    out_path = os.path.join(
        OUT_DIR,
        fn
    )


    cv2.imwrite(
        out_path,
        result
    )


    if (
        frame_index == 1
        or
        frame_index % 25 == 0
    ):

        print(
            f"[FRAME] "
            f"{frame_index}/"
            f"{len(frame_files)} "
            f"{fn}"
        )


# ============================================================
# REPORT
# ============================================================

with open(
    REPORT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        stats,
        f,
        ensure_ascii=False,
        indent=2
    )


print()
print("============================================================")
print("[DONE] PER-FRAME FIXED-SOURCE ANONYMIZATION")
print("============================================================")

for k, v in stats.items():

    print(
        k,
        "=",
        v
    )

print()
print(
    "results =",
    OUT_DIR
)

print(
    "report  =",
    REPORT_JSON
)
