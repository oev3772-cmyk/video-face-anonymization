import os
import cv2
import csv
import json
import math
import numpy as np
import onnxruntime as ort

# ============================================================
# ONNX RUNTIME GPU LIBRARY PRELOAD
#
# scrfd310 uses NVIDIA CUDA/cuDNN runtime packages installed
# under Python site-packages. Preload them before InsightFace
# creates any ONNX Runtime session.
# ============================================================

try:
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(directory="")
        print("[GPU] ONNX Runtime CUDA/cuDNN libraries preloaded")
except Exception as e:
    print(
        "[GPU PRELOAD WARNING]",
        repr(e)
    )


from insightface.model_zoo import get_model

try:
    from scipy.optimize import linear_sum_assignment
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False


# ============================================================
# PATHS
# ============================================================

BASE = "/root/dataset/video_test/test_006"

IMG_DIR = os.path.join(
    BASE,
    "images_raw"
)

OUT_JSON = os.path.join(
    BASE,
    "privacy_face_tracks.json"
)

OUT_CSV = os.path.join(
    BASE,
    "privacy_track_summary.csv"
)

OUT_REPORT = os.path.join(
    BASE,
    "privacy_tracking_report.json"
)

DEBUG_DIR = os.path.join(
    BASE,
    "privacy_tracking_debug"
)

os.makedirs(
    DEBUG_DIR,
    exist_ok=True
)


# ============================================================
# PRIVACY CONSTRAINT
#
# 原始人物 Tracking 阶段只使用：
# - face bbox
# - detection confidence
# - bbox center / size
# - temporal motion
#
# 不加载：
# - recognition model
# - ArcFace
# - identity embedding
# - Re-ID appearance feature
#
# 检测模型内部完成检测推理，
# 但本脚本不会提取、保存或使用身份表征。
# ============================================================


DET_MODEL = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "insightface",
    "buffalo_l",
    "det_10g.onnx",
)


# ============================================================
# DETECTION PARAMETERS
# ============================================================

DET_SIZE = (1280, 1280)

# 小脸较多，检测阈值不能太高
DET_SCORE_MIN = 0.15

# 新建track要求更严格
NEW_TRACK_SCORE_MIN = 0.52

MIN_FACE_SIZE = 18

# 一个track完全没有检测到后，
# 最多保留多少帧用于等待短时重连
MAX_MISSED = 18

# 输出预测框只允许很短时间，
# 防止长时间预测框漂移
MAX_PREDICTED_OUTPUT = 8

# 一个track至少匹配几次后才认为比较可靠
CONFIRM_HITS = 2


# ============================================================
# MATCHING PARAMETERS
#
# 无embedding时：
# 宁可断ID，也不要错接。
# ============================================================

MAX_CENTER_RATIO = 1.35
MAX_SCALE_RATIO = 2.50

MATCH_COST_MAX = 0.70

# 两个候选的代价太接近时认为不确定
AMBIGUITY_MARGIN = 0.055

# 如果没有IoU，则中心位置必须非常接近
NO_IOU_CENTER_LIMIT = 0.58

# ============================================================
# OCCLUSION-AWARE LOCAL RE-DETECTION
#
# 全图SCRFD漏检时，不立即放弃已经存在的track。
# 根据预测bbox只在局部区域重新检测。
# 不使用recognition / embedding / appearance Re-ID。
# ============================================================

LOCAL_REDETECT_ENABLED = True

# ROI向四周扩展
LOCAL_ROI_EXPAND = 0.40

# 局部检测阈值
LOCAL_DET_THRESH = 0.08

# ROI放大后重新检测
LOCAL_UPSCALE = 1.60

# 恢复检测中心与预测中心允许的最大距离
LOCAL_CENTER_RATIO_MAX = 0.60

# 遮挡时检测框可能明显缩小，因此尺度门限放宽
LOCAL_AREA_RATIO_MIN = 0.18
LOCAL_AREA_RATIO_MAX = 5.50

# ============================================================
# HARD SCENE CUT PROTECTION
#
# 防止上一镜头的旧track / ROI recovery
# 错误接到下一镜头的新人物。
# ============================================================

SCENE_CUT_RESET = True

# 像素平均变化
SCENE_CUT_MAD_MIN = 0.18

# HSV直方图相似度
SCENE_CUT_HIST_MAX = 0.72

SCENE_SIG_W = 160
SCENE_SIG_H = 90




# ============================================================
# PROVIDERS
# 自动适配有卡/无卡实例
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


print("==========================================")
print("[PRIVACY TRACKING]")
print("providers =", PROVIDERS)
print("scipy Hungarian =", HAVE_SCIPY)
print("[PRIVACY] recognition model NOT loaded")
print("[PRIVACY] identity embedding NOT generated")
print("==========================================")


# ============================================================
# LOAD SCRFD ONLY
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

print("[OK] SCRFD detection-only model loaded")


# ============================================================
# GEOMETRY UTILITIES
# ============================================================

def bbox_center(b):

    x1, y1, x2, y2 = [
        float(v) for v in b
    ]

    return np.array(
        [
            (x1 + x2) * 0.5,
            (y1 + y2) * 0.5
        ],
        dtype=np.float32
    )


def bbox_wh(b):

    x1, y1, x2, y2 = [
        float(v) for v in b
    ]

    return np.array(
        [
            max(1.0, x2 - x1),
            max(1.0, y2 - y1)
        ],
        dtype=np.float32
    )


def bbox_area(b):

    wh = bbox_wh(b)

    return float(
        wh[0] * wh[1]
    )


def bbox_iou(a, b):

    ax1, ay1, ax2, ay2 = [
        float(v) for v in a
    ]

    bx1, by1, bx2, by2 = [
        float(v) for v in b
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
        (ax2 - ax1) *
        (ay2 - ay1)
    )

    bb = max(
        1.0,
        (bx2 - bx1) *
        (by2 - by1)
    )

    return inter / max(
        1.0,
        aa + bb - inter
    )


def clip_bbox(b, width, height):

    x1, y1, x2, y2 = [
        float(v) for v in b
    ]

    x1 = max(
        0.0,
        min(
            width - 2.0,
            x1
        )
    )

    y1 = max(
        0.0,
        min(
            height - 2.0,
            y1
        )
    )

    x2 = max(
        x1 + 1.0,
        min(
            width - 1.0,
            x2
        )
    )

    y2 = max(
        y1 + 1.0,
        min(
            height - 1.0,
            y2
        )
    )

    return [
        x1,
        y1,
        x2,
        y2
    ]


# ============================================================
# TRACK OBJECT
# ============================================================

class Track:

    def __init__(
        self,
        track_id,
        bbox,
        score,
        frame_index
    ):

        self.track_id = int(
            track_id
        )

        self.bbox = np.asarray(
            bbox,
            dtype=np.float32
        )

        # bbox四维速度：
        # dx1 dy1 dx2 dy2
        self.velocity = np.zeros(
            4,
            dtype=np.float32
        )

        self.score = float(
            score
        )

        self.first_frame = int(
            frame_index
        )

        self.last_real_frame = int(
            frame_index
        )

        self.hits = 1

        self.missed = 0

        self.total_real = 1

        self.total_predicted = 0


    @property
    def person_id(self):

        return (
            f"person_{self.track_id}"
        )


    def predict(
        self,
        width,
        height
    ):

        pred = (
            self.bbox
            +
            self.velocity
        )

        return np.asarray(
            clip_bbox(
                pred,
                width,
                height
            ),
            dtype=np.float32
        )


    def update(
        self,
        new_bbox,
        score,
        frame_index
    ):

        new_bbox = np.asarray(
            new_bbox,
            dtype=np.float32
        )

        delta = (
            new_bbox
            -
            self.bbox
        )

        # 保守速度更新。
        # 不让某一次突然错误检测迅速改变运动趋势。
        self.velocity = (
            0.82 *
            self.velocity
            +
            0.18 *
            delta
        )

        self.bbox = (
            new_bbox
        )

        self.score = float(
            score
        )

        self.hits += 1

        self.missed = 0

        self.total_real += 1

        self.last_real_frame = int(
            frame_index
        )


    def mark_missed(
        self,
        predicted_bbox
    ):

        self.bbox = np.asarray(
            predicted_bbox,
            dtype=np.float32
        )

        # 检测丢失后运动速度逐渐衰减
        self.velocity *= 0.88

        self.missed += 1

        self.total_predicted += 1


# ============================================================
# MATCH COST
# ============================================================

def match_cost(
    predicted_bbox,
    detected_bbox
):

    iou = bbox_iou(
        predicted_bbox,
        detected_bbox
    )

    cp = bbox_center(
        predicted_bbox
    )

    cd = bbox_center(
        detected_bbox
    )

    wp = bbox_wh(
        predicted_bbox
    )

    wd = bbox_wh(
        detected_bbox
    )

    diagonal = max(
        30.0,
        0.5 * (
            float(
                np.linalg.norm(wp)
            )
            +
            float(
                np.linalg.norm(wd)
            )
        )
    )

    center_ratio = (
        float(
            np.linalg.norm(
                cp - cd
            )
        )
        /
        diagonal
    )


    area_p = bbox_area(
        predicted_bbox
    )

    area_d = bbox_area(
        detected_bbox
    )

    scale_ratio = max(
        area_p / max(
            area_d,
            1.0
        ),
        area_d / max(
            area_p,
            1.0
        )
    )


    # ==========================================
    # HARD GATES
    # ==========================================

    if (
        center_ratio
        >
        MAX_CENTER_RATIO
    ):
        return 1e6


    if (
        scale_ratio
        >
        MAX_SCALE_RATIO
    ):
        return 1e6


    # 完全不重叠时，
    # 只允许非常短距离重连
    if (
        iou < 0.01
        and
        center_ratio
        >
        NO_IOU_CENTER_LIMIT
    ):
        return 1e6


    scale_penalty = abs(
        math.log(
            max(
                scale_ratio,
                1e-6
            )
        )
    )

    scale_penalty = min(
        1.0,
        scale_penalty /
        math.log(
            MAX_SCALE_RATIO
        )
    )


    # IoU为主，
    # 位置和尺度作为辅助
    cost = (
        0.56 *
        (1.0 - iou)
        +
        0.34 *
        min(
            center_ratio,
            1.0
        )
        +
        0.10 *
        scale_penalty
    )

    return float(
        cost
    )


# ============================================================
# GLOBAL ONE-TO-ONE ASSIGNMENT
# ============================================================

def assign_tracks(
    predictions,
    detections
):

    nt = len(
        predictions
    )

    nd = len(
        detections
    )

    if nt == 0:

        return (
            [],
            [],
            list(
                range(nd)
            )
        )


    if nd == 0:

        return (
            [],
            list(
                range(nt)
            ),
            []
        )


    C = np.full(
        (nt, nd),
        1e6,
        dtype=np.float32
    )


    for i in range(nt):

        for j in range(nd):

            C[i, j] = match_cost(
                predictions[i],
                detections[j]["bbox"]
            )


    # ==========================================
    # HUNGARIAN
    # ==========================================

    proposals = []

    if HAVE_SCIPY:

        rows, cols = (
            linear_sum_assignment(
                C
            )
        )

        proposals = list(
            zip(
                rows.tolist(),
                cols.tolist()
            )
        )

    else:

        # scipy不存在时的保守贪心fallback
        temp = C.copy()

        while True:

            flat = np.argmin(
                temp
            )

            i, j = np.unravel_index(
                flat,
                temp.shape
            )

            if (
                temp[i, j]
                >=
                1e5
            ):
                break

            proposals.append(
                (
                    int(i),
                    int(j)
                )
            )

            temp[i, :] = 1e6
            temp[:, j] = 1e6


    matches = []

    used_tracks = set()
    used_detections = set()


    for ti, di in proposals:

        best_cost = float(
            C[ti, di]
        )

        if (
            best_cost
            >
            MATCH_COST_MAX
        ):
            continue


        # ======================================
        # AMBIGUITY CHECK
        #
        # 如果同一track对两个检测都差不多，
        # 特别是人群交叉时，
        # 宁可不匹配。
        # ======================================

        valid_row = C[
            ti
        ]

        valid_row = valid_row[
            valid_row < 1e5
        ]

        ambiguous = False

        if len(
            valid_row
        ) >= 2:

            sorted_costs = np.sort(
                valid_row
            )

            margin = (
                float(
                    sorted_costs[1]
                )
                -
                float(
                    sorted_costs[0]
                )
            )

            overlap = bbox_iou(
                predictions[ti],
                detections[di]["bbox"]
            )

            if (
                margin
                <
                AMBIGUITY_MARGIN
                and
                overlap < 0.20
            ):
                ambiguous = True


        if ambiguous:

            continue


        matches.append(
            (
                ti,
                di
            )
        )

        used_tracks.add(
            ti
        )

        used_detections.add(
            di
        )


    unmatched_tracks = [
        i
        for i in range(nt)
        if i not in used_tracks
    ]

    unmatched_detections = [
        j
        for j in range(nd)
        if j not in used_detections
    ]


    return (
        matches,
        unmatched_tracks,
        unmatched_detections
    )



# ============================================================
# OCCLUSION-AWARE LOCAL ROI RE-DETECTION
# ============================================================

def recover_detection_in_roi(
    img,
    predicted_bbox
):

    if not LOCAL_REDETECT_ENABLED:
        return None

    H, W = img.shape[:2]

    pb = np.asarray(
        predicted_bbox,
        dtype=np.float32
    )

    x1, y1, x2, y2 = [
        float(v)
        for v in pb
    ]

    bw = max(
        20.0,
        x2 - x1
    )

    bh = max(
        20.0,
        y2 - y1
    )

    ex = LOCAL_ROI_EXPAND * bw
    ey = LOCAL_ROI_EXPAND * bh

    rx1 = max(
        0,
        int(round(x1 - ex))
    )

    ry1 = max(
        0,
        int(round(y1 - ey))
    )

    rx2 = min(
        W,
        int(round(x2 + ex))
    )

    ry2 = min(
        H,
        int(round(y2 + ey))
    )

    if (
        rx2 <= rx1
        or
        ry2 <= ry1
    ):
        return None

    crop = img[
        ry1:ry2,
        rx1:rx2
    ]

    if crop.size == 0:
        return None

    scale = float(
        LOCAL_UPSCALE
    )

    crop_big = cv2.resize(
        crop,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    # 暂时降低SCRFD阈值，只作用于局部ROI
    old_thresh = getattr(
        detector,
        "det_thresh",
        None
    )

    try:

        detector.det_thresh = (
            LOCAL_DET_THRESH
        )

        bboxes, _ = detector.detect(
            crop_big,
            input_size=DET_SIZE,
            max_num=0,
            metric="default"
        )

    finally:

        if old_thresh is not None:
            detector.det_thresh = (
                old_thresh
            )

    if (
        bboxes is None
        or
        len(bboxes) == 0
    ):
        return None

    pred_center = bbox_center(
        pb
    )

    pred_diag = max(
        30.0,
        float(
            np.linalg.norm(
                bbox_wh(pb)
            )
        )
    )

    pred_area = max(
        1.0,
        bbox_area(pb)
    )

    best = None
    best_value = 1e9

    for row in bboxes:

        lx1, ly1, lx2, ly2, score = [
            float(v)
            for v in row[:5]
        ]

        if score < LOCAL_DET_THRESH:
            continue

        # ROI坐标 -> 原图坐标
        gb = np.asarray(
            [
                rx1 + lx1 / scale,
                ry1 + ly1 / scale,
                rx1 + lx2 / scale,
                ry1 + ly2 / scale
            ],
            dtype=np.float32
        )

        fw = float(
            gb[2] - gb[0]
        )

        fh = float(
            gb[3] - gb[1]
        )

        if (
            fw < 12
            or
            fh < 12
        ):
            continue

        center_ratio = (
            float(
                np.linalg.norm(
                    bbox_center(gb)
                    -
                    pred_center
                )
            )
            /
            pred_diag
        )

        if (
            center_ratio
            >
            LOCAL_CENTER_RATIO_MAX
        ):
            continue

        area_ratio = (
            bbox_area(gb)
            /
            pred_area
        )

        if not (
            LOCAL_AREA_RATIO_MIN
            <=
            area_ratio
            <=
            LOCAL_AREA_RATIO_MAX
        ):
            continue

        ov = bbox_iou(
            pb,
            gb
        )

        # 位置优先，其次IoU，再轻微奖励高置信度
        value = (
            0.58
            *
            center_ratio
            +
            0.37
            *
            (1.0 - ov)
            -
            0.05
            *
            min(
                score,
                1.0
            )
        )

        if value < best_value:

            best_value = value

            best = {
                "bbox": [
                    float(v)
                    for v in gb
                ],
                "score":
                    float(score),
                "roi_recovered":
                    True
            }

    return best




# ============================================================
# HARD SCENE CUT DETECTOR
# ============================================================

def build_scene_signature(img):

    small = cv2.resize(
        img,
        (
            SCENE_SIG_W,
            SCENE_SIG_H
        ),
        interpolation=cv2.INTER_AREA
    )

    gray = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2GRAY
    )

    hsv = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2HSV
    )

    hist = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        [32, 32],
        [0, 180, 0, 256]
    )

    cv2.normalize(
        hist,
        hist,
        0,
        1,
        cv2.NORM_MINMAX
    )

    return gray, hist


def detect_hard_scene_cut(
    prev_gray,
    prev_hist,
    img
):

    gray, hist = build_scene_signature(
        img
    )

    if (
        prev_gray is None
        or
        prev_hist is None
    ):
        return (
            False,
            0.0,
            1.0,
            gray,
            hist
        )

    mad = (
        float(
            np.mean(
                cv2.absdiff(
                    prev_gray,
                    gray
                )
            )
        )
        /
        255.0
    )

    hist_corr = float(
        cv2.compareHist(
            prev_hist,
            hist,
            cv2.HISTCMP_CORREL
        )
    )

    is_cut = (
        mad >= SCENE_CUT_MAD_MIN
        and
        hist_corr <= SCENE_CUT_HIST_MAX
    )

    return (
        is_cut,
        mad,
        hist_corr,
        gray,
        hist
    )



# ============================================================
# READ FRAME LIST
# ============================================================

if not os.path.isdir(
    IMG_DIR
):

    raise FileNotFoundError(
        f"images_raw not found: {IMG_DIR}"
    )


frame_files = sorted(
    [
        fn
        for fn in os.listdir(
            IMG_DIR
        )
        if (
            fn.startswith(
                "frame_"
            )
            and
            fn.lower().endswith(
                ".jpg"
            )
        )
    ]
)


print(
    "[INFO] frames =",
    len(frame_files)
)


if len(frame_files) == 0:

    raise RuntimeError(
        "No frames found in images_raw"
    )


# ============================================================
# MAIN LOOP
# ============================================================

active_tracks = []

next_track_id = 1

frame_output = {}

track_stats = {}

total_detections = 0

total_predicted_records = 0

# scene-cut runtime state
prev_scene_gray = None
prev_scene_hist = None


for frame_index, fn in enumerate(
    frame_files,
    start=1
):

    frame_path = os.path.join(
        IMG_DIR,
        fn
    )

    img = cv2.imread(
        frame_path
    )

    if img is None:

        print(
            "[WARN] cannot read:",
            fn
        )

        continue


    height, width = img.shape[:2]


    # ========================================================
    # HARD SCENE CUT
    #
    # 镜头发生明显硬切时：
    # 旧bbox / motion / ROI recovery不得跨镜头继承。
    # ========================================================

    (
        scene_cut,
        scene_mad,
        scene_hist_corr,
        current_scene_gray,
        current_scene_hist
    ) = detect_hard_scene_cut(
        prev_scene_gray,
        prev_scene_hist,
        img
    )

    prev_scene_gray = current_scene_gray
    prev_scene_hist = current_scene_hist


    if (
        SCENE_CUT_RESET
        and
        scene_cut
    ):

        print(
            f"[SCENE CUT] "
            f"{fn} "
            f"MAD={scene_mad:.3f} "
            f"HIST={scene_hist_corr:.3f} "
            f"-> reset "
            f"{len(active_tracks)} "
            f"active tracks"
        )

        # 关键：
        # 旧人物绝对不能跨镜头使用motion/ROI恢复。
        active_tracks = []


    # ========================================================
    # SCRFD DETECTION
    #
    # detector.detect()可能内部返回辅助数据，
    # 这里只使用bboxes。
    # 不保存/使用关键点或身份特征。
    # ========================================================

    bboxes, _ = detector.detect(
        img,
        input_size=DET_SIZE,
        max_num=0,
        metric="default"
    )


    detections = []


    if bboxes is not None:

        for row in bboxes:

            x1, y1, x2, y2, score = [
                float(v)
                for v in row[:5]
            ]

            face_w = (
                x2 - x1
            )

            face_h = (
                y2 - y1
            )


            if (
                score
                <
                DET_SCORE_MIN
            ):
                continue


            if (
                face_w
                <
                MIN_FACE_SIZE
                or
                face_h
                <
                MIN_FACE_SIZE
            ):
                continue


            detections.append(
                {
                    "bbox": [
                        x1,
                        y1,
                        x2,
                        y2
                    ],
                    "score":
                        score
                }
            )


    total_detections += len(
        detections
    )


    # ========================================================
    # PREDICT CURRENT TRACK POSITIONS
    # ========================================================

    predictions = [
        track.predict(
            width,
            height
        )
        for track
        in active_tracks
    ]


    (
        matches,
        unmatched_track_indices,
        unmatched_detection_indices
    ) = assign_tracks(
        predictions,
        detections
    )


    current_records = []


    # ========================================================
    # UPDATE MATCHED
    # ========================================================

    for track_index, detection_index in matches:

        track = active_tracks[
            track_index
        ]

        det = detections[
            detection_index
        ]

        track.update(
            det["bbox"],
            det["score"],
            frame_index
        )


        pid = (
            track.person_id
        )


        current_records.append(
            {
                "person_id":
                    pid,

                "bbox": [
                    round(
                        float(v),
                        2
                    )
                    for v
                    in track.bbox
                ],

                "score":
                    round(
                        float(
                            track.score
                        ),
                        4
                    ),

                "predicted":
                    False
            }
        )


        if pid not in track_stats:

            track_stats[pid] = {
                "first_frame":
                    frame_index,

                "last_frame":
                    frame_index,

                "actual_frames":
                    0,

                "predicted_frames":
                    0
            }


        track_stats[pid][
            "last_frame"
        ] = frame_index

        track_stats[pid][
            "actual_frames"
        ] += 1



    # ========================================================
    # OCCLUSION-AWARE ROI RECOVERY
    #
    # 全图SCRFD没有匹配到已有track时，
    # 在该track预测位置附近局部重新检测。
    # ========================================================

    recovered_track_indices = set()

    for track_index in unmatched_track_indices:

        track = active_tracks[
            track_index
        ]

        predicted_bbox = predictions[
            track_index
        ]

        recovered = (
            recover_detection_in_roi(
                img,
                predicted_bbox
            )
        )

        if recovered is None:
            continue


        # ====================================================
        # ROI RECOVERY DEDUP GATE
        #
        # 如果当前全图SCRFD已经检测到了同一位置的人脸，
        # ROI recovery不得再把旧track恢复到这张新脸上。
        #
        # 这主要防止：
        # 上一镜头person_A
        #        ↓
        # 硬切新镜头
        #        ↓
        # 当前正常检测创建person_B
        #        +
        # ROI recovery错误把person_A接到person_B
        # ====================================================

        recovered_bbox = np.asarray(
            recovered["bbox"],
            dtype=np.float32
        )

        duplicate_with_global = False
        duplicate_reason = ""


        for global_det in detections:

            global_bbox = np.asarray(
                global_det["bbox"],
                dtype=np.float32
            )

            ov = bbox_iou(
                recovered_bbox,
                global_bbox
            )


            rc = bbox_center(
                recovered_bbox
            )

            gc = bbox_center(
                global_bbox
            )


            rw, rh = bbox_wh(
                recovered_bbox
            )

            gw, gh = bbox_wh(
                global_bbox
            )


            norm_diag = max(
                30.0,
                0.5 * (
                    float(
                        np.hypot(
                            rw,
                            rh
                        )
                    )
                    +
                    float(
                        np.hypot(
                            gw,
                            gh
                        )
                    )
                )
            )


            center_ratio = (
                float(
                    np.linalg.norm(
                        rc - gc
                    )
                )
                /
                norm_diag
            )


            # ------------------------------------------------
            # 两个框明显属于同一张脸：
            # 优先相信全图SCRFD，
            # 禁止旧track的ROI恢复。
            # ------------------------------------------------

            if (
                ov >= 0.30
                or
                center_ratio <= 0.18
            ):

                duplicate_with_global = True

                duplicate_reason = (
                    f"iou={ov:.3f} "
                    f"center={center_ratio:.3f}"
                )

                break


        if duplicate_with_global:

            print(
                f"[ROI RECOVER BLOCK] "
                f"{fn} "
                f"{track.person_id} "
                f"overlaps global face: "
                f"{duplicate_reason}"
            )

            continue


        track.update(
            recovered["bbox"],
            recovered["score"],
            frame_index
        )

        recovered_track_indices.add(
            track_index
        )

        pid = track.person_id

        current_records.append(
            {
                "person_id":
                    pid,

                "bbox": [
                    round(
                        float(v),
                        2
                    )
                    for v
                    in track.bbox
                ],

                "score":
                    round(
                        float(
                            track.score
                        ),
                        4
                    ),

                "predicted":
                    False,

                "roi_recovered":
                    True
            }
        )

        if pid not in track_stats:

            track_stats[pid] = {
                "first_frame":
                    frame_index,

                "last_frame":
                    frame_index,

                "actual_frames":
                    0,

                "predicted_frames":
                    0
            }

        track_stats[pid][
            "last_frame"
        ] = frame_index

        track_stats[pid][
            "actual_frames"
        ] += 1

        total_detections += 1

        print(
            f"[ROI RECOVER] "
            f"{fn} "
            f"{pid} "
            f"score="
            f"{recovered['score']:.3f}"
        )


    unmatched_track_indices = [
        i
        for i
        in unmatched_track_indices
        if i
        not in recovered_track_indices
    ]


    # ========================================================
    # MISSED TRACKS
    # ========================================================

    for track_index in unmatched_track_indices:

        track = active_tracks[
            track_index
        ]

        predicted_bbox = predictions[
            track_index
        ]

        track.mark_missed(
            predicted_bbox
        )


        pid = (
            track.person_id
        )


        # 只对已经有至少两次真实观测的track
        # 做非常短期的预测输出
        if (
            track.hits
            >=
            CONFIRM_HITS
            and
            track.missed
            <=
            MAX_PREDICTED_OUTPUT
        ):

            current_records.append(
                {
                    "person_id":
                        pid,

                    "bbox": [
                        round(
                            float(v),
                            2
                        )
                        for v
                        in track.bbox
                    ],

                    "score":
                        0.0,

                    "predicted":
                        True
                }
            )


            total_predicted_records += 1


            if pid not in track_stats:

                track_stats[pid] = {
                    "first_frame":
                        frame_index,

                    "last_frame":
                        frame_index,

                    "actual_frames":
                        0,

                    "predicted_frames":
                        0
                }


            track_stats[pid][
                "last_frame"
            ] = frame_index

            track_stats[pid][
                "predicted_frames"
            ] += 1


    # ========================================================
    # CREATE NEW TRACKS
    # ========================================================

    for detection_index in unmatched_detection_indices:

        det = detections[
            detection_index
        ]


        if (
            det["score"]
            <
            NEW_TRACK_SCORE_MIN
        ):

            continue


        track = Track(
            track_id=
                next_track_id,

            bbox=
                det["bbox"],

            score=
                det["score"],

            frame_index=
                frame_index
        )


        next_track_id += 1


        active_tracks.append(
            track
        )


        pid = (
            track.person_id
        )


        current_records.append(
            {
                "person_id":
                    pid,

                "bbox": [
                    round(
                        float(v),
                        2
                    )
                    for v
                    in track.bbox
                ],

                "score":
                    round(
                        float(
                            track.score
                        ),
                        4
                    ),

                "predicted":
                    False
            }
        )


        track_stats[pid] = {
            "first_frame":
                frame_index,

            "last_frame":
                frame_index,

            "actual_frames":
                1,

            "predicted_frames":
                0
        }


    # ========================================================
    # DELETE STALE TRACKS
    # ========================================================

    active_tracks = [
        t
        for t
        in active_tracks
        if (
            t.missed
            <=
            MAX_MISSED
        )
    ]


    # ========================================================
    # SORT BY PERSON NUMBER
    # ========================================================

    current_records = sorted(
        current_records,
        key=lambda r:
            int(
                r[
                    "person_id"
                ].split(
                    "_"
                )[-1]
            )
    )


    frame_output[
        fn
    ] = current_records


    # ========================================================
    # DEBUG VISUALIZATION
    # ========================================================

    dbg = img.copy()


    for r in current_records:

        x1, y1, x2, y2 = [
            int(
                round(v)
            )
            for v
            in r["bbox"]
        ]


        if r[
            "predicted"
        ]:

            color = (
                0,
                165,
                255
            )

            suffix = " PRED"

        else:

            color = (
                0,
                255,
                0
            )

            suffix = ""


        cv2.rectangle(
            dbg,
            (x1, y1),
            (x2, y2),
            color,
            2
        )


        label = (
            r["person_id"]
            +
            suffix
        )


        cv2.putText(
            dbg,
            label,
            (
                x1,
                max(
                    22,
                    y1 - 7
                )
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA
        )


    cv2.imwrite(
        os.path.join(
            DEBUG_DIR,
            fn
        ),
        dbg
    )


    if (
        frame_index
        %
        10
        ==
        0
        or
        frame_index
        ==
        len(
            frame_files
        )
    ):

        print(
            f"[DONE] "
            f"{frame_index}/"
            f"{len(frame_files)} "
            f"detections="
            f"{len(detections)} "
            f"active="
            f"{len(active_tracks)}"
        )


# ============================================================
# SAVE JSON
# ============================================================

with open(
    OUT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        frame_output,
        f,
        ensure_ascii=False,
        indent=2
    )


# ============================================================
# SAVE SUMMARY CSV
# ============================================================

def pid_number(pid):

    return int(
        pid.split(
            "_"
        )[-1]
    )


with open(
    OUT_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.writer(
        f
    )

    writer.writerow(
        [
            "person_id",
            "first_frame",
            "last_frame",
            "actual_frames",
            "predicted_frames"
        ]
    )


    for pid in sorted(
        track_stats,
        key=pid_number
    ):

        s = track_stats[
            pid
        ]

        writer.writerow(
            [
                pid,
                s[
                    "first_frame"
                ],
                s[
                    "last_frame"
                ],
                s[
                    "actual_frames"
                ],
                s[
                    "predicted_frames"
                ]
            ]
        )


# ============================================================
# SAVE REPORT
# ============================================================

report = {
    "frames":
        len(
            frame_files
        ),

    "total_tracks":
        len(
            track_stats
        ),

    "total_detection_records":
        total_detections,

    "total_predicted_records":
        total_predicted_records,

    "tracking_method": {
        "detector":
            "SCRFD detection-only",

        "association":
            (
                "bbox IoU + center motion + "
                "scale + global one-to-one assignment"
            ),

        "identity_embedding":
            False,

        "face_recognition":
            False,

        "appearance_reid":
            False
    }
}


with open(
    OUT_REPORT,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=2
    )


print()
print("==========================================")
print("[ALL DONE]")
print("tracks :", OUT_JSON)
print("summary:", OUT_CSV)
print("report :", OUT_REPORT)
print("debug  :", DEBUG_DIR)
print()
print(
    "[PRIVACY] Original faces were NOT "
    "processed by a recognition model."
)
print(
    "[PRIVACY] No identity embedding / "
    "appearance Re-ID feature generated."
)
print("==========================================")
