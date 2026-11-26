import os
import cv2
import json
import math
import numpy as np
import onnxruntime as ort

from insightface.model_zoo import get_model
from insightface.app.common import Face


# ============================================================
# PATH
# ============================================================

BASE="/root/dataset/video_test/test_006"

IMG_DIR=os.path.join(
    BASE,
    "images_raw"
)

TRACK_JSON=os.path.join(
    BASE,
    "privacy_face_tracks.json"
)

SOURCE_DIR=os.path.join(
    BASE,
    "anonymous_sources_privacy_final"
)

OUT_DIR=os.path.join(
    BASE,
    "privacy_every5_v3_5_results"
)

COMPARE_DIR=os.path.join(
    BASE,
    "privacy_every5_v3_5_compare"
)

REPORT_JSON=os.path.join(
    BASE,
    "privacy_every5_v3_5_report.json"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)

os.makedirs(
    COMPARE_DIR,
    exist_ok=True
)


# ============================================================
# SETTINGS
# ============================================================

KEY_INTERVAL=5

DET_SIZE=(1280,1280)

# 可以先只跑100帧测试
# 默认0 = 全部
MAX_FRAMES=int(
    os.environ.get(
        "MAX_FRAMES",
        "0"
    )
)

# landmark propagation允许范围
MIN_SCALE=0.65
MAX_SCALE=1.55

MAX_ROTATION_DEG=35.0

# landmark平均重投影误差
MAX_REPROJ_RATIO=0.10


# ============================================================
# V3 ANTI-MISPASTE HARD GATES
# ============================================================

# tracking bbox 与当前 SCRFD face：
# IoU 与中心距离至少满足其一
TRACK_IOU_MIN = 0.15
TRACK_CENTER_MAX = 0.30

# 相邻有效帧中心跳变上限
FRAME_CENTER_JUMP_MAX = 0.35

# 相邻有效帧脸面积变化
AREA_RATIO_MIN = 0.55
AREA_RATIO_MAX = 1.80

# landmark 相邻帧几何门限
GATE_SCALE_MIN = 0.65
GATE_SCALE_MAX = 1.55

GATE_ROTATION_MAX_DEG = 35.0

GATE_REPROJ_MAX_RATIO = 0.10

# bbox fallback 最多只允许连续1帧
MAX_BBOX_FALLBACK_FRAMES = 1

# 连续2帧目标不可信 -> LOST
MAX_INVALID_STREAK = 2

# ============================================================
# V3.2 OCCLUSION / REAPPEARANCE
# ============================================================

# 短时遮挡：
# 旧匿名anchor最多休眠6帧。
# 休眠期间绝不把旧脸继续贴出去。
DORMANT_TTL_FRAMES = 6

# 遮挡后重新出现：
# 旧匿名结果 -> 新匿名结果
# 两帧完成过渡。
REAPPEAR_NEW_WEIGHT_1 = 0.60
REAPPEAR_NEW_WEIGHT_2 = 0.88


# ============================================================
# V3.2 SIDE FACE / POSE REFRESH
# ============================================================

# nose相对双眼中心的水平偏移 / 双眼距离
# 仅作为粗姿态变化指标，不用于身份识别。
SIDE_YAW_PROXY_THRESHOLD = 0.18

# 相邻帧姿态变化超过该值，提前模型刷新
POSE_DELTA_REFRESH = 0.08

# 明显侧脸时最多允许2帧不重新跑InSwapper
SIDE_FACE_MAX_MODEL_GAP = 1

# ============================================================
# V3.5 PROFILE LOCK / HYSTERESIS
# ============================================================

# 进入侧脸模式
PROFILE_ENTER_YAW = 0.18

# 退出阈值必须明显低于进入阈值
PROFILE_EXIT_YAW = 0.12

# 连续稳定3帧才能退出PROFILE
PROFILE_EXIT_CONFIRM = 3

# PROFILE期间禁止landmark smoothing
PROFILE_DISABLE_KPS_SMOOTH = True


# ============================================================
# V3.3 STRICT OWNER / OCCLUSION GATES
# ============================================================

# 当前检测脸必须和person_id当前track高度对应
V33_OWNER_IOU_MIN = 0.08

V33_OWNER_CENTER_MAX = 0.23

# detection face中心允许在track bbox外扩8%的范围内
V33_OWNER_BOX_EXPAND = 0.08

# detection face面积 / tracking bbox面积
V33_FACE_AREA_RATIO_MIN = 0.35
V33_FACE_AREA_RATIO_MAX = 2.20


# ============================================================
# FOREGROUND OCCLUSION
# ============================================================

# 其它人的bbox覆盖owner达到该比例
V33_FOREGROUND_OVERLAP = 0.22

# 且其它bbox比owner明显大
V33_FOREGROUND_AREA_RATIO = 1.30


# ============================================================
# REAPPEARANCE
# ============================================================

# 被遮挡后重新出现必须连续确认2帧
V33_REAPPEAR_CONFIRM_FRAMES = 2


# ============================================================
# SAFETY
# ============================================================

# V3.3完全关闭“检测不到脸时继续用旧bbox贴脸”
# 宁可blur，不允许旧anchor误贴到前景路人。
V33_DISABLE_BBOX_FALLBACK = True




# ============================================================
# MODEL PATH
# ============================================================

DET_MODEL=(
    "/root/rivermind-data/dataset/models/"
    "insightface/models/buffalo_l/det_10g.onnx"
)

REC_MODEL=(
    "/root/rivermind-data/dataset/models/"
    "insightface/models/buffalo_l/w600k_r50.onnx"
)

SWAPPER_CANDIDATES=[
    "/root/rivermind-data/dataset/models/insightface/models/inswapper/inswapper_128.onnx",
    "/root/dataset/models/insightface/models/inswapper/inswapper_128.onnx",
    "/root/.insightface/models/inswapper/inswapper_128.onnx",
]


# ============================================================
# PROVIDER
# ============================================================

available=ort.get_available_providers()

if "CUDAExecutionProvider" in available:
    PROVIDERS=[
        "CUDAExecutionProvider",
        "CPUExecutionProvider"
    ]
    CTX_ID=0
else:
    PROVIDERS=[
        "CPUExecutionProvider"
    ]
    CTX_ID=-1


print("==========================================")
print("[EVERY5 V3.5 - PROFILE LOCK]")
print("providers =",PROVIDERS)
print("key interval =",KEY_INTERVAL)
print("Dense optical flow = DISABLED")
print("5-point similarity propagation = ENABLED")
print("==========================================")


# ============================================================
# LOAD MODELS
# ============================================================

swapper_path=None

for p in SWAPPER_CANDIDATES:
    if os.path.exists(p):
        swapper_path=p
        break

if swapper_path is None:
    raise FileNotFoundError(
        "inswapper_128.onnx not found"
    )


detector=get_model(
    DET_MODEL,
    providers=PROVIDERS
)

detector.prepare(
    ctx_id=CTX_ID,
    input_size=DET_SIZE,
    det_thresh=0.15
)


# ONLY AI SOURCE
source_recognizer=get_model(
    REC_MODEL,
    providers=PROVIDERS
)

source_recognizer.prepare(
    ctx_id=CTX_ID
)


swapper=get_model(
    swapper_path,
    providers=PROVIDERS
)


print("[OK] models loaded")


# ============================================================
# LOAD TRACKS
# ============================================================

with open(
    TRACK_JSON,
    "r",
    encoding="utf-8"
) as f:
    tracks=json.load(f)


# ============================================================
# GEOMETRY
# ============================================================

def bbox_iou(a,b):

    ax1,ay1,ax2,ay2=[
        float(x) for x in a
    ]

    bx1,by1,bx2,by2=[
        float(x) for x in b
    ]

    ix1=max(ax1,bx1)
    iy1=max(ay1,by1)

    ix2=min(ax2,bx2)
    iy2=min(ay2,by2)

    iw=max(0.0,ix2-ix1)
    ih=max(0.0,iy2-iy1)

    inter=iw*ih

    aa=max(
        1.0,
        (ax2-ax1)*(ay2-ay1)
    )

    bb=max(
        1.0,
        (bx2-bx1)*(by2-by1)
    )

    return inter/max(
        1.0,
        aa+bb-inter
    )


def bbox_center(b):

    return np.array(
        [
            (float(b[0])+float(b[2]))*0.5,
            (float(b[1])+float(b[3]))*0.5
        ],
        dtype=np.float32
    )


# ============================================================
# TARGET DETECTION
#
# 原人物：
# only bbox + 5-point kps
#
# 不运行recognition。
# ============================================================

def detect_targets(img):

    bboxes,kpss=detector.detect(
        img,
        input_size=DET_SIZE,
        max_num=0,
        metric="default"
    )

    faces=[]

    if bboxes is None:
        return faces

    for i,b in enumerate(bboxes):

        if float(b[4])<0.20:
            continue

        faces.append(
            Face(
                bbox=np.asarray(
                    b[:4],
                    dtype=np.float32
                ),

                kps=np.asarray(
                    kpss[i],
                    dtype=np.float32
                ),

                det_score=float(b[4])
            )
        )

    return faces


# ============================================================
# TRACK -> CURRENT FACE
# ============================================================

def match_tracks(records,faces):

    mapping={}

    used=set()

    for r in records:

        tb=np.asarray(
            r["bbox"],
            dtype=np.float32
        )

        tc=bbox_center(tb)

        tw=max(
            20.0,
            float(tb[2]-tb[0])
        )

        th=max(
            20.0,
            float(tb[3]-tb[1])
        )

        norm=max(
            30.0,
            float(np.hypot(tw,th))
        )

        best=None
        best_cost=1e9

        for j,f in enumerate(faces):

            if j in used:
                continue

            fb=np.asarray(
                f.bbox,
                dtype=np.float32
            )

            ov=bbox_iou(
                tb,
                fb
            )

            dist=float(
                np.linalg.norm(
                    tc-bbox_center(fb)
                )
            )/norm

            if (
                ov<0.01
                and
                dist>0.70
            ):
                continue

            cost=(
                0.75*(1.0-ov)
                +
                0.25*min(dist,1.0)
            )

            if cost<best_cost:
                best_cost=cost
                best=j

        if best is not None:

            mapping[
                r["person_id"]
            ]=faces[best]

            used.add(best)

    return mapping


# ============================================================
# LOAD ANONYMOUS SOURCE
#
# Recognition只处理AI生成source。
# ============================================================

def load_source(path):

    img=cv2.imread(path)

    if img is None:
        return None

    bboxes,kpss=detector.detect(
        img,
        input_size=DET_SIZE,
        max_num=0,
        metric="default"
    )

    if (
        bboxes is None
        or
        len(bboxes)==0
    ):
        return None


    # 如果有多个，选择score*area最大的
    best=None
    best_value=-1

    for i,b in enumerate(bboxes):

        score=float(b[4])

        fw=float(b[2]-b[0])
        fh=float(b[3]-b[1])

        value=score*fw*fh

        if (
            score>=0.25
            and
            fw>=80
            and
            fh>=80
            and
            value>best_value
        ):
            best=i
            best_value=value


    if best is None:
        return None


    b=bboxes[best]

    face=Face(
        bbox=np.asarray(
            b[:4],
            dtype=np.float32
        ),

        kps=np.asarray(
            kpss[best],
            dtype=np.float32
        ),

        det_score=float(b[4])
    )


    # ONLY synthetic AI face
    source_recognizer.get(
        img,
        face
    )

    return face


source_faces={}


for fn in os.listdir(SOURCE_DIR):

    if not fn.endswith(
        "_source.jpg"
    ):
        continue

    pid=fn.replace(
        "_source.jpg",
        ""
    )

    f=load_source(
        os.path.join(
            SOURCE_DIR,
            fn
        )
    )

    if f is not None:

        source_faces[pid]=f

        print(
            "[SOURCE OK]",
            pid
        )

    else:

        print(
            "[SOURCE BAD]",
            pid
        )


print(
    "[SOURCE COUNT]",
    len(source_faces)
)


# ============================================================
# LANDMARK SMOOTHING
#
# 只保存运行期坐标。
# 不作为身份特征。
# ============================================================

last_kps={}


def smooth_kps(pid,kps,bbox):

    raw=np.asarray(
        kps,
        dtype=np.float32
    )

    if pid not in last_kps:

        last_kps[pid]=raw.copy()

        return raw


    prev=last_kps[pid]

    bw=max(
        20.0,
        float(bbox[2]-bbox[0])
    )


    movement=float(
        np.mean(
            np.linalg.norm(
                raw-prev,
                axis=1
            )
        )
    )


    # 大运动时不做过度平滑
    if movement>0.18*bw:

        out=raw

    else:

        # 75%当前 + 25%历史
        out=(
            0.75*raw
            +
            0.25*prev
        )


    last_kps[pid]=out.copy()

    return out


# ============================================================
# CREATE PER-PERSON ANCHOR
# ============================================================

def create_anchor(
    anonymized_frame,
    target_face,
    anchor_kps_global
):

    H,W=anonymized_frame.shape[:2]

    x1,y1,x2,y2=[
        float(x)
        for x in target_face.bbox
    ]

    bw=max(
        10.0,
        x2-x1
    )

    bh=max(
        10.0,
        y2-y1
    )


    # 比脸框略大，
    # 但不把大片背景带进去
    px=0.32*bw
    py=0.34*bh


    xx1=max(
        0,
        int(x1-px)
    )

    yy1=max(
        0,
        int(y1-py)
    )

    xx2=min(
        W,
        int(x2+px)
    )

    yy2=min(
        H,
        int(y2+py)
    )


    patch=anonymized_frame[
        yy1:yy2,
        xx1:xx2
    ].copy()


    if patch.size==0:
        return None


    kps_local=(
        np.asarray(
            anchor_kps_global,
            dtype=np.float32
        )
        -
        np.array(
            [xx1,yy1],
            dtype=np.float32
        )
    )


    bbox_local=np.array(
        [
            x1-xx1,
            y1-yy1,
            x2-xx1,
            y2-yy1
        ],
        dtype=np.float32
    )


    ph,pw=patch.shape[:2]


    mask=np.zeros(
        (ph,pw),
        dtype=np.float32
    )


    cx=int(
        round(
            (bbox_local[0]+bbox_local[2])*0.5
        )
    )

    cy=int(
        round(
            (bbox_local[1]+bbox_local[3])*0.5
        )
    )


    ax=max(
        5,
        int(0.56*bw)
    )

    ay=max(
        5,
        int(0.62*bh)
    )


    cv2.ellipse(
        mask,
        (cx,cy),
        (ax,ay),
        0,
        0,
        360,
        1.0,
        -1
    )


    # feather edge
    mask=cv2.GaussianBlur(
        mask,
        (31,31),
        0
    )


    return {
        "patch":
            patch,

        "mask":
            mask,

        "kps_local":
            kps_local,

        "bbox_local":
            bbox_local
    }


# ============================================================
# 5-POINT SIMILARITY TRANSFORM
# ============================================================

def landmark_transform(
    anchor,
    current_kps,
    current_bbox
):

    src=np.asarray(
        anchor["kps_local"],
        dtype=np.float32
    )

    dst=np.asarray(
        current_kps,
        dtype=np.float32
    )


    M,_=cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.LMEDS
    )


    if M is None:
        return None,"affine_failed"


    a=float(M[0,0])
    b=float(M[0,1])

    scale=math.sqrt(
        a*a+b*b
    )


    rotation=math.degrees(
        math.atan2(
            float(M[1,0]),
            float(M[0,0])
        )
    )


    if not (
        MIN_SCALE
        <=
        scale
        <=
        MAX_SCALE
    ):

        return None,f"scale={scale:.2f}"


    if abs(rotation)>MAX_ROTATION_DEG:

        return None,f"rotation={rotation:.1f}"


    ones=np.ones(
        (src.shape[0],1),
        dtype=np.float32
    )

    src_h=np.hstack(
        [src,ones]
    )


    projected=src_h @ M.T


    error=float(
        np.mean(
            np.linalg.norm(
                projected-dst,
                axis=1
            )
        )
    )


    face_w=max(
        20.0,
        float(
            current_bbox[2]
            -
            current_bbox[0]
        )
    )


    if error>max(
        8.0,
        MAX_REPROJ_RATIO*face_w
    ):

        return None,f"reproj={error:.1f}"


    return M,"ok"


# ============================================================
# BBOX FALLBACK
#
# 如果某帧SCRFD短暂漏检，
# 仍利用tracking bbox保持匿名覆盖。
# ============================================================

def bbox_transform(
    anchor,
    track_bbox
):

    a=anchor[
        "bbox_local"
    ]


    tx1,ty1,tx2,ty2=[
        float(x)
        for x in track_bbox
    ]


    aw=max(
        5.0,
        float(a[2]-a[0])
    )

    ah=max(
        5.0,
        float(a[3]-a[1])
    )


    tw=max(
        5.0,
        tx2-tx1
    )

    th=max(
        5.0,
        ty2-ty1
    )


    sx=tw/aw
    sy=th/ah


    if not (
        0.60<=sx<=1.70
        and
        0.60<=sy<=1.70
    ):

        return None


    M=np.array(
        [
            [
                sx,
                0.0,
                tx1-sx*a[0]
            ],

            [
                0.0,
                sy,
                ty1-sy*a[1]
            ]
        ],
        dtype=np.float32
    )


    return M


# ============================================================
# WARP ANCHOR
# ============================================================

def paste_anchor(
    frame,
    anchor,
    M
):

    H,W=frame.shape[:2]


    warped=cv2.warpAffine(
        anchor["patch"],
        M,
        (W,H),

        flags=cv2.INTER_LINEAR,

        borderMode=
            cv2.BORDER_REFLECT_101
    )


    mask=cv2.warpAffine(
        anchor["mask"],
        M,
        (W,H),

        flags=cv2.INTER_LINEAR,

        borderMode=
            cv2.BORDER_CONSTANT,

        borderValue=0
    )


    mask=cv2.GaussianBlur(
        mask,
        (15,15),
        0
    )


    alpha=np.clip(
        mask,
        0.0,
        1.0
    )[...,None]


    out=(
        frame.astype(
            np.float32
        )*(1-alpha)
        +
        warped.astype(
            np.float32
        )*alpha
    )


    return np.clip(
        out,
        0,
        255
    ).astype(
        np.uint8
    )


# ============================================================
# PRIVACY FALLBACK
#
# 没source/没anchor时宁可模糊，
# 不直接暴露原脸。
# ============================================================

def blur_face(
    frame,
    bbox
):

    H,W=frame.shape[:2]


    x1,y1,x2,y2=[
        int(round(x))
        for x in bbox
    ]


    x1=max(0,x1)
    y1=max(0,y1)

    x2=min(W,x2)
    y2=min(H,y2)


    if (
        x2<=x1
        or
        y2<=y1
    ):
        return frame


    roi=frame[
        y1:y2,
        x1:x2
    ]


    if roi.size==0:
        return frame


    k=max(
        15,
        int(
            min(
                roi.shape[:2]
            )*0.35
        )
    )

    if k%2==0:
        k+=1


    roi=cv2.GaussianBlur(
        roi,
        (k,k),
        0
    )


    frame[
        y1:y2,
        x1:x2
    ]=roi


    return frame



# ============================================================
# V3 PERSON STATE
# ============================================================

person_state = {}


def get_state(pid):

    if pid not in person_state:

        person_state[pid] = {
            "status": "LOST",

            "invalid_streak": 0,

            "fallback_used": 0,

            # 一旦发生MISS / gate fail，
            # 下一次重新确认后必须重新跑模型
            "needs_refresh": True,

            "last_valid_bbox": None,

            "last_valid_kps": None,
        }

    return person_state[pid]


def mark_lost(pid):

    """
    LOST后立即删除旧几何anchor。
    该person以后重新出现时，
    必须重新InSwapper建立anchor。
    """

    st = get_state(pid)

    st["status"] = "LOST"
    st["invalid_streak"] = 0
    st["fallback_used"] = 0
    st["needs_refresh"] = True

    st["last_valid_bbox"] = None
    st["last_valid_kps"] = None

    anchors.pop(pid, None)

    # 删除landmark平滑历史，
    # 防止重新出现时使用旧坐标
    last_kps.pop(pid, None)


def accept_target(pid, target):

    st = get_state(pid)

    st["status"] = "CONFIRMED"

    st["invalid_streak"] = 0

    st["fallback_used"] = 0

    st["needs_refresh"] = False

    st["last_valid_bbox"] = np.asarray(
        target.bbox,
        dtype=np.float32
    ).copy()

    st["last_valid_kps"] = np.asarray(
        target.kps,
        dtype=np.float32
    ).copy()


# ============================================================
# V3 HARD GATE
# ============================================================

def validate_current_target(
    pid,
    track_bbox,
    target
):

    st = get_state(pid)

    tb = np.asarray(
        track_bbox,
        dtype=np.float32
    )

    cb = np.asarray(
        target.bbox,
        dtype=np.float32
    )

    ck = np.asarray(
        target.kps,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # Gate A:
    # tracking bbox 与当前SCRFD检测脸必须对应
    # --------------------------------------------------------

    ov = bbox_iou(
        tb,
        cb
    )

    tc = bbox_center(
        tb
    )

    cc = bbox_center(
        cb
    )

    tw = max(
        20.0,
        float(tb[2] - tb[0])
    )

    th = max(
        20.0,
        float(tb[3] - tb[1])
    )

    tdiag = max(
        30.0,
        float(np.hypot(tw, th))
    )

    track_center_ratio = (
        float(
            np.linalg.norm(
                tc - cc
            )
        )
        /
        tdiag
    )


    if (
        ov < TRACK_IOU_MIN
        and
        track_center_ratio > TRACK_CENTER_MAX
    ):

        return False, (
            f"track_mismatch "
            f"iou={ov:.3f} "
            f"center={track_center_ratio:.3f}"
        )


    # 第一次可靠观测，没有历史几何可以比较
    if (
        st["last_valid_bbox"] is None
        or
        st["last_valid_kps"] is None
    ):

        return True, "first_valid"


    pb = np.asarray(
        st["last_valid_bbox"],
        dtype=np.float32
    )

    pk = np.asarray(
        st["last_valid_kps"],
        dtype=np.float32
    )


    # --------------------------------------------------------
    # Gate B:
    # 中心位置不能突然跳到另一个人
    # --------------------------------------------------------

    pc = bbox_center(
        pb
    )

    prev_w = max(
        20.0,
        float(pb[2] - pb[0])
    )

    prev_h = max(
        20.0,
        float(pb[3] - pb[1])
    )

    prev_diag = max(
        30.0,
        float(
            np.hypot(
                prev_w,
                prev_h
            )
        )
    )

    jump_ratio = (
        float(
            np.linalg.norm(
                cc - pc
            )
        )
        /
        prev_diag
    )


    if jump_ratio > FRAME_CENTER_JUMP_MAX:

        return False, (
            f"center_jump={jump_ratio:.3f}"
        )


    # --------------------------------------------------------
    # Gate C:
    # bbox面积不能突然从远处小脸跳成前景大脸
    # --------------------------------------------------------

    prev_area = max(
        1.0,
        float(
            (pb[2] - pb[0])
            *
            (pb[3] - pb[1])
        )
    )

    curr_area = max(
        1.0,
        float(
            (cb[2] - cb[0])
            *
            (cb[3] - cb[1])
        )
    )

    area_ratio = (
        curr_area
        /
        prev_area
    )


    if not (
        AREA_RATIO_MIN
        <=
        area_ratio
        <=
        AREA_RATIO_MAX
    ):

        return False, (
            f"area_ratio={area_ratio:.3f}"
        )


    # --------------------------------------------------------
    # Gate D:
    # 相邻帧5点landmark几何一致性
    # --------------------------------------------------------

    M, _ = cv2.estimateAffinePartial2D(
        pk,
        ck,
        method=cv2.LMEDS
    )


    if M is None:

        return False, "landmark_affine_failed"


    a = float(
        M[0, 0]
    )

    b = float(
        M[0, 1]
    )

    scale = math.sqrt(
        a * a
        +
        b * b
    )

    rotation = math.degrees(
        math.atan2(
            float(M[1, 0]),
            float(M[0, 0])
        )
    )


    if not (
        GATE_SCALE_MIN
        <=
        scale
        <=
        GATE_SCALE_MAX
    ):

        return False, (
            f"landmark_scale={scale:.3f}"
        )


    if (
        abs(rotation)
        >
        GATE_ROTATION_MAX_DEG
    ):

        return False, (
            f"landmark_rotation={rotation:.1f}"
        )


    ones = np.ones(
        (pk.shape[0], 1),
        dtype=np.float32
    )

    pk_h = np.hstack(
        [
            pk,
            ones
        ]
    )

    projected = (
        pk_h
        @
        M.T
    )


    reproj = float(
        np.mean(
            np.linalg.norm(
                projected - ck,
                axis=1
            )
        )
    )


    curr_w = max(
        20.0,
        float(
            cb[2]
            -
            cb[0]
        )
    )


    if (
        reproj
        >
        max(
            6.0,
            GATE_REPROJ_MAX_RATIO
            *
            curr_w
        )
    ):

        return False, (
            f"landmark_reproj={reproj:.1f}"
        )


    return True, "valid"


# ============================================================

# ============================================================
# V3.2 EXTRA RUNTIME STATE
# ============================================================

# 被遮挡人物的旧匿名anchor。
# 这里只短时保留，不会在目标不可见时贴回画面。
dormant_anchors = {}

# 遮挡恢复时的两帧anonymous-to-anonymous过渡。
transition_anchors = {}


def ensure_v32_state(pid):

    st = get_state(pid)

    st.setdefault(
        "occluded_since",
        None
    )

    st.setdefault(
        "last_model_frame",
        -999999
    )

    st.setdefault(
        "last_yaw_proxy",
        None
    )

    return st


# ============================================================
# CURRENT TRACK -> CURRENT SCRFD TARGET GATE
#
# 遮挡恢复时，不再拿遮挡前的人脸位置强行比较。
# 这里只验证：
# 当前tracking bbox与当前SCRFD检测脸是否对应。
# ============================================================

def validate_track_target_only(
    track_bbox,
    target
):

    tb = np.asarray(
        track_bbox,
        dtype=np.float32
    )

    cb = np.asarray(
        target.bbox,
        dtype=np.float32
    )

    ov = bbox_iou(
        tb,
        cb
    )

    tc = bbox_center(
        tb
    )

    cc = bbox_center(
        cb
    )

    tw = max(
        20.0,
        float(tb[2] - tb[0])
    )

    th = max(
        20.0,
        float(tb[3] - tb[1])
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

    center_ratio = (
        float(
            np.linalg.norm(
                tc - cc
            )
        )
        /
        diag
    )

    if (
        ov < TRACK_IOU_MIN
        and
        center_ratio > TRACK_CENTER_MAX
    ):

        return False, (
            f"track_target_mismatch "
            f"iou={ov:.3f} "
            f"center={center_ratio:.3f}"
        )

    return True, "track_target_ok"


# ============================================================
# YAW PROXY
#
# 这里只判断姿态变化。
# 不产生identity embedding。
# ============================================================

def yaw_proxy(kps):

    k = np.asarray(
        kps,
        dtype=np.float32
    )

    if (
        k.ndim != 2
        or
        k.shape[0] < 3
    ):
        return 0.0

    left_eye = k[0]
    right_eye = k[1]
    nose = k[2]

    eye_mid = (
        left_eye
        +
        right_eye
    ) * 0.5

    eye_dist = max(
        1.0,
        float(
            np.linalg.norm(
                right_eye
                -
                left_eye
            )
        )
    )

    return float(
        (
            nose[0]
            -
            eye_mid[0]
        )
        /
        eye_dist
    )


def accept_target_v32(
    pid,
    target,
    status="CONFIRMED"
):

    # 继续沿用V3已有的accept逻辑
    accept_target(
        pid,
        target
    )

    st = ensure_v32_state(pid)

    st["status"] = status

    st["occluded_since"] = None

    st["last_yaw_proxy"] = yaw_proxy(
        target.kps
    )


# ============================================================
# OCCLUDED
#
# 核心：
# 旧匿名anchor只休眠保存。
# 绝不会因为目标消失而继续贴到附近其他人。
# ============================================================

def mark_occluded_v32(
    pid,
    frame_number
):

    st = ensure_v32_state(pid)

    if st["status"] != "OCCLUDED":

        if pid in anchors:

            dormant_anchors[
                pid
            ] = {
                "anchor":
                    anchors.pop(pid),

                "since":
                    frame_number,
            }

        # 若正在重现过渡，再次被挡，
        # 保存较新的anonymous anchor。
        elif pid in transition_anchors:

            tr = transition_anchors[
                pid
            ]

            dormant_anchors[
                pid
            ] = {
                "anchor":
                    tr["new"],

                "since":
                    frame_number,
            }

        transition_anchors.pop(
            pid,
            None
        )

        print(
            f"[OCCLUDED] "
            f"{pid} "
            f"frame={frame_number}"
        )

    st["status"] = "OCCLUDED"

    st["needs_refresh"] = True

    if st["occluded_since"] is None:

        st["occluded_since"] = (
            frame_number
        )

    # 遮挡前landmark不再拿来平滑遮挡后坐标
    last_kps.pop(
        pid,
        None
    )


# ============================================================
# REAL LOST
# ============================================================

def mark_lost_v32(pid):

    st = ensure_v32_state(pid)

    st["status"] = "LOST"

    st["needs_refresh"] = True

    st["invalid_streak"] = 0

    st["fallback_used"] = 0

    st["occluded_since"] = None

    st["last_valid_bbox"] = None

    st["last_valid_kps"] = None

    st["last_yaw_proxy"] = None

    anchors.pop(
        pid,
        None
    )

    dormant_anchors.pop(
        pid,
        None
    )

    transition_anchors.pop(
        pid,
        None
    )

    last_kps.pop(
        pid,
        None
    )


# ============================================================
# ANONYMOUS -> ANONYMOUS TRANSITION
#
# old_anon 和 new_anon 都已经是匿名结果。
# 不把原始清晰人脸混回来。
# ============================================================

def blend_anonymous_frames(
    old_anon,
    new_anon,
    bbox,
    new_weight
):

    H, W = new_anon.shape[:2]

    x1, y1, x2, y2 = [
        float(v)
        for v in bbox
    ]

    bw = max(
        10.0,
        x2 - x1
    )

    bh = max(
        10.0,
        y2 - y1
    )

    mask = np.zeros(
        (H, W),
        dtype=np.float32
    )

    cx = int(
        round(
            (x1 + x2)
            * 0.5
        )
    )

    cy = int(
        round(
            (y1 + y2)
            * 0.5
        )
    )

    ax = max(
        8,
        int(
            round(
                bw * 0.58
            )
        )
    )

    ay = max(
        8,
        int(
            round(
                bh * 0.64
            )
        )
    )

    cv2.ellipse(
        mask,
        (cx, cy),
        (ax, ay),
        0,
        0,
        360,
        1.0,
        -1
    )

    mask = cv2.GaussianBlur(
        mask,
        (21, 21),
        0
    )

    mask = np.clip(
        mask,
        0.0,
        1.0
    )[..., None]

    mixed = (
        old_anon.astype(
            np.float32
        )
        *
        (1.0 - new_weight)
        +
        new_anon.astype(
            np.float32
        )
        *
        new_weight
    )

    output = (
        new_anon.astype(
            np.float32
        )
        *
        (1.0 - mask)
        +
        mixed
        *
        mask
    )

    return np.clip(
        output,
        0,
        255
    ).astype(
        np.uint8
    )




# ============================================================
# V3.3 HELPERS
# ============================================================

def _box_area(b):

    return max(
        1.0,
        float(
            (b[2] - b[0])
            *
            (b[3] - b[1])
        )
    )


def _intersection_area(a, b):

    x1 = max(
        float(a[0]),
        float(b[0])
    )

    y1 = max(
        float(a[1]),
        float(b[1])
    )

    x2 = min(
        float(a[2]),
        float(b[2])
    )

    y2 = min(
        float(a[3]),
        float(b[3])
    )

    return (
        max(
            0.0,
            x2 - x1
        )
        *
        max(
            0.0,
            y2 - y1
        )
    )


# ============================================================
# RULE A + B:
# 当前检测脸必须真正属于当前owner track
# ============================================================

def owner_face_gate_v33(
    track_bbox,
    face
):

    tb = np.asarray(
        track_bbox,
        dtype=np.float32
    )

    fb = np.asarray(
        face.bbox,
        dtype=np.float32
    )


    # --------------------------------------------------------
    # IoU
    # --------------------------------------------------------

    ov = bbox_iou(
        tb,
        fb
    )


    # --------------------------------------------------------
    # center distance
    # --------------------------------------------------------

    tc = bbox_center(
        tb
    )

    fc = bbox_center(
        fb
    )


    tw = max(
        10.0,
        float(
            tb[2] - tb[0]
        )
    )

    th = max(
        10.0,
        float(
            tb[3] - tb[1]
        )
    )


    diag = max(
        20.0,
        float(
            np.hypot(
                tw,
                th
            )
        )
    )


    center_ratio = (
        float(
            np.linalg.norm(
                fc - tc
            )
        )
        /
        diag
    )


    # --------------------------------------------------------
    # face center必须落入owner bbox附近
    # --------------------------------------------------------

    ex = (
        V33_OWNER_BOX_EXPAND
        *
        tw
    )

    ey = (
        V33_OWNER_BOX_EXPAND
        *
        th
    )


    center_inside = (
        float(tb[0]) - ex
        <=
        float(fc[0])
        <=
        float(tb[2]) + ex
        and
        float(tb[1]) - ey
        <=
        float(fc[1])
        <=
        float(tb[3]) + ey
    )


    if not center_inside:

        return False, (
            "face_center_outside_owner"
        )


    if (
        ov < V33_OWNER_IOU_MIN
        and
        center_ratio
        >
        V33_OWNER_CENTER_MAX
    ):

        return False, (
            f"owner_geometry "
            f"iou={ov:.3f} "
            f"center={center_ratio:.3f}"
        )


    track_area = _box_area(
        tb
    )

    face_area = _box_area(
        fb
    )

    area_ratio = (
        face_area
        /
        track_area
    )


    if not (
        V33_FACE_AREA_RATIO_MIN
        <=
        area_ratio
        <=
        V33_FACE_AREA_RATIO_MAX
    ):

        return False, (
            f"owner_area_ratio="
            f"{area_ratio:.3f}"
        )


    return True, "owner_ok"


# ============================================================
# 更安全的一对一匹配
#
# 先通过owner硬门，再做全局pair排序。
# 不允许“最近有张脸就凑合匹配”。
# ============================================================

def match_tracks_v33(
    records,
    faces
):

    candidates = []


    for r in records:

        pid = r[
            "person_id"
        ]

        tb = np.asarray(
            r["bbox"],
            dtype=np.float32
        )

        tc = bbox_center(
            tb
        )


        tw = max(
            10.0,
            float(
                tb[2] - tb[0]
            )
        )

        th = max(
            10.0,
            float(
                tb[3] - tb[1]
            )
        )

        diag = max(
            20.0,
            float(
                np.hypot(
                    tw,
                    th
                )
            )
        )


        for j, face in enumerate(
            faces
        ):

            ok, reason = (
                owner_face_gate_v33(
                    tb,
                    face
                )
            )


            if not ok:
                continue


            fb = np.asarray(
                face.bbox,
                dtype=np.float32
            )


            ov = bbox_iou(
                tb,
                fb
            )


            dist = (
                float(
                    np.linalg.norm(
                        tc
                        -
                        bbox_center(
                            fb
                        )
                    )
                )
                /
                diag
            )


            # 越小越好
            cost = (
                0.70
                *
                (1.0 - ov)
                +
                0.30
                *
                min(
                    dist,
                    1.0
                )
            )


            candidates.append(
                (
                    cost,
                    pid,
                    j
                )
            )


    candidates.sort(
        key=lambda x:x[0]
    )


    mapping = {}

    used_faces = set()


    for cost, pid, j in candidates:

        if pid in mapping:
            continue

        if j in used_faces:
            continue


        mapping[
            pid
        ] = faces[j]

        used_faces.add(
            j
        )


    return mapping


# ============================================================
# RULE C:
# 前景大脸穿越遮挡
# ============================================================

def foreground_occlusion_v33(
    owner_pid,
    owner_bbox,
    records
):

    ob = np.asarray(
        owner_bbox,
        dtype=np.float32
    )


    owner_area = _box_area(
        ob
    )


    for other in records:

        other_pid = other[
            "person_id"
        ]


        if other_pid == owner_pid:
            continue


        bb = np.asarray(
            other["bbox"],
            dtype=np.float32
        )


        other_area = _box_area(
            bb
        )


        # 对owner区域覆盖比例
        overlap_owner = (
            _intersection_area(
                ob,
                bb
            )
            /
            owner_area
        )


        area_ratio = (
            other_area
            /
            owner_area
        )


        if (
            overlap_owner
            >=
            V33_FOREGROUND_OVERLAP
            and
            area_ratio
            >=
            V33_FOREGROUND_AREA_RATIO
        ):

            return True, (
                f"occluder="
                f"{other_pid} "
                f"overlap="
                f"{overlap_owner:.3f} "
                f"area_ratio="
                f"{area_ratio:.2f}"
            )


    return False, "clear"


# ============================================================
# RULE D:
# 遮挡后连续2帧稳定才恢复
# ============================================================

def ensure_v33_state(pid):

    st = ensure_v32_state(
        pid
    )

    st.setdefault(
        "reappear_confirm_count",
        0
    )

    st.setdefault(
        "reappear_candidate_bbox",
        None
    )

    return st


def reset_reappear_v33(pid):

    st = ensure_v33_state(
        pid
    )

    st[
        "reappear_confirm_count"
    ] = 0

    st[
        "reappear_candidate_bbox"
    ] = None


def confirm_reappearance_v33(
    pid,
    target
):

    st = ensure_v33_state(
        pid
    )


    cb = np.asarray(
        target.bbox,
        dtype=np.float32
    )


    previous = st.get(
        "reappear_candidate_bbox"
    )


    # 第一帧：
    # 只记录，不立即恢复贴脸。
    if previous is None:

        st[
            "reappear_candidate_bbox"
        ] = cb.copy()

        st[
            "reappear_confirm_count"
        ] = 1

        return False, 1


    pb = np.asarray(
        previous,
        dtype=np.float32
    )


    pc = bbox_center(
        pb
    )

    cc = bbox_center(
        cb
    )


    pw = max(
        10.0,
        float(
            pb[2] - pb[0]
        )
    )

    ph = max(
        10.0,
        float(
            pb[3] - pb[1]
        )
    )


    diag = max(
        20.0,
        float(
            np.hypot(
                pw,
                ph
            )
        )
    )


    jump = (
        float(
            np.linalg.norm(
                cc - pc
            )
        )
        /
        diag
    )


    area_ratio = (
        _box_area(
            cb
        )
        /
        _box_area(
            pb
        )
    )


    stable = (
        jump <= 0.35
        and
        0.55
        <=
        area_ratio
        <=
        1.80
    )


    if not stable:

        st[
            "reappear_candidate_bbox"
        ] = cb.copy()

        st[
            "reappear_confirm_count"
        ] = 1

        return False, 1


    st[
        "reappear_candidate_bbox"
    ] = cb.copy()

    st[
        "reappear_confirm_count"
    ] += 1


    count = st[
        "reappear_confirm_count"
    ]


    return (
        count
        >=
        V33_REAPPEAR_CONFIRM_FRAMES
    ), count



# ============================================================
# V3.5 PROFILE STATE
# ============================================================

def ensure_v35_state(pid):

    st = ensure_v33_state(pid)

    st.setdefault(
        "profile_mode",
        False
    )

    st.setdefault(
        "profile_exit_count",
        0
    )

    return st


def update_profile_mode_v35(
    pid,
    raw_kps
):

    st = ensure_v35_state(pid)

    y = yaw_proxy(
        raw_kps
    )

    previous_yaw = st.get(
        "last_yaw_proxy"
    )


    pose_delta = 0.0

    if previous_yaw is not None:

        pose_delta = abs(
            y - previous_yaw
        )


    # --------------------------------------------------------
    # ENTER
    # --------------------------------------------------------

    if not st["profile_mode"]:

        if (
            abs(y) >= PROFILE_ENTER_YAW
            or
            pose_delta >= POSE_DELTA_REFRESH
        ):

            st["profile_mode"] = True

            st["profile_exit_count"] = 0

            print(
                f"[PROFILE ENTER] "
                f"{pid} "
                f"yaw={y:.3f} "
                f"delta={pose_delta:.3f}"
            )


    # --------------------------------------------------------
    # STAY / EXIT
    # --------------------------------------------------------

    else:

        stable_for_exit = (
            abs(y) < PROFILE_EXIT_YAW
            and
            pose_delta < POSE_DELTA_REFRESH
        )


        if stable_for_exit:

            st[
                "profile_exit_count"
            ] += 1

        else:

            st[
                "profile_exit_count"
            ] = 0


        if (
            st[
                "profile_exit_count"
            ]
            >=
            PROFILE_EXIT_CONFIRM
        ):

            st["profile_mode"] = False

            st["profile_exit_count"] = 0

            # 退出PROFILE以后重新建立NORMAL anchor，
            # 不继续使用侧脸期间的旧传播状态。
            anchors.pop(
                pid,
                None
            )

            last_kps.pop(
                pid,
                None
            )

            st[
                "needs_refresh"
            ] = True

            print(
                f"[PROFILE EXIT] "
                f"{pid} "
                f"yaw={y:.3f}"
            )


    return (
        st["profile_mode"],
        y,
        pose_delta
    )


# FRAME LIST
# ============================================================

frame_files=sorted(
    [
        x for x in os.listdir(IMG_DIR)
        if (
            x.startswith("frame_")
            and
            x.endswith(".jpg")
        )
    ]
)


if MAX_FRAMES>0:

    frame_files=frame_files[
        :MAX_FRAMES
    ]


print(
    "[FRAMES]",
    len(frame_files)
)



# ============================================================
# MAIN - V3.2 OCCLUSION AWARE
# ============================================================

anchors = {}

stats = {
    "scheduled_swap": 0,
    "adaptive_swap": 0,
    "pose_refresh": 0,

    "landmark_propagation": 0,

    "bbox_fallback": 0,
    "blur_fallback": 0,

    "target_miss": 0,
    "gate_reject": 0,

    "occluded": 0,
    "lost": 0,

    "reappear_blend_1": 0,
    "reappear_blend_2": 0,
}


for frame_number, fn in enumerate(
    frame_files,
    start=1
):

    original = cv2.imread(
        os.path.join(
            IMG_DIR,
            fn
        )
    )

    if original is None:
        continue


    records = tracks.get(
        fn,
        []
    )


    # ========================================================
    # 每一帧仍然重新进行当前脸检测
    # ========================================================

    targets = detect_targets(
        original
    )

    mapping = match_tracks_v33(records, targets)


    current_pids = set(
        r["person_id"]
        for r in records
    )


    # ========================================================
    # TRACK完全从本帧消失
    # CONFIRMED -> OCCLUDED
    # ========================================================

    for pid in list(
        person_state.keys()
    ):

        st = ensure_v32_state(
            pid
        )

        if pid in current_pids:
            continue


        if st["status"] in (
            "CONFIRMED",
            "UNCERTAIN",
            "REAPPEARING"
        ):

            mark_occluded_v32(
                pid,
                frame_number
            )

            stats[
                "occluded"
            ] += 1


        elif st["status"] == "OCCLUDED":

            since = st.get(
                "occluded_since"
            )

            if (
                since is not None
                and
                frame_number - since
                >
                DORMANT_TTL_FRAMES
            ):

                print(
                    f"[DORMANT EXPIRED] "
                    f"{pid}"
                )

                mark_lost_v32(
                    pid
                )

                stats[
                    "lost"
                ] += 1


    scheduled = (
        (frame_number - 1)
        %
        KEY_INTERVAL
        ==
        0
    )


    result = original.copy()


    if scheduled:

        print()

        print(
            f"[MODEL FRAME] "
            f"{frame_number} "
            f"{fn}"
        )


    # ========================================================
    # PERSON LOOP
    # ========================================================

    for r in records:

        pid = r[
            "person_id"
        ]

        st = ensure_v32_state(
            pid
        )


        # ----------------------------------------------------
        # 无可用匿名source：
        # 继续遵循隐私优先 -> blur
        # ----------------------------------------------------

        if pid not in source_faces:

            result = blur_face(
                result,
                r["bbox"]
            )

            stats[
                "blur_fallback"
            ] += 1

            continue


        target = mapping.get(
            pid
        )


        # ====================================================
        # V3.3 OWNER HARD GATE
        # ====================================================

        if target is not None:

            owner_ok, owner_reason = (
                owner_face_gate_v33(
                    r["bbox"],
                    target
                )
            )


            if not owner_ok:

                print(
                    f"[OWNER BLOCK] "
                    f"{pid}: "
                    f"{owner_reason}"
                )

                target = None


        # ====================================================
        # V3.3 FOREGROUND OCCLUSION
        #
        # 当前owner被明显更大的其它track遮挡：
        # 立即禁止paste。
        # ====================================================

        if target is not None:

            blocked, block_reason = (
                foreground_occlusion_v33(
                    pid,
                    r["bbox"],
                    records
                )
            )


            if blocked:

                print(
                    f"[FOREGROUND BLOCK] "
                    f"{pid}: "
                    f"{block_reason}"
                )


                mark_occluded_v32(
                    pid,
                    frame_number
                )


                reset_reappear_v33(
                    pid
                )


                result = blur_face(
                    result,
                    r["bbox"]
                )


                stats[
                    "blur_fallback"
                ] += 1


                continue


        # ====================================================
        # 当前帧目标检测不到
        # ====================================================

        if target is None:

            reset_reappear_v33(
                pid
            )

            stats[
                "target_miss"
            ] += 1


            if st["status"] != "OCCLUDED":

                mark_occluded_v32(
                    pid,
                    frame_number
                )

                stats[
                    "occluded"
                ] += 1


            since = st.get(
                "occluded_since"
            )


            age = (
                999999
                if since is None
                else
                frame_number - since
            )


            dormant = dormant_anchors.get(
                pid
            )


            # ================================================
            # V3规则继续保留：
            # bbox fallback最多1帧，
            # 而且必须是tracking明确predicted。
            # ================================================

            allow_one_frame = (
                dormant is not None
                and
                age <= 1
                and
                bool(
                    r.get(
                        "predicted",
                        False
                    )
                )
            )


            if V33_DISABLE_BBOX_FALLBACK:
                allow_one_frame = False


            if allow_one_frame:

                M = bbox_transform(
                    dormant[
                        "anchor"
                    ],
                    r["bbox"]
                )

                if M is not None:

                    result = paste_anchor(
                        result,
                        dormant[
                            "anchor"
                        ],
                        M
                    )

                    stats[
                        "bbox_fallback"
                    ] += 1

                    print(
                        f"[ONE FRAME FALLBACK] "
                        f"{pid}"
                    )

                    continue


            # ================================================
            # 遮挡期间绝不硬贴旧脸。
            # ================================================

            result = blur_face(
                result,
                r["bbox"]
            )

            stats[
                "blur_fallback"
            ] += 1


            if (
                age
                >
                DORMANT_TTL_FRAMES
            ):

                mark_lost_v32(
                    pid
                )

                stats[
                    "lost"
                ] += 1


            continue


        # ====================================================
        # CURRENT TARGET EXISTS
        # ====================================================

        was_occluded = (
            st[
                "status"
            ]
            ==
            "OCCLUDED"
        )


        # ====================================================
        # 第一层：
        # 当前tracking bbox必须对应当前SCRFD face
        # ====================================================

        track_ok, track_reason = (
            validate_track_target_only(
                r["bbox"],
                target
            )
        )


        if not track_ok:

            print(
                f"[TRACK GATE REJECT] "
                f"{pid}: "
                f"{track_reason}"
            )

            stats[
                "gate_reject"
            ] += 1

            result = blur_face(
                result,
                r["bbox"]
            )

            stats[
                "blur_fallback"
            ] += 1

            continue


        # ====================================================
        # 第二层V3 HARD GATE
        #
        # 遮挡后第一帧不使用遮挡前的中心/面积做限制，
        # 否则正常沿用V3硬门控。
        # ====================================================

        if was_occluded:

            valid = True
            reason = "reappear_current_target_ok"

        else:

            valid, reason = (
                validate_current_target(
                    pid,
                    r["bbox"],
                    target
                )
            )


        if not valid:

            # -----------------------------------------------
            # landmark类异常更可能是快速转头/侧脸。
            # 如果track本身已经确认是同一当前目标，
            # 不直接blur，下面允许adaptive refresh。
            # -----------------------------------------------

            pose_like_failure = (
                "landmark_" in reason
                or
                "reproj" in reason
            )


            if not pose_like_failure:

                print(
                    f"[GATE REJECT] "
                    f"{pid}: "
                    f"{reason}"
                )

                stats[
                    "gate_reject"
                ] += 1

                result = blur_face(
                    result,
                    r["bbox"]
                )

                stats[
                    "blur_fallback"
                ] += 1

                mark_occluded_v32(
                    pid,
                    frame_number
                )

                stats[
                    "occluded"
                ] += 1

                continue


            print(
                f"[POSE GATE -> REFRESH] "
                f"{pid}: "
                f"{reason}"
            )


        # ====================================================
        # V3.5 PROFILE MODE
        #
        # 先用RAW landmarks判断姿态。
        # 快速转头时绝不使用历史landmark平滑，
        # 避免匿名脸相对头部产生一帧滞后。
        # ====================================================

        raw_kps = np.asarray(
            target.kps,
            dtype=np.float32
        ).copy()


        profile_mode, current_yaw, pose_delta = (
            update_profile_mode_v35(
                pid,
                raw_kps
            )
        )


        if (
            profile_mode
            and
            PROFILE_DISABLE_KPS_SMOOTH
        ):

            current_kps = raw_kps

            # 防止之前NORMAL状态的平滑历史污染PROFILE
            last_kps.pop(
                pid,
                None
            )

        else:

            current_kps = smooth_kps(
                pid,
                raw_kps,
                target.bbox
            )


        # ====================================================
        # OCCLUSION REAPPEARANCE
        # ====================================================

        if was_occluded:

            confirmed, confirm_count = (
                confirm_reappearance_v33(
                    pid,
                    target
                )
            )


            if not confirmed:

                print(
                    f"[REAPPEAR WAIT] "
                    f"{pid} "
                    f"confirm="
                    f"{confirm_count}/"
                    f"{V33_REAPPEAR_CONFIRM_FRAMES}"
                )


                # 第一帧只做安全blur。
                # 不立即把匿名脸贴回来。
                result = blur_face(
                    result,
                    r["bbox"]
                )


                stats[
                    "blur_fallback"
                ] += 1


                continue


            print(
                f"[REAPPEAR CONFIRMED] "
                f"{pid}"
            )


            dormant = dormant_anchors.get(
                pid
            )


            try:

                # 当前真实姿态重新跑模型，
                # 但仍使用该person固定anonymous source。
                new_swap = swapper.get(
                    result,
                    target,
                    source_faces[pid],
                    paste_back=True
                )


                new_anchor = create_anchor(
                    new_swap,
                    target,
                    current_kps
                )


                if new_anchor is None:

                    raise RuntimeError(
                        "new anchor creation failed"
                    )


                st[
                    "last_model_frame"
                ] = frame_number


                # ============================================
                # dormant旧匿名anchor仍存在：
                # anonymous -> anonymous
                # ============================================

                if dormant is not None:

                    old_anchor = dormant[
                        "anchor"
                    ]


                    M_old, old_reason = (
                        landmark_transform(
                            old_anchor,
                            current_kps,
                            target.bbox
                        )
                    )


                    if M_old is not None:

                        old_anon = paste_anchor(
                            result,
                            old_anchor,
                            M_old
                        )


                        result = blend_anonymous_frames(
                            old_anon,
                            new_swap,
                            target.bbox,
                            REAPPEAR_NEW_WEIGHT_1
                        )


                        transition_anchors[
                            pid
                        ] = {
                            "old":
                                old_anchor,

                            "new":
                                new_anchor,
                        }


                        anchors[
                            pid
                        ] = new_anchor


                        dormant_anchors.pop(
                            pid,
                            None
                        )


                        accept_target_v32(
                            pid,
                            target,
                            status="REAPPEARING"
                        )


                        print(
                            f"[REAPPEAR BLEND 1] "
                            f"{pid} "
                            f"new_weight="
                            f"{REAPPEAR_NEW_WEIGHT_1}"
                        )


                        stats[
                            "reappear_blend_1"
                        ] += 1

                        continue


                # dormant无法安全warp：
                # 不硬使用旧脸。
                result = new_swap


                anchors[
                    pid
                ] = new_anchor


                dormant_anchors.pop(
                    pid,
                    None
                )


                transition_anchors.pop(
                    pid,
                    None
                )


                accept_target_v32(
                    pid,
                    target
                )


                print(
                    f"[REAPPEAR DIRECT REFRESH] "
                    f"{pid}"
                )


                continue


            except Exception as e:

                print(
                    "[REAPPEAR ERROR]",
                    pid,
                    repr(e)
                )

                result = blur_face(
                    result,
                    r["bbox"]
                )

                stats[
                    "blur_fallback"
                ] += 1

                continue


        # ====================================================
        # SECOND ANONYMOUS TRANSITION FRAME
        # ====================================================

        if pid in transition_anchors:

            tr = transition_anchors[
                pid
            ]


            M_old, _ = landmark_transform(
                tr["old"],
                current_kps,
                target.bbox
            )


            M_new, _ = landmark_transform(
                tr["new"],
                current_kps,
                target.bbox
            )


            if (
                M_old is not None
                and
                M_new is not None
            ):

                old_anon = paste_anchor(
                    result,
                    tr["old"],
                    M_old
                )


                new_anon = paste_anchor(
                    result,
                    tr["new"],
                    M_new
                )


                result = blend_anonymous_frames(
                    old_anon,
                    new_anon,
                    target.bbox,
                    REAPPEAR_NEW_WEIGHT_2
                )


                anchors[
                    pid
                ] = tr[
                    "new"
                ]


                transition_anchors.pop(
                    pid,
                    None
                )


                accept_target_v32(
                    pid,
                    target
                )


                print(
                    f"[REAPPEAR BLEND 2] "
                    f"{pid} "
                    f"new_weight="
                    f"{REAPPEAR_NEW_WEIGHT_2}"
                )


                stats[
                    "reappear_blend_2"
                ] += 1


                continue


            # 若第二阶段几何已经失效，
            # 直接终止transition，下面模型刷新。
            transition_anchors.pop(
                pid,
                None
            )

            st[
                "needs_refresh"
            ] = True


        # ====================================================
        # SIDE FACE / POSE ADAPTIVE REFRESH
        # ====================================================

        previous_yaw = st.get(
            "last_yaw_proxy"
        )


        model_gap = (
            frame_number
            -
            int(
                st.get(
                    "last_model_frame",
                    -999999
                )
            )
        )


        pose_refresh = False


        if (
            abs(current_yaw)
            >=
            SIDE_YAW_PROXY_THRESHOLD
            and
            model_gap
            >=
            SIDE_FACE_MAX_MODEL_GAP
        ):

            pose_refresh = True


        if (
            previous_yaw is not None
            and
            abs(
                current_yaw
                -
                previous_yaw
            )
            >=
            POSE_DELTA_REFRESH
        ):

            pose_refresh = True


        # ====================================================
        # REFRESH DECISION
        # ====================================================

        must_refresh = (
            profile_mode
            or
            scheduled
            or
            pid not in anchors
            or
            st.get(
                "needs_refresh",
                True
            )
            or
            st[
                "status"
            ]
            !=
            "CONFIRMED"
            or
            pose_refresh
            or
            not valid
        )


        if must_refresh:

            if profile_mode:

                print(
                    f"[PROFILE FRAME REFRESH] "
                    f"{pid} "
                    f"yaw={current_yaw:.3f}"
                )

            try:

                result = swapper.get(
                    result,
                    target,
                    source_faces[pid],
                    paste_back=True
                )


                new_anchor = create_anchor(
                    result,
                    target,
                    current_kps
                )


                if new_anchor is not None:

                    anchors[
                        pid
                    ] = new_anchor


                st[
                    "last_model_frame"
                ] = frame_number


                if pose_refresh:

                    print(
                        f"[POSE REFRESH] "
                        f"{pid} "
                        f"yaw="
                        f"{current_yaw:.3f}"
                    )

                    stats[
                        "pose_refresh"
                    ] += 1


                elif scheduled:

                    stats[
                        "scheduled_swap"
                    ] += 1


                else:

                    stats[
                        "adaptive_swap"
                    ] += 1


                accept_target_v32(
                    pid,
                    target
                )


                continue


            except Exception as e:

                print(
                    "[REFRESH ERROR]",
                    pid,
                    repr(e)
                )


                result = blur_face(
                    result,
                    r["bbox"]
                )

                stats[
                    "blur_fallback"
                ] += 1

                continue


        # ====================================================
        # NORMAL LANDMARK PROPAGATION
        # ====================================================

        M, reason = landmark_transform(
            anchors[pid],
            current_kps,
            target.bbox
        )


        if M is not None:

            result = paste_anchor(
                result,
                anchors[pid],
                M
            )


            stats[
                "landmark_propagation"
            ] += 1


            accept_target_v32(
                pid,
                target
            )


            continue


        # ====================================================
        # GEOMETRY FAILED -> MODEL REFRESH
        # ====================================================

        print(
            f"[ADAPTIVE REFRESH] "
            f"{pid}: "
            f"{reason}"
        )


        try:

            result = swapper.get(
                result,
                target,
                source_faces[pid],
                paste_back=True
            )


            new_anchor = create_anchor(
                result,
                target,
                current_kps
            )


            if new_anchor is not None:

                anchors[
                    pid
                ] = new_anchor


            st[
                "last_model_frame"
            ] = frame_number


            stats[
                "adaptive_swap"
            ] += 1


            accept_target_v32(
                pid,
                target
            )


        except Exception as e:

            print(
                "[ADAPTIVE ERROR]",
                pid,
                repr(e)
            )


            result = blur_face(
                result,
                r["bbox"]
            )


            stats[
                "blur_fallback"
            ] += 1


    # ========================================================
    # SAVE
    # ========================================================

    cv2.imwrite(
        os.path.join(
            OUT_DIR,
            fn
        ),
        result
    )


    compare = np.hstack(
        [
            original,
            result
        ]
    )


    cv2.imwrite(
        os.path.join(
            COMPARE_DIR,
            fn.replace(
                ".jpg",
                "_compare.jpg"
            )
        ),
        compare
    )


    if (
        frame_number % 10 == 0
        or
        frame_number
        ==
        len(frame_files)
    ):

        print(
            f"[DONE] "
            f"{frame_number}/"
            f"{len(frame_files)}"
        )


# ============================================================
# REPORT
# ============================================================

report={
    "frames":
        len(frame_files),

    "key_interval":
        KEY_INTERVAL,

    "temporal_method":
        "per-frame hard gate + 5-point similarity transform",

    "dense_optical_flow":
        False,

    "stats":
        stats,

    "privacy":{
        "original_recognition":
            False,

        "original_identity_embedding":
            False,

        "temporary_bbox":
            True,

        "temporary_alignment_landmarks":
            True,

        "synthetic_source_embedding":
            True
    }
}


with open(
    REPORT_JSON,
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
print("[ALL DONE V3.5]")
print("result =",OUT_DIR)
print("compare =",COMPARE_DIR)
print("report =",REPORT_JSON)
print("stats =",stats)
print("==========================================")
