import os
import sys
import json
import cv2
import numpy as np

from insightface.model_zoo import get_model
from insightface.app.common import Face


DET_MODEL = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "insightface",
    "buffalo_l",
    "det_10g.onnx",
)

REC_MODEL = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "insightface",
    "buffalo_l",
    "w600k_r50.onnx",
)

DET_SIZE = (1280, 1280)

# 这里只验证AI生成的匿名source。
# 完全不处理原始人物脸。
PROVIDERS = ["CPUExecutionProvider"]

detector = get_model(
    DET_MODEL,
    providers=PROVIDERS
)

detector.prepare(
    ctx_id=-1,
    input_size=DET_SIZE,
    det_thresh=0.15
)

recognizer = get_model(
    REC_MODEL,
    providers=PROVIDERS
)

recognizer.prepare(
    ctx_id=-1
)


def validate(path):

    img = cv2.imread(path)

    if img is None:
        return False, "image_read_failed"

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
    ):
        return False, "scrfd_no_face"

    best = None
    best_value = -1.0

    for i, b in enumerate(bboxes):

        score = float(b[4])

        fw = float(
            b[2] - b[0]
        )

        fh = float(
            b[3] - b[1]
        )

        value = (
            score
            *
            fw
            *
            fh
        )

        # 与V3.5 load_source完全一致
        if (
            score >= 0.25
            and
            fw >= 80
            and
            fh >= 80
            and
            value > best_value
        ):
            best = i
            best_value = value

    if best is None:
        return False, "scrfd_face_below_v35_threshold"

    b = bboxes[best]

    face = Face(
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

    try:
        # ONLY synthetic AI source
        recognizer.get(
            img,
            face
        )
    except Exception as e:
        return False, (
            "synthetic_recognizer_failed:"
            + repr(e)
        )

    emb = getattr(
        face,
        "embedding",
        None
    )

    if emb is None:
        return False, "synthetic_embedding_missing"

    fw = int(
        round(
            b[2] - b[0]
        )
    )

    fh = int(
        round(
            b[3] - b[1]
        )
    )

    return True, (
        f"v35_source_ok "
        f"score={float(b[4]):.3f} "
        f"face={fw}x{fh}"
    )


print(
    "[VALIDATOR READY] V3.5 SCRFD source validator",
    flush=True
)


for line in sys.stdin:

    path = line.strip()

    if not path:
        continue

    try:
        ok, reason = validate(path)

        payload = {
            "ok": bool(ok),
            "reason": reason
        }

    except Exception as e:

        payload = {
            "ok": False,
            "reason": "validator_exception:" + repr(e)
        }

    print(
        "RESULT "
        +
        json.dumps(
            payload,
            ensure_ascii=False
        ),
        flush=True
    )
