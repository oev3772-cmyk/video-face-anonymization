import os
import cv2
import json
import numpy as np
import onnxruntime as ort

from collections import defaultdict, Counter


BASE = "/root/dataset/video_test/test_006"

IMG_DIR = os.path.join(
    BASE,
    "images_raw"
)

TRACK_JSON = os.path.join(
    BASE,
    "privacy_face_tracks.json"
)

OUT_JSON = os.path.join(
    BASE,
    "privacy_coarse_attributes.json"
)

MODEL = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "privacy_age_gender",
    "onnx",
    "model.onnx",
)


# ============================================================
# PRIVACY POLICY OF THIS SCRIPT
#
# 原始人物只允许产生：
# 1. gender
# 2. age_group
# 3. skin_tone
#
# 本脚本不会：
# - 加载人脸 recognition model
# - 计算 ArcFace embedding
# - 计算 identity embedding
# - 保存 landmark
# - 保存 face crop
# - 保存任何高维身份向量
# ============================================================


print("[PRIVACY] loading age/gender-only ONNX model")

sess = ort.InferenceSession(
    MODEL,
    providers=["CPUExecutionProvider"]
)

input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

print("[MODEL]")
print(" input :", input_name)
print(" output:", output_name)
print("[PRIVACY] no recognition model loaded")


# ImageNet normalization
MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
).reshape(1, 1, 3)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
).reshape(1, 1, 3)


def preprocess(face_bgr):

    # BGR -> RGB
    rgb = cv2.cvtColor(
        face_bgr,
        cv2.COLOR_BGR2RGB
    )

    rgb = cv2.resize(
        rgb,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    x = rgb.astype(
        np.float32
    ) / 255.0

    x = (
        x - MEAN
    ) / STD

    # HWC -> CHW
    x = np.transpose(
        x,
        (2, 0, 1)
    )

    # batch dimension
    x = np.expand_dims(
        x,
        axis=0
    )

    return x.astype(
        np.float32
    )


def predict_age_gender(face_bgr):

    x = preprocess(
        face_bgr
    )

    output = sess.run(
        [output_name],
        {
            input_name: x
        }
    )[0]

    values = np.asarray(
        output
    ).reshape(-1)

    if len(values) < 2:
        raise RuntimeError(
            f"Unexpected model output: "
            f"shape={output.shape}"
        )

    # 官方模型约定：
    # output[0] = age
    # output[1] = gender probability/value
    age_raw = float(
        values[0]
    )

    gender_raw = float(
        values[1]
    )

    age = int(
        round(
            np.clip(
                age_raw,
                0,
                100
            )
        )
    )

    gender_probability_female = float(
        np.clip(
            gender_raw,
            0.0,
            1.0
        )
    )

    if gender_probability_female >= 0.5:
        gender = "female"
    else:
        gender = "male"

    gender_confidence = max(
        gender_probability_female,
        1.0 - gender_probability_female
    )

    return (
        age,
        gender,
        gender_confidence
    )


def age_to_group(age):

    # 生成阶段只需要“大致年龄”
    if age <= 12:
        return "child"

    if age <= 20:
        return "young"

    if age <= 34:
        return "young_adult"

    if age <= 54:
        return "middle_aged"

    return "older_adult"


def estimate_skin_tone(face_bgr):

    """
    不运行任何额外深度网络。
    仅使用人脸ROI中央区域的颜色统计。

    最终只输出：
    light / medium / deep
    """

    if (
        face_bgr is None
        or
        face_bgr.size == 0
    ):
        return "unknown"

    h, w = face_bgr.shape[:2]

    # 只取中央区域，
    # 尽量规避头发、背景、衣服
    x1 = int(w * 0.28)
    x2 = int(w * 0.72)

    y1 = int(h * 0.25)
    y2 = int(h * 0.72)

    roi = face_bgr[
        y1:y2,
        x1:x2
    ]

    if roi.size == 0:
        return "unknown"

    # 转 Lab
    lab = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2LAB
    )

    L = lab[:, :, 0]

    # 排除非常暗和非常亮的像素，
    # 减少头发、高光影响
    valid = L[
        (L > 35)
        &
        (L < 245)
    ]

    if valid.size < 20:
        valid = L.reshape(-1)

    brightness = float(
        np.median(valid)
    )

    # 目前只保留三档粗分类
    if brightness >= 165:
        return "light"

    elif brightness >= 108:
        return "medium"

    else:
        return "deep"


def majority_vote(values):

    values = [
        x
        for x in values
        if x != "unknown"
    ]

    if not values:
        return "unknown"

    return Counter(
        values
    ).most_common(1)[0][0]


# ============================================================
# Load tracking result
# ============================================================

if not os.path.exists(
    TRACK_JSON
):
    raise FileNotFoundError(
        "\nprivacy_face_tracks.json not found.\n"
        "Please run track_faces_video_privacy.py first."
    )


with open(
    TRACK_JSON,
    "r",
    encoding="utf-8"
) as f:

    tracks = json.load(f)


# ============================================================
# 为每个person挑若干高质量帧
#
# 注意：
#这里只保存：
# frame filename + bbox
#
# 不保存：
# face crop / embedding / landmark
# ============================================================

samples = defaultdict(list)


for fn, records in tracks.items():

    for r in records:

        # 纯预测框不参与属性判断
        if r.get(
            "predicted",
            False
        ):
            continue

        pid = r[
            "person_id"
        ]

        bbox = r[
            "bbox"
        ]

        score = float(
            r.get(
                "score",
                0.0
            )
        )

        x1, y1, x2, y2 = [
            float(v)
            for v in bbox
        ]

        fw = max(
            1.0,
            x2 - x1
        )

        fh = max(
            1.0,
            y2 - y1
        )

        area = fw * fh

        quality = (
            area
            *
            max(
                score,
                0.1
            )
        )

        samples[pid].append(
            (
                quality,
                fn,
                bbox
            )
        )


TOPK = 7

results = {}


def pid_number(pid):
    return int(
        pid.split("_")[-1]
    )


for pid in sorted(
    samples,
    key=pid_number
):

    candidates = sorted(
        samples[pid],
        key=lambda x: x[0],
        reverse=True
    )[:TOPK]

    gender_votes = []
    age_values = []
    skin_votes = []
    gender_confidences = []


    for quality, fn, bbox in candidates:

        img = cv2.imread(
            os.path.join(
                IMG_DIR,
                fn
            )
        )

        if img is None:
            continue

        H, W = img.shape[:2]

        x1, y1, x2, y2 = [
            float(v)
            for v in bbox
        ]

        fw = x2 - x1
        fh = y2 - y1

        # 小幅扩大，
        # 只是临时送给年龄/性别模型
        padx = fw * 0.12
        pady = fh * 0.12

        xx1 = max(
            0,
            int(
                round(
                    x1 - padx
                )
            )
        )

        yy1 = max(
            0,
            int(
                round(
                    y1 - pady
                )
            )
        )

        xx2 = min(
            W,
            int(
                round(
                    x2 + padx
                )
            )
        )

        yy2 = min(
            H,
            int(
                round(
                    y2 + pady
                )
            )
        )

        crop = img[
            yy1:yy2,
            xx1:xx2
        ]

        if (
            crop is None
            or
            crop.size == 0
            or
            crop.shape[0] < 32
            or
            crop.shape[1] < 32
        ):
            continue


        # ===================================================
        # ONLY THREE ATTRIBUTES
        # ===================================================

        age, gender, gender_conf = (
            predict_age_gender(
                crop
            )
        )

        skin = estimate_skin_tone(
            crop
        )


        gender_votes.append(
            gender
        )

        age_values.append(
            age
        )

        skin_votes.append(
            skin
        )

        gender_confidences.append(
            gender_conf
        )


        print(
            f"[SAMPLE] {pid} "
            f"{fn} -> "
            f"gender={gender} "
            f"age={age} "
            f"skin={skin}"
        )


        # crop只存在于当前循环内，
        # 不保存到磁盘
        del crop


    if len(age_values) > 0:

        # 年龄用中位数比单帧稳
        final_age = int(
            round(
                float(
                    np.median(
                        age_values
                    )
                )
            )
        )

        final_age_group = (
            age_to_group(
                final_age
            )
        )

    else:

        final_age_group = (
            "unknown"
        )


    final_gender = majority_vote(
        gender_votes
    )

    final_skin = majority_vote(
        skin_votes
    )


    # =======================================================
    # 永久结果严格只有三个字段
    # =======================================================

    results[pid] = {
        "gender":
            final_gender,

        "age_group":
            final_age_group,

        "skin_tone":
            final_skin
    }


    print(
        "\n[FINAL]",
        pid,
        results[pid]
    )


with open(
    OUT_JSON,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        ensure_ascii=False,
        indent=2
    )


print("\n======================================")
print("[ALL DONE]")
print("saved =", OUT_JSON)
print()
print(
    "[PRIVACY] Permanent output contains "
    "ONLY THREE attributes:"
)
print(
    "gender / age_group / skin_tone"
)
print()
print(
    "[PRIVACY] No original-face embedding "
    "was generated or stored."
)
