import os
import cv2
import json
import numpy as np
import torch
import subprocess
import atexit
import uuid

from PIL import Image
from diffusers import AutoPipelineForInpainting


BASE = "/root/dataset/video_test/test_006"

ATTR_JSON = os.path.join(
    BASE,
    "privacy_coarse_attributes.json"
)

OUT_DIR = os.path.join(
    BASE,
    "anonymous_sources_privacy_final"
)

REPORT_JSON = os.path.join(
    BASE,
    "privacy_generation_report.json"
)

MODEL_PATH = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "sdxl-inpainting",
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)


# ============================================================
# GENERATION SETTINGS
# ============================================================

WIDTH = 768
HEIGHT = 1024

STEPS = 30
GUIDANCE = 7.0

# 注意：
# 不是固定生成10张。
# 10只是失败情况下的最大尝试上限。
MAX_TRIALS_PER_PERSON = 20
SEED_OFFSET = int(os.environ.get("SEED_OFFSET", "0"))


# ============================================================
# PROMPT
#
# 人物相关信息严格只有：
# gender / age_group / skin_tone
# ============================================================

def gender_text(v):

    return {
        "male": "man",
        "female": "woman"
    }.get(
        v,
        "person"
    )


def age_text(v):

    return {
        "child": "child",
        "young": "young person",
        "young_adult": "young adult",
        "middle_aged": "middle-aged adult",
        "older_adult": "older adult"
    }.get(
        v,
        "adult"
    )


def skin_text(v):

    return {
        "light": "light skin tone",
        "medium": "medium skin tone",
        "deep": "deep skin tone"
    }.get(
        v,
        "natural skin tone"
    )


def build_prompt(attr):

    return (
        "photorealistic studio portrait of one fictional anonymous "
        f"{age_text(attr.get('age_group'))} "
        f"{gender_text(attr.get('gender'))}, "
        f"{skin_text(attr.get('skin_tone'))}, "
        "front-facing, looking at camera, "
        "natural neutral expression, "
        "realistic facial anatomy, "
        "realistic skin texture, "
        "natural short or medium hair, "
        "plain neutral gray background, "
        "professional portrait photography, "
        "sharp focus"
    )


NEGATIVE_PROMPT = (
    "multiple people, multiple faces, two faces, "
    "side profile, extreme head pose, "
    "deformed face, malformed face, distorted face, "
    "extra eyes, extra nose, extra mouth, "
    "crossed eyes, asymmetrical face, "
    "blurry, low resolution, low quality, "
    "cartoon, illustration, painting"
)


# ============================================================
# Synthetic-face quality checker
#
# 这里只检测 AI 生成的人脸是否可用。
# 不处理原始人物，也不做身份识别。
# ============================================================

FACE_MODEL_DIR = os.path.join(
    os.environ["ANON_PROJECT_ROOT"],
    "models",
    "privacy_age_gender",
)

# 质量检测使用OpenCV Haar级联。
# 这里只需要判断生成结果中有没有一张清晰的人脸。
haar_path = os.path.join(
    cv2.data.haarcascades,
    "haarcascade_frontalface_default.xml"
)

face_detector = cv2.CascadeClassifier(
    haar_path
)

if face_detector.empty():
    raise RuntimeError(
        f"Cannot load Haar detector: {haar_path}"
    )


def validate_generated_face(img):

    if img is None:
        return False, "image_none"

    gray = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.08,
        minNeighbors=5,
        minSize=(100, 100)
    )

    if len(faces) == 0:
        return False, "no_face"

    if len(faces) > 1:
        return False, f"multiple_faces={len(faces)}"

    x, y, w, h = faces[0]

    if w < 120 or h < 120:
        return False, f"face_too_small={w}x{h}"

    # 人脸中心不能太靠图像边缘
    H, W = img.shape[:2]

    cx = x + w / 2
    cy = y + h / 2

    if (
        cx < W * 0.20
        or cx > W * 0.80
        or cy < H * 0.15
        or cy > H * 0.80
    ):
        return False, "face_position_bad"

    return True, f"usable_face={w}x{h}"


# ============================================================
# V3.5 FINAL SOURCE VALIDATOR
#
# IMPORTANT:
# 旧Haar validator保留在上方仅供参考。
#
# 从这里开始重新定义validate_generated_face()。
# 实际生成阶段使用和最终V3.5完全一致的：
#
# SCRFD + synthetic-source recognizer
#
# 只处理AI生成匿名脸。
# ============================================================

VALIDATOR_SCRIPT = os.path.join(
    os.path.dirname(
        os.path.abspath(__file__)
    ),
    "source_validator_v35_server.py"
)


if not os.path.exists(
    VALIDATOR_SCRIPT
):
    raise FileNotFoundError(
        VALIDATOR_SCRIPT
    )


VALIDATOR_TMP_DIR = os.path.join(
    OUT_DIR,
    "_validator_tmp"
)

os.makedirs(
    VALIDATOR_TMP_DIR,
    exist_ok=True
)


validator_proc = subprocess.Popen(
    [
        os.environ.get("CONDA_EXE", "conda"),
        "run",
        "--no-capture-output",
        "-n",
        os.environ.get("SCRFD_ENV", "scrfd310"),
        "python",
        "-u",
        VALIDATOR_SCRIPT
    ],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=None,
    text=True,
    bufsize=1
)


def close_validator():

    global validator_proc

    try:

        if (
            validator_proc
            and
            validator_proc.poll()
            is None
        ):

            validator_proc.stdin.close()

            validator_proc.terminate()

    except Exception:
        pass


atexit.register(
    close_validator
)


# 等待validator真正初始化完成
while True:

    line = validator_proc.stdout.readline()

    if line == "":
        raise RuntimeError(
            "V3.5 source validator exited during startup"
        )

    line = line.strip()

    if line:
        print(
            "[VALIDATOR]",
            line
        )

    if (
        "[VALIDATOR READY]"
        in line
    ):
        break


def validate_generated_face(img):

    if img is None:
        return False, "image_none"

    tmp_name = (
        "candidate_"
        +
        uuid.uuid4().hex
        +
        ".jpg"
    )

    tmp_path = os.path.join(
        VALIDATOR_TMP_DIR,
        tmp_name
    )


    ok_write = cv2.imwrite(
        tmp_path,
        img
    )

    if not ok_write:
        return False, "tmp_write_failed"


    try:

        validator_proc.stdin.write(
            tmp_path + "\n"
        )

        validator_proc.stdin.flush()


        while True:

            line = (
                validator_proc
                .stdout
                .readline()
            )

            if line == "":

                raise RuntimeError(
                    "V3.5 source validator exited"
                )


            line = line.strip()


            # InsightFace自身日志忽略，
            # 只处理RESULT行。
            if not line.startswith(
                "RESULT "
            ):
                if line:
                    print(
                        "[VALIDATOR]",
                        line
                    )
                continue


            data = json.loads(
                line[len("RESULT "):]
            )

            return (
                bool(
                    data["ok"]
                ),
                str(
                    data["reason"]
                )
            )


    finally:

        try:
            os.remove(
                tmp_path
            )
        except FileNotFoundError:
            pass




# ============================================================
# INPUT
# ============================================================

if not os.path.exists(
    ATTR_JSON
):
    raise FileNotFoundError(
        "privacy_coarse_attributes.json not found. "
        "Run extract_three_attributes.py first."
    )


with open(
    ATTR_JSON,
    "r",
    encoding="utf-8"
) as f:

    attributes = json.load(f)


# ============================================================
# LOAD SDXL
# ============================================================

print("==========================================")
print("[LOAD] SDXL Inpainting")
print("model =", MODEL_PATH)
print("==========================================")


if not torch.cuda.is_available():

    raise RuntimeError(
        "CUDA GPU is required for SDXL generation. "
        "Please start the GPU instance before running this script."
    )


pipe = AutoPipelineForInpainting.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    variant="fp16",
    use_safetensors=True,
    local_files_only=True
)

pipe = pipe.to(
    "cuda"
)

torch.backends.cuda.matmul.allow_tf32 = True

print("[OK] SDXL loaded")
print(
    "[GPU]",
    torch.cuda.get_device_name(0)
)


# ============================================================
# BASE IMAGE
#
# 整张图全部作为inpainting区域，
# 让SDXL自行创造新身份。
# ============================================================

base_img = np.full(
    (HEIGHT, WIDTH, 3),
    128,
    dtype=np.uint8
)

mask_img = np.full(
    (HEIGHT, WIDTH),
    255,
    dtype=np.uint8
)

base_pil = Image.fromarray(
    base_img
)

mask_pil = Image.fromarray(
    mask_img
)


# ============================================================
# MAIN
# ============================================================

report = {}


def person_number(pid):

    try:
        return int(
            pid.split("_")[-1]
        )

    except Exception:
        return 999999


for pid in sorted(
    attributes.keys(),
    key=person_number
):

    attr = attributes[
        pid
    ]

    final_path = os.path.join(
        OUT_DIR,
        f"{pid}_source.jpg"
    )


    # --------------------------------------------------------
    # 如果以前已经生成过一个可用source，就直接保留
    # --------------------------------------------------------

    if os.path.exists(
        final_path
    ):

        old = cv2.imread(
            final_path
        )

        ok, reason = (
            validate_generated_face(
                old
            )
        )

        if ok:

            print(
                f"[KEEP] {pid}: "
                f"existing source usable"
            )

            report[pid] = {
                "status": "existing_ok",
                "trials": 0,
                "reason": reason
            }

            continue


    prompt = build_prompt(
        attr
    )

    print()
    print(
        "=========================================="
    )
    print(
        "[PERSON]",
        pid
    )
    print(
        "[ATTR]",
        attr
    )
    print(
        "[PROMPT]",
        prompt
    )


    success = False

    base_seed = (
        100000
        +
        person_number(pid)
        * 1000
    )


    for trial in range(
        1,
        MAX_TRIALS_PER_PERSON + 1
    ):

        seed = (base_seed + trial) + SEED_OFFSET

        print(
            f"[TRY] {pid}: "
            f"{trial}/{MAX_TRIALS_PER_PERSON} "
            f"seed={seed}"
        )


        generator = torch.Generator(
            device="cuda"
        ).manual_seed(
            seed
        )


        with torch.inference_mode():

            result = pipe(
                prompt=prompt,
                negative_prompt=NEGATIVE_PROMPT,

                image=base_pil,
                mask_image=mask_pil,

                generator=generator,

                strength=1.0,
                guidance_scale=GUIDANCE,
                num_inference_steps=STEPS,

                width=WIDTH,
                height=HEIGHT
            ).images[0]


        img = cv2.cvtColor(
            np.asarray(
                result
            ),
            cv2.COLOR_RGB2BGR
        )


        ok, reason = (
            validate_generated_face(
                img
            )
        )


        print(
            f"[CHECK] {pid}: "
            f"{reason}"
        )


        # ====================================================
        # 核心：
        # 第一张可用就立即停止。
        # ====================================================

        if ok:

            cv2.imwrite(
                final_path,
                img
            )

            print(
                f"[SUCCESS] {pid}: "
                f"trial={trial}"
            )

            report[pid] = {
                "status": "success",
                "trials": trial,
                "seed": seed,
                "reason": reason
            }

            success = True

            break


        # 不保存失败图片，
        # 避免候选目录积累30张、40张图片。


    if not success:

        print(
            f"[FAIL] {pid}: "
            f"no usable candidate after "
            f"{MAX_TRIALS_PER_PERSON} trials"
        )

        report[pid] = {
            "status": "failed",
            "trials":
                MAX_TRIALS_PER_PERSON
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
print("[ALL DONE]")
print("sources =", OUT_DIR)
print("report  =", REPORT_JSON)
print()
print(
    "[EARLY STOP] Each person stops immediately "
    "after the first usable anonymous face."
)
print("==========================================")
