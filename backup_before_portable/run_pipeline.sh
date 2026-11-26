#!/usr/bin/env bash

set -uo pipefail

# ============================================================
# V3.5 FULLY AUTOMATIC PRIVACY VIDEO ANONYMIZATION
#
# Usage:
#
# bash run_pipeline.sh /path/to/input.mp4
#
# ============================================================

# 自动使用当前 automation 目录。
# 例如：
# automation_v2/run_pipeline.sh
# -> AUTO_ROOT=.../automation_v2
#
# 避免 V2 结果误写入 V1/runs。
AUTO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TEMPLATE_DIR="$AUTO_ROOT/templates"
RUN_ROOT="$AUTO_ROOT/runs"

SCRFD_ENV="scrfd310"

FPS=25


# ============================================================
# INPUT
# ============================================================

if [ $# -lt 1 ]; then

    echo
    echo "Usage:"
    echo "bash run_pipeline.sh /path/to/video.mp4"
    echo

    exit 1
fi


INPUT_VIDEO="$(readlink -f "$1")"


if [ ! -f "$INPUT_VIDEO" ]; then

    echo "[ERROR] Input video does not exist:"
    echo "$INPUT_VIDEO"

    exit 1
fi


NAME="$(basename "$INPUT_VIDEO")"
STEM="${NAME%.*}"

TIME_TAG="$(date +%Y%m%d_%H%M%S)"

RUN_DIR="$RUN_ROOT/${STEM}_${TIME_TAG}"


mkdir -p "$RUN_DIR"
mkdir -p "$RUN_DIR/logs"


echo
echo "============================================================"
echo " V3.5 AUTOMATIC PRIVACY PIPELINE"
echo "============================================================"
echo
echo "INPUT = $INPUT_VIDEO"
echo "RUN   = $RUN_DIR"
echo


# ============================================================
# CUDA / BLAS PATH
# ============================================================

source /opt/conda/etc/profile.d/conda.sh


CUDA_EXTRA="$(
conda run -n "$SCRFD_ENV" python -c '
import os,site
subs=[
"nvidia/cublas/lib",
"nvidia/cudnn/lib",
"nvidia/cuda_runtime/lib",
"nvidia/cufft/lib",
"nvidia/curand/lib",
"nvidia/cusolver/lib",
"nvidia/cusparse/lib",
"nvidia/nvjitlink/lib",
]
out=[]
for sp in site.getsitepackages():
    for sub in subs:
        p=os.path.join(sp,sub)
        if os.path.isdir(p):
            out.append(p)
print(":".join(out))
' 2>/dev/null
)"


export LD_LIBRARY_PATH="${CUDA_EXTRA}:/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu/blas:/usr/lib/x86_64-linux-gnu/lapack:${LD_LIBRARY_PATH:-}"

export HF_HUB_OFFLINE=1


# ============================================================
# GPU CHECK
# ============================================================

echo "============================================================"
echo "[0/7] ENVIRONMENT CHECK"
echo "============================================================"


conda run --no-capture-output -n "$SCRFD_ENV" \
python - <<'PY'
import onnxruntime as ort
print("ONNX providers =",ort.get_available_providers())
PY


/opt/conda/bin/python - <<'PY'
import torch
print("torch =",torch.__version__)
print("cuda  =",torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu   =",torch.cuda.get_device_name(0))
PY


# ============================================================
# COPY PIPELINE SCRIPTS
# ============================================================

cp -f \
"$TEMPLATE_DIR/track_faces_video_privacy.py" \
"$TEMPLATE_DIR/tracklet_reid_ephemeral_helper.py" \
"$TEMPLATE_DIR/split_and_stitch_tracklets.py" \
"$TEMPLATE_DIR/extract_three_attributes.py" \
"$TEMPLATE_DIR/generate_anonymous_sources_autostop.py" \
"$TEMPLATE_DIR/source_validator_v35_server.py" \
"$TEMPLATE_DIR/anonymize_video_every5_v3_5.py" \
"$RUN_DIR/"


# ============================================================
# IMPORTANT:
#
# 原脚本中的test_006路径属于旧测试目录。
# 自动复制后，将其全部替换成本次独立RUN目录。
# 不修改模板。
# ============================================================

for script in \
track_faces_video_privacy.py \
tracklet_reid_ephemeral_helper.py \
split_and_stitch_tracklets.py \
extract_three_attributes.py \
generate_anonymous_sources_autostop.py \
anonymize_video_every5_v3_5.py

do

    sed -i \
    "s#/root/dataset/video_test/test_006#${RUN_DIR}#g" \
    "$RUN_DIR/$script"

done


# ============================================================
# COPY ORIGINAL
# ============================================================

cp -f \
"$INPUT_VIDEO" \
"$RUN_DIR/input_original.${NAME##*.}"


cd "$RUN_DIR"


# ============================================================
# 1. NORMALIZE VIDEO
# ============================================================

echo
echo "============================================================"
echo "[1/7] VIDEO NORMALIZATION"
echo "============================================================"


ffmpeg -y \
-i "$INPUT_VIDEO" \
-vf "fps=${FPS}" \
-c:v libx264 \
-preset fast \
-crf 18 \
-c:a aac \
-b:a 128k \
-movflags +faststart \
input_normalized.mp4 \
2>&1 | tee logs/01_normalize.log.txt


if [ ! -s input_normalized.mp4 ]; then

    echo "[FATAL] video normalization failed"

    exit 1
fi


# ============================================================
# 2. EXTRACT FRAMES
# ============================================================

echo
echo "============================================================"
echo "[2/7] FRAME EXTRACTION"
echo "============================================================"


rm -rf images_raw

mkdir -p images_raw


ffmpeg -y \
-i input_normalized.mp4 \
-vsync 0 \
images_raw/frame_%06d.jpg \
2>&1 | tee logs/02_extract_frames.log.txt


FRAME_COUNT="$(
find images_raw \
-maxdepth 1 \
-name 'frame_*.jpg' \
| wc -l
)"


echo "[INFO] frames = $FRAME_COUNT"


if [ "$FRAME_COUNT" -lt 1 ]; then

    echo "[FATAL] no frames extracted"

    exit 1
fi


# ============================================================
# 3. PRIVACY TRACKING
#
# Tracker itself uses detection / geometry only.
# Split + Stitch later uses temporary RAM-only embeddings
# for within-video tracklet association.
# ============================================================

echo
echo "============================================================"
echo "[3/7] PRIVACY TRACKING"
echo "============================================================"


conda run \
--no-capture-output \
-n "$SCRFD_ENV" \
python -u track_faces_video_privacy.py \
2>&1 | tee logs/03_tracking.log.txt


if [ ! -f privacy_face_tracks.json ]; then

    echo "[FATAL] privacy_face_tracks.json was not generated"

    exit 1
fi


# ============================================================
# 3.5. PRIVACY TRACKLET SPLIT + STITCH
#
# Repair mixed provisional tracklets and conservatively reconnect
# separated appearances of the same person.
#
# Privacy:
# - temporary face embeddings are RAM-only
# - no identity embedding is saved to disk
#
# Safety:
# - false merge is worse than missed reconnect
# - same-frame actual-face conflicts are forbidden
# ============================================================

echo
echo "============================================================"
echo "[3.5/7] PRIVACY TRACKLET SPLIT + STITCH"
echo "============================================================"


# Keep the original tracker result for audit / rollback.
cp -f \
privacy_face_tracks.json \
privacy_face_tracks_provisional.json

if [ -f privacy_track_summary.csv ]; then
    cp -f \
    privacy_track_summary.csv \
    privacy_track_summary_provisional.csv
fi


# Run Split + Stitch.
# pipefail ensures a Python failure is not hidden by tee.
if ! (
    set -o pipefail

    conda run \
    --no-capture-output \
    -n "$SCRFD_ENV" \
    python -u split_and_stitch_tracklets.py \
    2>&1 | tee logs/035_split_stitch.log.txt
); then
    echo "[FATAL] Split + Stitch failed"
    exit 1
fi


if [ ! -f privacy_face_tracks_split_stitched.json ]; then
    echo "[FATAL] privacy_face_tracks_split_stitched.json was not generated"
    exit 1
fi


# Independent pipeline-level validation before promotion.
if ! python - <<'PYSAFE'
import json
import sys

OLD = "privacy_face_tracks_provisional.json"
NEW = "privacy_face_tracks_split_stitched.json"

with open(OLD, "r", encoding="utf-8") as f:
    old = json.load(f)

with open(NEW, "r", encoding="utf-8") as f:
    new = json.load(f)

# Frame set must remain identical.
if set(old.keys()) != set(new.keys()):
    print("[FATAL] frame-key mismatch after Split + Stitch")
    sys.exit(1)

# Number of tracking records in every frame must remain identical.
for fn in old:
    if len(old[fn]) != len(new[fn]):
        print(
            "[FATAL] record-count mismatch:",
            fn,
            len(old[fn]),
            len(new[fn]),
        )
        sys.exit(1)

# No final ID may own two actual detections in the same frame.
conflicts = []

for fn, records in new.items():
    actual_ids = [
        r["person_id"]
        for r in records
        if not r.get("predicted", False)
    ]

    if len(actual_ids) != len(set(actual_ids)):
        conflicts.append((fn, actual_ids))

old_ids = {
    r["person_id"]
    for records in old.values()
    for r in records
}

new_ids = {
    r["person_id"]
    for records in new.values()
    for r in records
}

print("[SPLIT/STITCH] provisional IDs =", len(old_ids))
print("[SPLIT/STITCH] corrected IDs   =", len(new_ids))

if conflicts:
    print("[FATAL] same-frame final-ID conflict detected")

    for item in conflicts[:20]:
        print(" ", item)

    sys.exit(1)

print("[PASS] Split + Stitch pipeline safety validation")
PYSAFE
then
    echo "[FATAL] Split + Stitch safety validation failed"
    exit 1
fi


# Promote corrected tracking to the canonical filename consumed
# by attributes, source generation and V3.5 anonymization.
cp -f \
privacy_face_tracks_split_stitched.json \
privacy_face_tracks.json


if [ -f privacy_track_summary_split_stitched.csv ]; then
    cp -f \
    privacy_track_summary_split_stitched.csv \
    privacy_track_summary.csv
fi


echo
echo "[OK] corrected tracking promoted"
echo "[OK] provisional tracking preserved:"
echo "     privacy_face_tracks_provisional.json"
echo "[OK] downstream tracking:"
echo "     privacy_face_tracks.json"


# ============================================================
# 4. THREE COARSE ATTRIBUTES ONLY
#
# gender
# age group
# skin tone
# ============================================================

echo
echo "============================================================"
echo "[4/7] THREE-ATTRIBUTE EXTRACTION"
echo "============================================================"


conda run \
--no-capture-output \
-n "$SCRFD_ENV" \
python -u extract_three_attributes.py \
2>&1 | tee logs/04_attributes.log.txt


if [ ! -f privacy_coarse_attributes.json ]; then

    echo "[FATAL] privacy_coarse_attributes.json was not generated"

    exit 1
fi


python - <<'PY'
import json

with open(
    "privacy_coarse_attributes.json",
    "r",
    encoding="utf-8"
) as f:
    d=json.load(f)

allowed={
    "gender",
    "age_group",
    "skin_tone"
}

bad={}

for pid,v in d.items():

    extra=set(v)-allowed

    if extra:
        bad[pid]=sorted(extra)

print("[PRIVACY CHECK]")
print("persons =",len(d))
print("extra fields =",bad)

if bad:
    raise SystemExit(
        "Privacy attribute check failed"
    )
PY


# ============================================================
# 5. SYNTHETIC ANONYMOUS SOURCE GENERATION
#
# Uses BASE PyTorch environment.
#
# Policy:
# first usable face -> stop immediately.
# ============================================================

echo
echo "============================================================"
echo "[5/7] ANONYMOUS SOURCE GENERATION"
echo "============================================================"


/opt/conda/bin/python \
-u generate_anonymous_sources_autostop.py \
2>&1 | tee logs/05_generation.log.txt


# IMPORTANT:
#
# Generation failure for an individual person must NOT expose
# the original face.
#
# V3.5 automatically falls back to blur if no source exists.
# Therefore pipeline continues.


if [ -d anonymous_sources_privacy_final ]; then

    SOURCE_COUNT="$(
    find anonymous_sources_privacy_final \
    -maxdepth 1 \
    -name 'person_*_source.jpg' \
    | wc -l
    )"

else

    SOURCE_COUNT=0

fi


echo "[INFO] valid anonymous sources = $SOURCE_COUNT"


# ============================================================
# SOURCE COMPLETENESS V2
# ============================================================
#
# 规则：
# source没有准备齐之前，绝不进入V3.5。
#
# 第一轮生成成功：
#   -> 使用该person自己的匿名source
#
# 第一轮生成失败：
#   -> 不再重复SDXL生成
#   -> 直接使用已经通过V3.5验证的AI匿名source做备用
#
# fallback匹配优先级：
#   gender > age_group > skin_tone
#
# 原始人物identity信息从不参与此过程。
# ============================================================

echo
echo "============================================================"
echo "[5.5/7] SOURCE COMPLETENESS V2"
echo "============================================================"


# 保存完整属性表
cp -f \
privacy_coarse_attributes.json \
privacy_coarse_attributes_ALL.json


count_missing_sources () {

python - <<'PY2'
import json
import os
import glob

with open(
    "privacy_coarse_attributes_ALL.json",
    "r",
    encoding="utf-8"
) as f:
    attrs = json.load(f)

existing = set()

for path in glob.glob(
    "anonymous_sources_privacy_final/person_*_source.jpg"
):
    pid = os.path.basename(path).replace(
        "_source.jpg",
        ""
    )
    existing.add(pid)

missing = [
    pid
    for pid in attrs
    if pid not in existing
]

print(len(missing))
PY2

}


show_source_status () {

python - <<'PY2'
import json
import os
import glob

with open(
    "privacy_coarse_attributes_ALL.json",
    "r",
    encoding="utf-8"
) as f:
    attrs = json.load(f)

existing = set()

for path in glob.glob(
    "anonymous_sources_privacy_final/person_*_source.jpg"
):
    existing.add(
        os.path.basename(path).replace(
            "_source.jpg",
            ""
        )
    )

missing = [
    pid
    for pid in attrs
    if pid not in existing
]

def key(pid):
    try:
        return int(pid.split("_")[-1])
    except:
        return 999999

print("expected =", len(attrs))
print(
    "valid sources =",
    sum(pid in existing for pid in attrs)
)
print(
    "missing =",
    len(missing),
    sorted(missing, key=key)
)
PY2

}


build_missing_attribute_file () {

python - <<'PY2'
import json
import os
import glob

with open(
    "privacy_coarse_attributes_ALL.json",
    "r",
    encoding="utf-8"
) as f:
    attrs = json.load(f)

existing = set()

for path in glob.glob(
    "anonymous_sources_privacy_final/person_*_source.jpg"
):
    existing.add(
        os.path.basename(path).replace(
            "_source.jpg",
            ""
        )
    )

missing = {
    pid: value
    for pid, value in attrs.items()
    if pid not in existing
}

with open(
    "privacy_coarse_attributes.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        missing,
        f,
        ensure_ascii=False,
        indent=2
    )

print("[RETRY PERSONS]", len(missing))
PY2

}


echo
echo "===== AFTER FIRST GENERATION ====="
show_source_status


# ============================================================
# RETRY POLICY
# ============================================================
#
# 第一轮匿名source生成失败后，不再重复运行SDXL。
#
# 剩余missing person直接交给后续：
# SYNTHETIC SOURCE FALLBACK
#
# fallback只使用已经通过V3.5验证的AI匿名source，
# 按 gender > age_group > skin_tone 选择最合适的donor。
#
# ============================================================


# 恢复完整属性文件
cp -f \
privacy_coarse_attributes_ALL.json \
privacy_coarse_attributes.json


echo
echo "===== AFTER AUTOMATIC RETRIES ====="
show_source_status


# ============================================================
# SYNTHETIC FALLBACK
#
# 如果极少数人物经过3轮仍没生成成功，
# 使用已经通过V3.5验证的AI匿名source。
#
# 匹配顺序：
# gender > age_group > skin_tone
#
# 这里只处理AI匿名source。
# ============================================================

MISSING_COUNT="$(count_missing_sources)"

if [ "$MISSING_COUNT" -gt 0 ]; then

    echo
    echo "============================================================"
    echo "SYNTHETIC SOURCE FALLBACK"
    echo "remaining missing persons = $MISSING_COUNT"
    echo "============================================================"

python - <<'PY2'
import os
import json
import glob
import shutil

ATTR_FILE = "privacy_coarse_attributes_ALL.json"
SRC_DIR = "anonymous_sources_privacy_final"

with open(
    ATTR_FILE,
    "r",
    encoding="utf-8"
) as f:
    attrs = json.load(f)


def source_path(pid):
    return os.path.join(
        SRC_DIR,
        f"{pid}_source.jpg"
    )


available = [
    pid
    for pid in attrs
    if os.path.isfile(source_path(pid))
]

missing = [
    pid
    for pid in attrs
    if not os.path.isfile(source_path(pid))
]


if missing and not available:
    raise SystemExit(
        "[FATAL] No validated synthetic source available."
    )


def cost(target, donor):

    a = attrs[target]
    b = attrs[donor]

    score = 0

    # 性别优先级最高
    if a.get("gender") != b.get("gender"):
        score += 100

    if a.get("age_group") != b.get("age_group"):
        score += 10

    if a.get("skin_tone") != b.get("skin_tone"):
        score += 1

    return score


fallback_map = {}


for pid in missing:

    # 优先不跨gender
    same_gender = [
        donor
        for donor in available
        if attrs[donor].get("gender")
        ==
        attrs[pid].get("gender")
    ]

    candidates = (
        same_gender
        if same_gender
        else available
    )

    donor = min(
        candidates,
        key=lambda x:(
            cost(pid, x),
            x
        )
    )

    shutil.copy2(
        source_path(donor),
        source_path(pid)
    )

    fallback_map[pid] = {
        "donor": donor,
        "target_attributes": attrs[pid],
        "donor_attributes": attrs[donor]
    }

    print(
        "[SYNTHETIC FALLBACK]",
        pid,
        "<-",
        donor
    )


with open(
    "source_fallback_map.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        fallback_map,
        f,
        ensure_ascii=False,
        indent=2
    )

print(
    "[FALLBACK COMPLETE]",
    len(fallback_map)
)
PY2

fi


# ============================================================
# FINAL HARD CHECK
# ============================================================

echo
echo "===== FINAL SOURCE STATUS ====="
show_source_status

MISSING_COUNT="$(count_missing_sources)"

if [ "$MISSING_COUNT" -ne 0 ]; then

    echo
    echo "[FATAL] Anonymous sources are incomplete."
    echo "[FATAL] V3.5 anonymization will NOT start."
    exit 1

fi


SOURCE_COUNT="$(
find anonymous_sources_privacy_final \
-maxdepth 1 \
-name 'person_*_source.jpg' \
| wc -l
)"


echo
echo "============================================================"
echo "[SOURCE COMPLETE]"
echo "Every person has a validated synthetic source."
echo "source count = $SOURCE_COUNT"
echo "============================================================"



# ============================================================
# 6. V3.5 VIDEO ANONYMIZATION
#
# NORMAL:
# max 5-frame refresh interval
#
# PROFILE:
# per-frame InSwapper
#
# OCCLUSION:
# strict anti-mispaste
# ============================================================

echo
echo "============================================================"
echo "[6/7] V3.5 VIDEO ANONYMIZATION"
echo "============================================================"


rm -rf privacy_every5_v3_5_results
rm -rf privacy_every5_v3_5_compare


unset MAX_FRAMES


conda run \
--no-capture-output \
-n "$SCRFD_ENV" \
python -u anonymize_video_every5_v3_5.py \
2>&1 | tee logs/06_anonymization.log.txt


RESULT_COUNT="$(
find privacy_every5_v3_5_results \
-maxdepth 1 \
-name 'frame_*.jpg' \
2>/dev/null \
| wc -l
)"


echo
echo "[INFO] input frames  = $FRAME_COUNT"
echo "[INFO] output frames = $RESULT_COUNT"


if [ "$RESULT_COUNT" -ne "$FRAME_COUNT" ]; then

    echo "[FATAL] output frame count mismatch"

    exit 1
fi


# ============================================================
# 7. VIDEO ASSEMBLY
# ============================================================

echo
echo "============================================================"
echo "[7/7] FINAL VIDEO ASSEMBLY"
echo "============================================================"


# ------------------------------------------------------------
# result without audio
# ------------------------------------------------------------

ffmpeg -y \
-framerate "$FPS" \
-i privacy_every5_v3_5_results/frame_%06d.jpg \
-c:v libx264 \
-pix_fmt yuv420p \
-r "$FPS" \
final_video_noaudio.mp4 \
2>&1 | tee logs/07_video_result.log.txt


# ------------------------------------------------------------
# restore audio from normalized source
# ------------------------------------------------------------

ffmpeg -y \
-i final_video_noaudio.mp4 \
-i input_normalized.mp4 \
-map 0:v:0 \
-map 1:a? \
-c:v copy \
-c:a aac \
-b:a 128k \
-shortest \
"${STEM}_anonymous_V3_5.mp4" \
2>&1 | tee logs/08_audio.log.txt


# ------------------------------------------------------------
# compare video
# ------------------------------------------------------------

if [ -d privacy_every5_v3_5_compare ]; then

    COMPARE_COUNT="$(
    find privacy_every5_v3_5_compare \
    -maxdepth 1 \
    -name 'frame_*_compare.jpg' \
    | wc -l
    )"

    if [ "$COMPARE_COUNT" -eq "$FRAME_COUNT" ]; then

        ffmpeg -y \
        -framerate "$FPS" \
        -i privacy_every5_v3_5_compare/frame_%06d_compare.jpg \
        -c:v libx264 \
        -pix_fmt yuv420p \
        -r "$FPS" \
        "${STEM}_compare_V3_5.mp4" \
        2>&1 | tee logs/09_compare.log.txt

    fi

fi


# ============================================================
# PIPELINE REPORT
# ============================================================

python - <<PY

import json
import os
from datetime import datetime

report={
    "pipeline":
        "V3.5 automatic privacy anonymization",

    "input_video":
        "$INPUT_VIDEO",

    "run_directory":
        "$RUN_DIR",

    "fps":
        $FPS,

    "frame_count":
        int("$FRAME_COUNT"),

    "anonymous_source_count":
        int("$SOURCE_COUNT"),

    "privacy_policy":{
        "retained_attributes":[
            "gender",
            "age_group",
            "skin_tone"
        ],

        "original_identity_embedding":
            False,

        "original_face_recognition":
            False
    },

    "final_video":
        os.path.join(
            "$RUN_DIR",
            "${STEM}_anonymous_V3_5.mp4"
        ),

    "created_at":
        datetime.now().isoformat()
}

with open(
    "automatic_pipeline_report.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=2
    )

PY


echo
echo
echo "============================================================"
echo "                 PIPELINE COMPLETE"
echo "============================================================"
echo
echo "FINAL VIDEO:"
echo "$RUN_DIR/${STEM}_anonymous_V3_5.mp4"
echo
echo "COMPARE VIDEO:"
echo "$RUN_DIR/${STEM}_compare_V3_5.mp4"
echo
echo "REPORT:"
echo "$RUN_DIR/automatic_pipeline_report.json"
echo
echo "RUN DIRECTORY:"
echo "$RUN_DIR"
echo
echo "============================================================"

