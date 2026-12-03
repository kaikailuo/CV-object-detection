"""Persist explicit visual annotations, never detector-produced pseudo ground truth.

Coordinates were read from original unannotated frames/contact sheets by the reviewing
assistant. This is a single-reviewer local diagnostic annotation, not an external benchmark.
"""

import json

import cv2
import numpy as np
from validation_face_e2e import OLD, ROOT, montage, sha, write_json

from cv_object_detection.visualization.opencv_renderer import write_image
from cv_object_detection.visualization.video_writer import OpenCVVideoWriter


def add_later_clip():
    path = ROOT / "video_inputs.json"
    clips = json.loads(path.read_text(encoding="utf8"))
    if any(v["id"] == "single_face_later_640" for v in clips):
        return
    original = OLD / "inputs/single_face_original.webm"
    cap = cv2.VideoCapture(str(original))
    fps = cap.get(cv2.CAP_PROP_FPS)
    first = round(30 * fps)
    count = round(10 * fps)
    target = ROOT / "inputs/single_face_later_640.mp4"
    writer = OpenCVVideoWriter(target, fps)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        for _i in range(count):
            ok, image = cap.read()
            if not ok:
                raise OSError(original)
            writer.write(cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA))
    finally:
        cap.release()
        writer.close()
    base = next(v for v in clips if v["id"] == "single_face_640")
    item = {
        **base,
        "id": "single_face_later_640",
        "start_frame": first,
        "start_seconds": 30,
        "frames": count,
        "path": str(target),
        "sha256": sha(target),
        "selection_note": (
            "Additional fixed 30-40s interval selected because interview "
            "laptop-obscured faces lack reliable box ground truth; selection made "
            "from raw visual review, before reading predictions. Original "
            "failed/partial scene retained."
        ),
    }
    clips.append(item)
    write_json(path, clips)
    manifest = json.loads((ROOT / "positive_annotation_manifest.json").read_text(encoding="utf8"))
    tiles = []
    cap = cv2.VideoCapture(str(target))
    try:
        for k, index in enumerate(np.linspace(0, count - 1, 25, dtype=int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, image = cap.read()
            if not ok:
                raise OSError(target)
            im = ROOT / "annotation_inputs" / f"single_face_later_640_{k:02}.png"
            write_image(im, image)
            manifest["entries"].append(
                dict(
                    id=f"single_face_later_640_{k:02}",
                    video=item["id"],
                    frame=int(index),
                    image=str(im),
                    width=640,
                    height=360,
                    status="pending_manual_annotation",
                )
            )
            tiles.append((f"{k:02} f={index}", image))
    finally:
        cap.release()
    manifest["additional_selection"] = item["selection_note"]
    write_json(ROOT / "positive_annotation_manifest.json", manifest)
    montage(tiles, ROOT / "review/annotate_single_face_later_640.jpg", cols=5, size=(384, 280))


def review_negatives():
    manifest = json.loads((ROOT / "negative_image_manifest.json").read_text(encoding="utf8"))
    # Explicit conservative exclusions from the four raw image contact sheets.
    exclusions = {
        7: "framed picture face content uncertain",
        8: "small ornamental figures",
        20: "small photos in furnished room",
        28: "night facade and posters uncertain",
        35: "small framed pictures",
        48: "museum visitors too small to certify",
        55: "distant street people",
        61: "decorative sculpture face",
        68: "night street occupants uncertain",
        69: "bus occupants uncertain",
        75: "boat occupants uncertain",
        76: "wall poster subject uncertain",
        81: "sailboat occupants",
        89: "cartoon human faces",
        91: "boat occupants",
        94: "sailboat occupants",
        103: "distant airport workers uncertain",
        105: "distant cafe occupants uncertain",
        119: "small framed pictures",
        125: "decorative sculpture face uncertain",
        136: "distant street pedestrians",
        142: "many small photographs",
        148: "bus occupants",
        150: "city pedestrians too small",
        153: "visible car driver head",
    }
    for i, e in enumerate(manifest["entries"]):
        e["status"] = (
            "excluded_before_prediction_review" if i in exclusions else "visual_reviewed_negative"
        )
        e["review_note"] = exclusions.get(
            i, "No visible human face in raw image review; animals retained as human-face negatives"
        )
    manifest["review"] = dict(
        reviewer="assistant visual inspection",
        evidence=[f"review/negative_images_{n:03}.jpg" for n in (0, 40, 80, 120)],
        method=(
            "All 160 candidate images inspected in 300px contact-sheet tiles; 25 "
            "conservatively excluded for identifiable or uncertain "
            "human/photo/cartoon faces or occupants; no detection output used for "
            "selection"
        ),
        accepted=160 - len(exclusions),
        excluded=len(exclusions),
        limitation=(
            "Single-reviewer visual audit; small or ambiguous photo/vehicle occupants"
            " conservatively excluded, not externally curated face-negative labels"
        ),
    )
    write_json(ROOT / "negative_image_manifest.json", manifest)
    write_json(
        ROOT / "negative_video_review.json",
        dict(
            reviewer="assistant visual inspection",
            videos=[
                dict(
                    id="negative_640",
                    status="visual_reviewed_negative",
                    frames=300,
                    evidence=[
                        f"review/negative_video_negative_640_{n:04}.jpg" for n in range(0, 300, 60)
                    ],
                    note="Every frame represented and inspected; millipede and dirt only",
                ),
                dict(
                    id="water_negative_640",
                    status="visual_reviewed_negative",
                    frames=240,
                    evidence=[
                        f"review/negative_video_water_negative_640_{n:04}.jpg"
                        for n in range(0, 240, 60)
                    ],
                    note=(
                        "Every frame represented and inspected; twilight bridge/water/sky, no "
                        "visible faces"
                    ),
                ),
                dict(
                    id="lifts_negative_640",
                    status="visual_reviewed_negative",
                    frames=240,
                    evidence=[
                        f"review/negative_video_lifts_negative_640_{n:04}.jpg"
                        for n in range(0, 240, 60)
                    ]
                    + ["review/lifts_frame180.png"],
                    note=(
                        "Every frame represented and inspected; buildings/windows and cranes; "
                        "bottom edge later includes backs of heads only; native frame180 checked;"
                        " no visible faces"
                    ),
                ),
                dict(
                    id="building_negative_640",
                    status="reclassified_mixed_positive",
                    note=(
                        "Raw sheet frames29-59 already show two real people entering; never "
                        "treated as pure negative; retains original source ID and all "
                        "predictions. Statue is background, real visible faces are positives."
                    ),
                ),
            ],
            limitation=(
                "Full-frame visual coverage at 240px audit tiles plus native "
                "ambiguous-frame check, not pixel-level proof that no subpixel/distant "
                "face exists"
            ),
        ),
    )


def annotate_positives():
    manifest = json.loads((ROOT / "positive_annotation_manifest.json").read_text(encoding="utf8"))
    # All values below are explicit manual observations of the unannotated images.
    # Face skin outline, including ears where visible, from forehead to chin; no hair.
    single = [
        (300, 62, 431, 220),
        (299, 63, 430, 220),
        (300, 63, 432, 221),
        (300, 60, 432, 215),
        (300, 61, 432, 216),
        (299, 63, 430, 217),
        (299, 62, 432, 216),
        (300, 61, 433, 214),
        (299, 61, 432, 215),
        (299, 62, 431, 217),
        (301, 64, 431, 217),
        (300, 64, 432, 217),
        (300, 65, 432, 217),
        (300, 64, 432, 217),
        (301, 66, 432, 221),
        (301, 67, 432, 222),
        (300, 67, 432, 221),
        (300, 65, 432, 218),
        (300, 65, 432, 219),
        (300, 66, 432, 221),
        (300, 66, 432, 221),
        (300, 67, 432, 222),
        (300, 67, 433, 224),
        (300, 67, 432, 224),
        (300, 65, 432, 221),
    ]
    later = [
        (300, 64, 432, 217),
        (300, 65, 432, 218),
        (300, 65, 433, 218),
        (301, 65, 434, 217),
        (303, 64, 435, 217),
        (302, 66, 435, 221),
        (303, 67, 437, 222),
        (306, 68, 439, 220),
        (306, 68, 439, 220),
        (307, 68, 440, 220),
        (306, 68, 439, 220),
        (302, 69, 435, 220),
        (301, 69, 434, 220),
        (301, 69, 434, 219),
        (301, 70, 434, 220),
        (301, 70, 434, 221),
        (303, 70, 435, 222),
        (303, 70, 436, 223),
        (303, 71, 436, 225),
        (304, 71, 437, 225),
        (303, 71, 436, 225),
        (302, 70, 435, 224),
        (303, 70, 436, 225),
        (304, 70, 437, 224),
        (304, 70, 438, 223),
    ]
    main = [
        (151, 84, 216, 166),
        (147, 82, 214, 165),
        (137, 80, 213, 172),
        (134, 77, 218, 177),
        (137, 76, 221, 184),
        (130, 70, 220, 180),
        (128, 68, 219, 179),
        (126, 66, 220, 181),
        (125, 65, 219, 177),
        (124, 65, 219, 177),
        (120, 63, 216, 176),
        (117, 62, 213, 176),
        (114, 60, 211, 177),
        (115, 61, 212, 178),
        (115, 61, 212, 179),
        (115, 62, 214, 180),
        (116, 63, 215, 183),
        (117, 64, 215, 185),
        (119, 64, 217, 185),
        (119, 65, 217, 187),
        (120, 67, 219, 188),
        (121, 68, 221, 189),
        (122, 68, 222, 190),
        (124, 69, 222, 189),
        (125, 70, 222, 190),
    ]
    curly = [
        (53, 115, 78, 143),
        (53, 114, 78, 142),
        (42, 119, 67, 149),
        (65, 109, 91, 139),
        (65, 109, 92, 140),
        (64, 104, 93, 134),
        (64, 101, 93, 132),
        (65, 100, 94, 131),
        (65, 99, 94, 130),
        (65, 99, 94, 130),
        (65, 99, 94, 130),
        (65, 99, 94, 130),
        (64, 100, 94, 131),
        (64, 100, 94, 131),
        (64, 101, 94, 132),
        (64, 102, 94, 133),
        (64, 104, 94, 135),
        (65, 105, 95, 136),
        (65, 106, 95, 137),
        (65, 108, 95, 139),
        (66, 110, 96, 141),
        (66, 112, 96, 143),
        (67, 114, 97, 145),
        (67, 115, 97, 145),
        (67, 117, 97, 146),
    ]
    right = [
        None,
        None,
        (287, 140, 309, 169),
        (309, 141, 332, 172),
        (310, 142, 333, 174),
        (312, 143, 335, 176),
        (313, 144, 336, 177),
        (314, 145, 337, 178),
        (315, 145, 338, 179),
        (316, 146, 339, 180),
        (317, 146, 340, 180),
        (318, 146, 341, 181),
        (319, 146, 341, 182),
        (319, 147, 342, 183),
        (319, 148, 342, 184),
        (320, 149, 343, 185),
        (320, 150, 343, 186),
        (321, 151, 344, 187),
        (322, 152, 345, 188),
        (323, 153, 346, 189),
        (323, 154, 346, 190),
        (324, 155, 347, 191),
        (324, 156, 347, 192),
        (325, 157, 348, 193),
        (326, 159, 349, 194),
    ]
    left = [
        (0, 114, 49, 206),
        (0, 138, 61, 217),
        (0, 126, 38, 217),
        (0, 137, 56, 228),
        (0, 139, 54, 228),
        (0, 143, 39, 231),
        (0, 147, 31, 231),
        (0, 153, 27, 228),
    ]
    hat = [
        (232, 110, 275, 158),
        (233, 111, 276, 158),
        (233, 113, 276, 160),
        (234, 115, 276, 162),
        (234, 116, 276, 163),
        (233, 115, 275, 163),
        (233, 114, 275, 161),
        (232, 114, 274, 161),
        (231, 113, 273, 160),
        (230, 113, 272, 160),
        (230, 113, 272, 160),
        (229, 113, 271, 160),
        (229, 113, 270, 160),
        (228, 112, 269, 160),
        (227, 112, 268, 160),
        (226, 112, 267, 160),
        (225, 113, 266, 161),
        (224, 113, 265, 162),
        (223, 113, 263, 161),
        (222, 112, 262, 160),
        (221, 112, 260, 160),
        (220, 112, 258, 159),
        (219, 112, 256, 158),
        (219, 111, 255, 158),
        (219, 110, 253, 158),
    ]
    woman = [
        (305, 108, 339, 151),
        (305, 108, 339, 151),
        (305, 110, 339, 153),
        (305, 112, 339, 155),
        (305, 112, 339, 155),
        (305, 113, 339, 155),
        (305, 113, 339, 155),
        (304, 113, 338, 155),
        (304, 113, 338, 155),
        (303, 114, 337, 156),
        (301, 116, 335, 158),
        (296, 117, 330, 159),
        (289, 121, 325, 162),
        (291, 122, 326, 163),
        (294, 121, 329, 162),
        (298, 120, 332, 161),
        (303, 118, 336, 159),
        (307, 117, 340, 157),
        (311, 116, 344, 156),
        (314, 115, 347, 155),
        (316, 114, 349, 155),
        (318, 114, 351, 155),
        (320, 113, 352, 154),
        (321, 113, 352, 154),
        (321, 112, 352, 153),
    ]
    man = [
        (368, 79, 421, 137),
        (370, 77, 421, 136),
        (377, 77, 421, 136),
        (390, 76, 421, 134),
        (393, 77, 421, 134),
        (395, 78, 421, 134),
        (395, 77, 421, 134),
        (395, 76, 421, 134),
        (395, 75, 421, 134),
        (396, 74, 421, 133),
        (396, 72, 421, 132),
        (398, 68, 421, 126),
        (402, 62, 421, 120),
        (403, 62, 421, 121),
        (397, 65, 421, 124),
        (384, 69, 421, 129),
        (376, 68, 421, 128),
        (370, 68, 421, 128),
        (367, 68, 421, 128),
        (363, 68, 419, 128),
        (360, 68, 416, 128),
        (358, 68, 414, 128),
        (356, 68, 412, 129),
        (354, 68, 410, 129),
        (353, 68, 409, 129),
    ]
    for e in manifest["entries"]:
        k = int(e["id"].rsplit("_", 1)[1])
        video = e["video"]
        boxes = []
        ignored = []
        if video == "single_face_640":
            boxes = [single[k]]
        elif video == "single_face_later_640":
            boxes = [later[k]]
        elif video == "interview_new_640":
            boxes = (
                [main[k], curly[k]]
                + ([right[k]] if right[k] else [])
                + ([left[k]] if k < len(left) else [])
            )
            if k == 0:
                boxes.append((342, 91, 360, 120))
            elif k == 1:
                boxes.append((341, 91, 360, 120))
            if k <= 2:
                boxes.append((116, 128, 139, 157))
            # Tiny distant crowd faces cannot be reliably box-annotated here.
            ignored = [(0, 110, 20, 165)] if k >= 8 else []
        elif video == "interview_new2_640":
            boxes = [hat[k], woman[k], man[k]]
            ignored = [(276, 65, 305, 110), (275, 165, 302, 195)]
        elif video == "interview_640":
            # Laptop hides one face; another is cut to a narrow left-edge sliver.
            ignored = [(216, 0, 245, 119), (347, 65, 408, 105)]
        elif video == "building_negative_640":
            # New source retained after rejecting the initial pure-negative assumption.
            # Source is statue/architecture background plus real people entering/leaving.
            boxes = {
                3: [(218, 250, 333, 338), (332, 255, 398, 323)],
                4: [(144, 264, 215, 337)],
                5: [(0, 276, 30, 341)],
                8: [(388, 377, 410, 404)],
                9: [(246, 365, 266, 391)],
                10: [(105, 369, 126, 397)],
            }.get(k, [])
            if k == 4:
                ignored = [(0, 269, 25, 341)]
        e.update(
            status="manual_visual_annotation",
            objects=[dict(bbox=list(b), ignore=False) for b in boxes]
            + [dict(bbox=list(b), ignore=True) for b in ignored],
        )
        e["annotation_scope"] = (
            "diagnostic_incomplete_crowd"
            if video == "interview_new_640"
            else "partial_ignore_diagnostic"
            if video == "interview_640"
            else "exhaustive_visible_foreground_local"
        )
    manifest["protocol"] = dict(
        box=(
            "zero-based half-open xyxy native input pixels; visible facial skin "
            "forehead to chin including ears, excluding hair"
        ),
        matching=(
            "IoU >= 0.5; score-ordered one-to-one matching; unmatched predictions "
            "overlapping explicit ignore regions at IoU>=0.5 ignored"
        ),
        annotation_origin=(
            "Assistant read original unannotated frames/contact sheets and entered "
            "explicit coordinates; never initialized from detector predictions"
        ),
        scope=(
            "100 fixed frames from single-person intervals, indoor three-person new "
            "source, and architecture/people-enter-leave new source form the primary "
            "local labelled set (some architecture frames have no visible face). 25 "
            "laptop-obscured frames and 25 incomplete-crowd frames are separate "
            "diagnostics. Small distant crowd faces below approximately 24px are not "
            "exhaustively labelled and are excluded from primary whole-image metrics."
        ),
        minimum_scale=(
            "Primary set labels every identifiable visible real face, including "
            "~26px-high small faces and clipped side faces; ambiguous tiny "
            "child/background regions explicitly ignored in interview_new2. No "
            "minimum-size exclusion added after predictions."
        ),
        limitation=(
            "Approximate manual rectangles, not externally curated ground truth. "
            "Parent independently reviewed all 25 cells of gt_interview_new2_640 and "
            "gt_single_face_later_640, 50-frame second visual spot-check, not "
            "independent reannotation. Not official FDDB protocol."
        ),
    )
    write_json(ROOT / "positive_annotations.json", manifest)
    # Raw+GT overlays allow the parent/reviewer to assess annotation quality independently.
    for video in sorted({e["video"] for e in manifest["entries"]}):
        tiles = []
        for e in manifest["entries"]:
            if e["video"] != video:
                continue
            image = cv2.imread(e["image"])
            for o in e["objects"]:
                x1, y1, x2, y2 = o["bbox"]
                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2 - 1, y2 - 1),
                    (0, 140, 255) if o["ignore"] else (255, 0, 255),
                    1,
                )
            tiles.append((e["id"].rsplit("_", 1)[1], image))
        montage(
            tiles,
            ROOT / "review" / f"gt_{video}.jpg",
            cols=5,
            size=(384, 280 if video != "interview_new_640" else 700),
        )


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["add_later_clip", "review_negatives", "annotate_positives"])
    a = p.parse_args()
    globals()[a.stage]()


if __name__ == "__main__":
    main()
