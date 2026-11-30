"""수업 템플릿에 결과를 채워 보고서 PPT 만들기.

실행: python ppt/fill_template.py [--en]   (--en이면 영어판)
템플릿은 저장소에 없음: ppt/template_src.pptx에 두거나 TEMPLATE=경로로 지정.
슬라이드 숫자는 전부 results/*.json에서 읽어서 넣는다.
"""
import json
import os
import re
import sys

import cv2
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

EN = "--en" in sys.argv  # --en을 주면 영어판
L = lambda ko, en: en if EN else ko  # 한국어/영어 문구 중 하나 고르기

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
SRC = os.environ.get("TEMPLATE", os.path.join(HERE, "template_src.pptx"))  # 수업 템플릿 (저장소에는 없음)
OUT = os.environ.get("PPT_OUT") or os.path.join(HERE, "Assignment02_3D_motion_최재석" + ("_EN" if EN else "") + ".pptx")
VID = os.path.join(os.path.dirname(ROOT), "data", "raw_videos")

# 결과 숫자 불러오기
M = json.load(open(os.path.join(ROOT, "results", "metrics.json"), encoding="utf-8"))
P = json.load(open(os.path.join(ROOT, "results", "problems.json"), encoding="utf-8"))
T = json.load(open(os.path.join(ROOT, "results", "tuning.json"), encoding="utf-8"))
CW, BF, S = M["acro_cartwheel"], M["acro_backflip"], M["_summary"]
REAL = [n for n in ("real_cartwheel", "real_handstand", "real_backhandspring") if n in M]
CH = T["chosen"]
AB = {k: v["mean"] for k, v in T["ablation"].items()}


def thumb(name, frac):
    """영상에서 사람 중심으로 정사각형 한 장을 잘라 썸네일로 저장."""
    out = os.path.join(HERE, f"thumb_{name}.jpg")
    path = next((os.path.join(VID, name + e) for e in (".mp4", ".avi") if os.path.exists(os.path.join(VID, name + e))), None)
    if path is None:
        return out
    cap, frames = cv2.VideoCapture(path), []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(im)
    k = int((len(frames) - 1) * frac)
    im = frames[k]
    h, w = im.shape[:2]
    img = np.load(os.path.join(ROOT, "data", f"{name}.npz"))["image"][k]
    cx = int(np.nanmedian(img[:, 0])) if not np.isnan(img).all() else w // 2
    x0 = int(np.clip(cx - h // 2, 0, w - h))
    cv2.imwrite(out, im[:, x0:x0 + h], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


# 템플릿에 맞춘 색
BLUE = RGBColor(0x00, 0x6C, 0xB8)
TEAL = RGBColor(0x49, 0xA0, 0x9A)
ORANGE = RGBColor(0xC8, 0x64, 0x1A)
TEXT = RGBColor(0x2B, 0x2B, 0x2B)
MUTED = RGBColor(0x6B, 0x6B, 0x6B)
RED = RGBColor(0xB3, 0x26, 0x1E)
TINT = RGBColor(0xEE, 0xF4, 0xFA)
TINT2 = RGBColor(0xFB, 0xF1, 0xE8)
LINE = RGBColor(0xD9, 0xD9, 0xD9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


# 숫자와 단위 사이에서 줄이 안 바뀌게 (예: 31 cm)
UNIT = re.compile(r"(\d) (cm|%|Hz|s\b|m/s²)")


def text(slide, x, y, w, h, paras, size=11, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         name=None, space=3, font=None):
    """텍스트 상자 추가. paras는 문단 목록이고, 문단은 문자열 또는 [(글자, 옵션)] 목록."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        runs = p if isinstance(p, list) else [(p, {})]
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        para._p.get_or_add_pPr().set("latinLnBrk", "0")  # 영어 단어가 중간에서 잘리지 않게
        for t, o in runs:
            r = para.add_run()
            r.text = UNIT.sub("\\1\u00a0\\2", t)  # 숫자와 단위를 붙여 둠
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
            if o.get("font", font):
                r.font.name = o.get("font", font)
    return tb


# 01 Data Acquisition 같은 소제목
def heading(slide, x, y, w, num, title, color=BLUE):
    runs = ([(f"{num}  ", {"color": TEAL})] if num else []) + [(title, {"color": color})]
    text(slide, x, y, w, 0.3, [runs], size=15, bold=True, name=f"heading_{num or title}")


# 배경 상자
def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(1)
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    if name:
        s.name = name
    s.text_frame.text = ""
    return s


# 그림 넣기
def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


def delete_shape(shape):
    shape._element.getparent().remove(shape._element)


# 템플릿 본문 자리를 비우고 슬라이드 제목만 바꿈
def clear_body(slide, title):
    for sh in list(slide.shapes):
        if sh.has_text_frame and sh.name in ("TextBox 33", "TextBox 2", "TextBox 3"):
            delete_shape(sh)
        elif sh.has_text_frame and sh.name == "TextBox 6":
            sh.text_frame.paragraphs[0].runs[0].text = title
            for r in sh.text_frame.paragraphs[0].runs[1:]:
                r.text = ""


# 발표자 노트
def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


# 템플릿 슬라이드 6장: 표지, 본문 4장, 마지막 장
prs = Presentation(SRC)
s_title, s2, s3, s4, s5, s_end = prs.slides
g = lambda v, s, k: M[v]["gt"][s][k]
# metrics.json 안의 지표 이름
HIP, HIPU, LOW, POSE, LR, BONE, ACC, BELOW = (
    "hip height error (cm)", "hip height error, upside-down (cm)", "lowest joint height error (cm)",
    "pose error MPJPE (cm)", "left/right swapped (% frames)", "bone length error (cm)", "acceleration error (m/s^2)",
    "below floor >2cm (% frames)")
EV = P["eval_videos"]


def real_upside(n):
    """실제 영상에서 가장 뒤집힌 프레임의 골반 높이 (수업 방법, 개선 방법)."""
    R = os.path.join(ROOT, "results")
    o, p = np.load(os.path.join(R, f"{n}_ours.npy")), np.load(os.path.join(R, f"{n}_provided.npy"))
    kept = np.load(os.path.join(R, f"{n}_ours_stages.npz"))["kept"]
    f = int(np.argmin(o[:, 0, 1] - (o[:, 23, 1] + o[:, 24, 1]) / 2))
    k = int(np.clip(np.searchsorted(kept, f, side="right") - 1, 0, len(kept) - 1))
    return (p[k, 23, 1] + p[k, 24, 1]) / 2 * 100, (o[f, 23, 1] + o[f, 24, 1]) / 2 * 100


# 표지: 이름
text(s_title, 0.74, 4.45, 6, 0.4, ["최재석"], size=18, color=WHITE, name="author")

# 슬라이드 2: 데이터 획득, 문제점
clear_body(s2, "Data Acquisition & Problem Identification")
LX, LW = 0.5, 4.5
heading(s2, LX, 1.38, LW, "01", "Data Acquisition")
# 왜 곡예 영상을 골랐는지
text(s2, LX, 1.72, LW, 0.55, [[(L("왜 곡예인가  ", "Why acrobatics  "), {"bold": True, "color": BLUE}),
                              (L("기말 프로젝트는 가상 영상(모션캡처 렌더링)으로 학습한 곡예 분류기가 실제 영상에서도 "
                                 "통하는지 보는 sim-to-real 실험이다. 그래서 같은 영상의 BlazePose 출력을 가상은 정답 3D와, "
                                 "실제는 같은 문제가 있는지 비교한다. 곡예는 뒤집혀서 '발 = 바닥' 가정이 먼저 깨진다.",
                                 "the final project trains an acrobatics classifier on rendered videos and tests it on real "
                                 "people (sim-to-real). Here the same videos' BlazePose output is checked: rendered against "
                                 "true 3D, real for the same problems. Flips break the 'feet = floor' assumption "
                                 "first."), {})]],
     size=9.5, space=0)
# 영상 썸네일 4장
for i, (n, fr, lab) in enumerate([("acro_cartwheel", 0.56, L("옆돌기 (가상)", "Cartwheel (sim)")),
                                   ("acro_backflip", 0.64, L("백플립 (가상)", "Back flip (sim)")),
                                   ("real_cartwheel", 0.5, L("옆돌기 (실제)", "Cartwheel (real)")),
                                   ("real_handstand", 0.8, L("물구나무 (실제)", "Handstand (real)"))]):
    picture(s2, thumb(n, fr), LX + i * 1.13, 2.48, h=0.82, name=f"thumb_{n}")
    text(s2, LX + i * 1.13, 3.3, 1.1, 0.2, [lab], size=8.5, color=MUTED, space=0)
# 데이터 구성, BlazePose 설정
text(s2, LX, 3.55, LW, 0.95, [
    [(L("데이터 ", "Data "), {"bold": True, "color": BLUE}),
     (L(f"가상 영상(정답 3D 있음) {S['n']}개 = 동작 4종 × 카메라 3방향(0°/45°/90°), 실제 사람 영상(HMDB51) "
        f"{len(REAL)}개. 필터 세기 같은 숫자는 평가에 안 쓰는 가상 영상 {len(T['dev'])}개(DEV)만 보고 정했다.",
        f"{S['n']} rendered videos with true 3D (4 motions × 3 camera angles) and {len(REAL)} real videos (HMDB51). "
        f"Settings such as the filter strength were chosen on {len(T['dev'])} other rendered videos (DEV) only."), {})],
    [("BlazePose ", {"bold": True, "color": BLUE}),
     (L("참고 코드 설정 그대로. 사람을 못 찾은 프레임은 한 번 더 검출하고, 그래도 안 되면 영상을 180° 돌려서 "
        "검출 → s1_extract.py",
        "reference settings. Frames with no person found are detected once more, and if that fails, on the video "
        "turned 180° → s1_extract.py"), {})],
], size=9.5, space=2)

heading(s2, LX, 4.55, LW, "02", "Problems found")
cv_cw = P["bone_cv_raw"]["acro_cartwheel"]
# 문제점 4개
probs = [
    (L("① 바닥 기준 없음 (c)", "① No floor reference (c)"),
     L(f"골반이 원점 → 몸이 바닥 아래 ~{np.mean(list(P['raw_lowest_joint_cm'].values())):.0f} cm, "
       f"백플립 골반 실제 변화 {P['backflip_true_hip_range_cm']:.0f} cm ↔ raw {P['backflip_raw_hip_range_cm']:.1f} cm",
       f"the hip is the origin → body ~{np.mean(list(P['raw_lowest_joint_cm'].values())):.0f} cm below the floor; "
       f"the back-flip hip truly moves {P['backflip_true_hip_range_cm']:.0f} cm ↔ raw {P['backflip_raw_hip_range_cm']:.1f} cm")),
    (L("② 뒤집히면 무너짐 (a, b)", "② Breaks upside-down (a, b)"),
     L(f"검출 실패 {EV['missing_upright_pct']:.1f} → {EV['missing_upside_pct']:.0f} %, "
       f"좌우 뒤바뀜 {EV['lr_swapped_upright_pct']:.0f} → {EV['lr_swapped_upside_pct']:.0f} % (바로 선 → 뒤집힘, 12개 평균)",
       f"missed frames {EV['missing_upright_pct']:.1f} → {EV['missing_upside_pct']:.0f} %, left/right swapped "
       f"{EV['lr_swapped_upright_pct']:.0f} → {EV['lr_swapped_upside_pct']:.0f} % (upright → upside-down, mean of 12)")),
    (L("③ 뼈 길이 변동 (d)", "③ Bone lengths drift (d)"),
     L(f"같은 뼈 길이가 프레임마다 평균 {EV['bone_cv_pct']:.0f} % 흔들림(옆돌기 {cv_cw:.0f} %), "
       f"정강이 {P['shin_cm']['raw_median']:.0f} cm (정답 {P['shin_cm']['true']:.0f} cm)",
       f"length CV {EV['bone_cv_pct']:.0f} % (mean of 12; cartwheel {cv_cw:.0f} %), shin "
       f"{P['shin_cm']['raw_median']:.0f} cm vs true {P['shin_cm']['true']:.0f} cm")),
    (L("④ 좌표가 거울상", "④ Mirrored coordinates"),
     L(f"참고 코드는 y축만 뒤집어서 왼쪽·오른쪽이 바뀐 거울상이 된다. z축도 뒤집으면 가상 영상 "
       f"{P['mirror']['clips']}개 중 {P['mirror']['lower_when_fixed']}개에서 자세 오차가 평균 {P['mirror']['mean_gain_cm']:.0f} cm 준다",
       f"the reference (x, −y, z) flips one axis only → a mirror image. Flipping z too lowers the pose error in "
       f"{P['mirror']['lower_when_fixed']}/{P['mirror']['clips']} rendered clips (mean {P['mirror']['mean_gain_cm']:.0f} cm)")),
]
y = 4.93
for t, d in probs:
    text(s2, LX, y, LW + 0.25, 0.5, [[(t + "  ", {"bold": True, "color": RED}), (d, {})]], size=9.5, space=0)
    y += 0.5

# 오른쪽: 문제점 그림과 정리 상자
picture(s2, os.path.join(FIG, "fig2_problems.png"), 5.3, 1.38, w=7.55, name="fig_problems")
box(s2, 5.3, 6.4, 7.55, 0.7, fill=TINT, name="takeaway")
text(s2, 5.5, 6.47, 7.2, 0.58, [
    [(L("정리  ", "Takeaway  "), {"bold": True, "color": BLUE}),
     (L("수업 방법은 '발 = 바닥'을 가정한다. 서 있을 때는 ①을 잘 고치지만, 곡예에서 발이 위로 가면 골반을 바닥까지 "
        "끌어내리고 ②③은 그대로 남는다 → 뒤집힘에 강한 후처리를 설계하고, 정답과 같은 프레임에서 비교했다.",
        "The provided method assumes 'feet = floor'. It fixes ① for standing poses, but when the feet go up it drags "
        "the hips down to the floor, and ② ③ remain → I designed post-processing that survives upside-down poses and "
        "compared all methods with the ground truth on the same frames."), {})]],
     size=10, anchor=MSO_ANCHOR.MIDDLE)
notes(s2, L("가상 영상은 CMU 모션캡처를 Blender로 렌더링해서 프레임마다 정답 관절이 있다. 실제 영상은 기말 프로젝트의 실제 데이터인 "
            "HMDB51에서 골랐다. ④는 정답과 비교하다가 발견했다: 거울상인 채로 비교하면 클립에 따라 자세 오차가 최대 "
            f"{P['mirror']['max_gain_cm']:.0f} cm까지 크게 나온다. 높이만 쓰는 수업 후처리에는 영향이 없다.",
            "The rendered videos are CMU motion capture rendered in Blender, so every frame has true joints. The real "
            "clips come from HMDB51, the real-world data of the final project. ④ was found while comparing with the "
            "ground truth: left mirrored, the pose error is up to "
            f"{P['mirror']['max_gain_cm']:.0f} cm too large depending on the clip. It does not affect the provided "
            "post-processing, which only uses heights."))

# 슬라이드 3: 후처리 방법
clear_body(s3, "Post-Processing")
# 왼쪽: 수업 방법 코드와 한계
heading(s3, 0.5, 1.38, 4.6, "01", "Provided method")
box(s3, 0.5, 1.78, 4.55, 2.0, fill=TINT2, name="provided_box")
text(s3, 0.68, 1.88, 4.25, 0.9, [
    [("p1_2_post_processing.py", {"bold": True, "color": ORANGE})],
    [("foot_y = min(y[31], y[32])   ", {"font": "Consolas", "size": 9.5}),
     (L("# 매 프레임 발끝", "# toes, every frame"), {"color": MUTED, "size": 9})],
    [("y = y - foot_y", {"font": "Consolas", "size": 9.5})],
    [("y = max(y, 0)                ", {"font": "Consolas", "size": 9.5}),
     (L("# 바닥 아래는 0으로", "# below floor -> 0"), {"color": MUTED, "size": 9})],
], size=10, space=1)
text(s3, 0.68, 2.86, 4.25, 0.95, [
    [(L("효과  ", "Effect  "), {"bold": True}), (L("바닥 아래 프레임 100 % → 0 %", "frames below the floor 100 % → 0 %"), {})],
    [(L("한계  ", "Limit  "), {"bold": True, "color": RED}),
     (L("뒤집히면 발이 맨 위라 몸이 바닥 밑으로 내려가고 0으로 잘려 납작해진다(골반 0 cm). "
        "공중 구간도 바닥에 붙고, ②③은 그대로다.",
        "upside-down, the feet are on top → the body sinks below the floor and the clamp flattens it (hip 0 cm). "
        "Airborne frames are pinned to 0 too. ② ③ unchanged."), {})],
], size=10, space=2)

# 오른쪽: 개선 방법 6단계 상자
heading(s3, 5.4, 1.38, 7.4, "02", "Improved method (bonus): 6-step pipeline")
steps = [
    ("⓪ Re-detect", L("놓친 프레임\n한 번 더 검출\n(안 되면 180°)", "missed frames:\ndetect again\n(else 180°)")),
    ("① Gap fill", L("빈 프레임을\n앞뒤 값으로\n이어 채움", "fill empty\nframes from\nneighbours")),
    ("② Despike", L("주변보다 튀는\n값을 지우고\n다시 채움", "remove values\nthat jump,\nrefill")),
    ("③ Bone length", L("뼈 길이를\n하나로 고정\n(방향만 사용)", "one length\nper bone\n(keep direction)")),
    ("④ Smoothing", L(f"{CH['cutoff']:g} Hz보다\n빠른 떨림\n제거", f"remove jitter\nfaster than\n{CH['cutoff']:g} Hz")),
    ("⑤ Ground", L("가장 낮은\n관절로\n바닥 맞춤", "floor from\nthe lowest\njoint")),
]
# 상자를 가로로 놓고 사이에 화살표
x, w_, gap = 5.4, 1.08, 0.2
for i, (t, d) in enumerate(steps):
    hi = i in (0, 5)
    box(s3, x, 1.78, w_, 1.2, fill=BLUE if hi else TINT, name=f"step{i}")
    text(s3, x + 0.07, 1.85, w_ - 0.12, 1.15, [[(t, {"bold": True, "color": WHITE if hi else BLUE, "size": 9.5})],
                                               [(d, {"color": WHITE if hi else TEXT, "size": 8.5})]], space=2)
    if i < len(steps) - 1:
        c = s3.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + w_ + 0.02), Inches(2.4),
                                    Inches(x + w_ + gap - 0.02), Inches(2.4))
        c.line.color.rgb = MUTED
        c.line.width = Pt(1.25)
        c.line._get_or_add_ln().append(c.line._get_or_add_ln().makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    x += w_ + gap
# ⑤ 바닥 맞추기 설명
text(s3, 5.4, 3.1, 7.45, 0.75, [
    [(L("⑤ 핵심  ", "⑤ Key idea  "), {"bold": True, "color": BLUE}),
     (L("발 대신 '가장 낮은 관절'(손·머리 포함)을 바닥 기준으로 쓴다. 공중에 뜬 높이는 영상에서 그 관절이 "
        "바닥선보다 몇 픽셀 위인지 재고, 몸통 길이로 cm로 바꾼다. 0으로 자르지 않아서 뒤집혀도, 떠 있어도 맞는다.",
        "the floor reference is the lowest joint (hands and head included), not the feet. How high it floats is "
        "measured in the video (pixels above the floor line, converted to cm with the torso length). Nothing is "
        "cut at 0, so it works upside-down and in the air."), {})]],
     size=9.5, space=0)

# 아래: 파라미터 선택 그림과 이유
picture(s3, os.path.join(FIG, "fig3_tuning.png"), 0.45, 4.0, w=7.9, name="fig_tuning")
heading(s3, 8.55, 4.0, 4.3, "03", "Why these choices (DEV)")
band = max(T["band99"][n] for n in T["dev"])
abl = lambda k, mt: (AB[k][mt] / AB["all steps"][mt] - 1) * 100
dist = np.mean([T["filter_distortion_cm"][n] for n in T["dev"]])
hu0, hu1 = AB["all steps"][HIPU], AB["- image clearance"][HIPU]
text(s3, 8.55, 4.4, 4.35, 2.95, [
    [(L("필터 세기  ", "Filter  "), {"bold": True}),
     (L(f"DEV 정답 움직임의 99 %가 {band:.1f} Hz보다 느리다 → 그보다 빠른 건 떨림으로 보고 {CH['cutoff']:g} Hz로 "
        f"정했다 (a). 더 세게 걸면 진짜 동작까지 깎인다.",
        f"99 % of the DEV true motion is slower than {band:.1f} Hz → anything faster is jitter, so {CH['cutoff']:g} Hz "
        f"(a). A stronger filter would cut real motion too."), {})],
    [(L("신뢰도 필터  ", "Confidence  "), {"bold": True}),
     (L("신뢰도(visibility)가 낮은 관절을 지우면 곡예의 공중 구간까지 지워져서 쓰지 않았다 (b).",
        "deleting low-visibility joints also deletes real airborne frames, so it is off (b)."), {})],
    [(L("단계가 다 필요한가  ", "Is every step needed  "), {"bold": True}),
     (L(f"하나씩 빼 보면 오차가 커진다 (c). 바닥 높이 측정을 빼면 뒤집힌 골반 오차 {hu0:.0f} → {hu1:.0f} cm, "
        f"떨림 제거를 빼면 가속도 오차 +{abl('- smoothing', ACC):.0f} %, 뼈 고정을 빼면 길이 오차 "
        f"+{abl('- bone fix', BONE):.0f} %.",
        f"removing one at a time makes errors grow (c): without the floor height measurement the upside-down hip "
        f"error goes {hu0:.0f} → {hu1:.0f} cm, without smoothing the acceleration error +{abl('- smoothing', ACC):.0f} %, "
        f"without the bone fix the bone length error +{abl('- bone fix', BONE):.0f} %."), {})],
], size=9.5, space=5)
notes(s3, L("모든 단계는 motionlib.py, 파라미터 선택은 s3_tune.py(DEV 4클립), 실행은 s4_postprocess.py. "
            "수업 방법은 참고 코드의 create_height_corrected_target()과 같은 6줄을 그대로 쓴다.",
            "All steps are in motionlib.py, the parameter choice in s3_tune.py (4 DEV clips), the run in s4_postprocess.py. "
            "The provided method uses the same 6 lines as create_height_corrected_target() in the reference code."))

# 슬라이드 4: 정량 결과
clear_body(s4, "Results & Evaluation")
picture(s4, os.path.join(FIG, "fig4_results.png"), 0.45, 1.4, w=7.4, name="fig_results")

# 오른쪽 표: 옆돌기, 백플립의 raw / 수업 / 개선
rows = [
    ("Frames with a pose (%)", None, "{:.0f}"),
    ("Hip height error (cm)", HIP, "{:.1f}"),
    ("  … when upside-down", HIPU, "{:.1f}"),
    ("Lowest joint height err. (cm)", LOW, "{:.1f}"),
    ("Pose error MPJPE (cm)", POSE, "{:.1f}"),
    ("Left/right swapped (%)", LR, "{:.0f}"),
    ("Bone length error (cm)", BONE, "{:.1f}"),
    ("Rel. accel. error (m/s²)", ACC, "{:.1f}"),
    ("Below floor > 2 cm (%)", BELOW, "{:.0f}"),
]
TX, TY, TW, RH = 8.0, 1.4, 4.85, 0.265
tbl = s4.shapes.add_table(len(rows) + 2, 7, Inches(TX), Inches(TY), Inches(TW), Inches(RH * (len(rows) + 2))).table
for i, wd in enumerate([1.73] + [0.52] * 6):
    tbl.columns[i].width = Inches(wd)


# 표 칸 하나 채우기
def cell(t, r, c, s, bold=False, color=TEXT, fill=None, size=8.5, align=PP_ALIGN.CENTER):
    ce = t.cell(r, c)
    ce.text = ""
    p = ce.text_frame.paragraphs[0]
    p.alignment = align
    p._p.get_or_add_pPr().set("latinLnBrk", "0")
    run = p.add_run()
    run.text = s
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    ce.margin_left = ce.margin_right = Inches(0.04)
    ce.margin_top = ce.margin_bottom = Inches(0.01)
    ce.vertical_anchor = MSO_ANCHOR.MIDDLE
    ce.fill.solid()
    ce.fill.fore_color.rgb = fill or WHITE


tbl.first_row = False
tbl.horz_banding = False
cell(tbl, 0, 0, "vs ground truth, same frames", bold=True, color=MUTED, align=PP_ALIGN.LEFT, size=8)
tbl.cell(0, 1).merge(tbl.cell(0, 3))
tbl.cell(0, 4).merge(tbl.cell(0, 6))
cell(tbl, 0, 1, "Cartwheel", bold=True, color=WHITE, fill=BLUE)
cell(tbl, 0, 4, "Back flip", bold=True, color=WHITE, fill=BLUE)
cell(tbl, 1, 0, "metric", bold=True, color=MUTED, align=PP_ALIGN.LEFT, size=8)
for c, (lab, col) in enumerate([("raw", MUTED), ("prov.", ORANGE), ("impr.", BLUE)] * 2, start=1):
    cell(tbl, 1, c, lab, bold=True, color=col, fill=TINT)
for r, (lab, key, fmt) in enumerate(rows, start=2):
    cell(tbl, r, 0, lab, align=PP_ALIGN.LEFT, size=8)
    for v, vid in enumerate(("acro_cartwheel", "acro_backflip")):
        vals = [M[vid]["frames_with_pose_pct"][s] if key is None else g(vid, s, key) for s in ("raw", "provided", "ours")]
        best = fmt.format((max if key is None else min)(vals))
        for k, val in enumerate(vals):
            cell(tbl, r, 1 + 3 * v + k, fmt.format(val), bold=fmt.format(val) == best, color=BLUE if k == 2 else TEXT,
                 fill=WHITE if r % 2 else RGBColor(0xF7, 0xF7, 0xF7))
# 표 아래 설명 (채점 방법, 지표 정의)
y_note = TY + RH * (len(rows) + 2) + 0.04
rec = [M[n].get("gt_recovered", {}).get(POSE) for n in ("acro_cartwheel", "acro_backflip")]
text(s4, TX, y_note, TW, 0.5,
     [L("세 방법을 같은 프레임에서 비교했다(굵게 = 가장 좋음). 자세 오차(MPJPE) = 정답과 몸 위치·방향을 맞춘 뒤 "
        "관절 위치 차이의 평균. 가속도 오차 = 떨림이 얼마나 큰지.",
        "All three methods are scored on the same frames (bold = best). Pose error (MPJPE) = mean joint distance "
        "after lining the body up with the truth. Acceleration error = how much it jitters.")],
     size=8, color=MUTED, space=0)

# 평가 영상 12개 요약 표
nu = S[HIPU]["ours"]["n"]
SR = [("Hip height error (cm)", HIP), (f"  … upside-down ({nu} videos)", HIPU), ("Pose error MPJPE (cm)", POSE),
      ("Rel. accel. error (m/s²)", ACC), ("Below floor > 2 cm (%)", BELOW)]
SY = y_note + 0.6
st = s4.shapes.add_table(len(SR) + 1, 4, Inches(TX), Inches(SY), Inches(TW), Inches(0.25 * (len(SR) + 1))).table
for i, wd in enumerate([1.73, 1.15, 1.15, 0.82]):
    st.columns[i].width = Inches(wd)
st.first_row = False
st.horz_banding = False
cell(st, 0, 0, f"{S['n']} videos, mean ± std", bold=True, color=WHITE, fill=BLUE, align=PP_ALIGN.LEFT, size=8)
cell(st, 0, 1, "provided", bold=True, color=WHITE, fill=BLUE, size=8)
cell(st, 0, 2, "improved", bold=True, color=WHITE, fill=BLUE, size=8)
cell(st, 0, 3, "impr. wins", bold=True, color=WHITE, fill=BLUE, size=8)
for r, (lab, key) in enumerate(SR, start=1):
    row = S[key]
    fill = WHITE if r % 2 else RGBColor(0xF7, 0xF7, 0xF7)
    cell(st, r, 0, lab, align=PP_ALIGN.LEFT, size=8, fill=fill)
    cell(st, r, 1, f"{row['provided']['mean']:.1f} ± {row['provided']['std']:.1f}", size=8, fill=fill)
    cell(st, r, 2, f"{row['ours']['mean']:.1f} ± {row['ours']['std']:.1f}", size=8, fill=fill, color=BLUE,
         bold=row["ours"]["mean"] < row["provided"]["mean"])
    cell(st, r, 3, row["ours_better_than_provided"], size=8, fill=fill)

# 왼쪽 아래: 분석 글
heading(s4, 0.5, 4.55, 7.3, "", "Analysis")
miss_bf = ", ".join(map(str, P["missing"]["acro_backflip"]))
text(s4, 0.5, 4.92, 7.35, 2.4, [
    [(L("수업 방법  ", "Provided  "), {"bold": True, "color": ORANGE}),
     (L(f"raw보다 바닥 높이는 크게 좋아지지만(골반 오차 {S[HIP]['raw']['mean']:.0f} → {S[HIP]['provided']['mean']:.0f} cm), "
        f"뒤집히면 발끝이 기준이 되어 골반이 바닥까지 내려간다(뒤집힌 프레임이 있는 {nu}개 영상 평균 "
        f"{S[HIPU]['provided']['mean']:.0f} cm). 자세와 떨림은 그대로다.",
        f"fixes the floor height compared with raw (hip error {S[HIP]['raw']['mean']:.0f} → "
        f"{S[HIP]['provided']['mean']:.0f} cm), but upside-down the toes become the reference and the hips are pulled to "
        f"the floor (mean {S[HIPU]['provided']['mean']:.0f} cm over the {nu} videos with upside-down frames). Pose and "
        f"jitter are unchanged."), {})],
    [(L("개선 방법  ", "Improved  "), {"bold": True, "color": BLUE}),
     (L(f"뒤집힌 구간 골반 오차 {S[HIPU]['provided']['mean']:.0f} → {S[HIPU]['ours']['mean']:.0f} cm "
        f"({S[HIPU]['ours_better_than_provided']}개 영상에서 더 좋음), 가속도 오차 {S[ACC]['provided']['mean']:.0f} → "
        f"{S[ACC]['ours']['mean']:.0f} m/s² ({S[ACC]['ours_better_than_provided']}). 모든 프레임에 자세가 있다.",
        f"upside-down hip error {S[HIPU]['provided']['mean']:.0f} → {S[HIPU]['ours']['mean']:.0f} cm (better in "
        f"{S[HIPU]['ours_better_than_provided']} videos), acceleration error {S[ACC]['provided']['mean']:.0f} → "
        f"{S[ACC]['ours']['mean']:.0f} m/s² ({S[ACC]['ours_better_than_provided']}). Every frame has a pose."), {})],
    [(L("실패  ", "Failure  "), {"bold": True, "color": RED}),
     (L(f"백플립 최고점은 늦고 낮다(b): 공중에서 MediaPipe가 놓친 프레임이 몰려 있어 앞뒤 값으로 채웠고, "
        f"동작이 빨라 {CH['cutoff']:g} Hz 필터에 일부 깎였다. "
        f"자세 오차는 {S[POSE]['provided']['mean']:.0f} → {S[POSE]['ours']['mean']:.0f} cm로 거의 그대로다: "
        "후처리는 높이·떨림·뼈 길이는 고치지만, MediaPipe가 자세 자체를 틀린 것(몸 방향, 좌우)은 못 고친다.",
        f"the back-flip peak comes late and low (b): MediaPipe missed a run of frames in the air, which were filled "
        f"from their neighbours, and the fast motion is partly cut by the {CH['cutoff']:g} Hz filter. "
        f"The pose error stays at {S[POSE]['provided']['mean']:.0f} → "
        f"{S[POSE]['ours']['mean']:.0f} cm: post-processing fixes height, jitter and bone length, but not a pose "
        "MediaPipe got wrong (body facing, left/right)."), {})],
], size=9.5, space=4)
notes(s4, L("수치는 results/metrics.json에서 읽어 자동으로 채웠다. s5_compare.py가 그림, s4_postprocess.py가 표를 만든다. "
            "평가 영상 12개 = 옆돌기·백플립·물구나무/공중돌기 혼합(89_05)·점프 회전 × 카메라 0°/45°/90°.",
            "All numbers are read from results/metrics.json. s5_compare.py makes the figure, s4_postprocess.py the tables. "
            "The 12 evaluation videos = cartwheel, back flip, handstand/somersault mix (89_05), jump turn × camera "
            "0°/45°/90°."))

# 슬라이드 5: 시각화, 실제 영상, 결론
clear_body(s5, "Results & Evaluation: Visualization")
# 왼쪽: 같은 프레임 비교 그림
picture(s5, os.path.join(FIG, "fig5_keyframes.png"), 0.4, 1.38, h=5.85, name="fig_keyframes")
MX = 6.05
# 가운데: 실제 영상 그림
heading(s5, MX, 1.38, 3.3, "", "Real people (HMDB51)")
picture(s5, os.path.join(FIG, "fig6_real.png"), MX, 1.78, h=3.65, name="fig_real")
RX = 9.4
# 오른쪽: viser 화면과 설명
heading(s5, RX, 1.38, 3.45, "", "Bonus: better visualization")
shot = os.path.join(FIG, "viser_acro_cartwheel_crop.png")
if os.path.exists(shot):
    picture(s5, shot, RX, 1.78, w=3.45, name="viser_shot")
text(s5, RX, 3.6, 3.45, 0.9, [
    [(L("viser 뷰어 ", "viser viewer "), {"bold": True, "color": BLUE}),
     (L("s7_viser_compare.py: 정답 · raw · 수업 · 개선 방법을 한 바닥에 나란히 재생 (접지 초록, 관통 빨강)",
        "s7_viser_compare.py plays truth · raw · provided · improved side by side on one floor (contact green, "
        "penetration red)"), {})],
    [(L("왼쪽 그림 ", "Left figure "), {"bold": True}),
     (L("같은 프레임을 영상 | 정답 | raw | 수업 | 개선으로 비교 (+ compare_*.gif, Unity CSV)",
        "one frame as video | truth | raw | provided | improved (+ compare_*.gif, Unity CSV)"), {})],
], size=8.8, space=2)
# 실제 영상과 가상 영상에서 놓친 프레임, 2차 검출로 찾은 프레임 수
miss = sum(M[n]["missing"] for n in REAL)
t_miss = sum(M[n]["missing"] for n in S["clips"])
t_plain = sum(M[n]["rescued_plain"] for n in S["clips"])
t_rot = sum(M[n]["rescued_rotated"] for n in S["clips"])
hs = real_upside("real_handstand") if "real_handstand" in M else (float("nan"), float("nan"))
pops = ", ".join(f"{M[n]['raw']['glitch frames (>10cm pop)']}→{M[n]['ours']['glitch frames (>10cm pop)']}" for n in REAL)
text(s5, RX, 4.47, 3.45, 0.9, [
    [(L("실제 영상에서도 ", "Real video too  "), {"bold": True, "color": BLUE}),
     (L(f"놓친 {miss}프레임을 한 번 더 검출해서 모두 찾았다(가상 영상은 놓친 {t_miss}개 중 "
        f"{t_plain + t_rot}개). 물구나무에서 수업 방법은 골반이 바닥에 눌리지만({hs[0]:.0f} cm) 개선 방법은 "
        f"{hs[1]:.0f} cm. 10 cm 넘게 튀는 프레임 {pops}.",
        f"detecting again found all {miss} missed frames (rendered: {t_plain + t_rot} of {t_miss}). Handstand hip: "
        f"provided {hs[0]:.0f} cm (pressed to the floor), improved {hs[1]:.0f} cm. Frames jumping > 10 cm: {pops}."), {})],
], size=8.8, space=2)
text(s5, RX, 5.36, 3.45, 0.22, [[("Code  ", {"bold": True, "color": BLUE}),
                                 ("github.com/kisan2970/ai-ml-3d-motion-postprocessing", {})]], size=8, name="repo_link")
# 결론 상자
box(s5, MX, 5.62, 6.8, 1.63, fill=TINT, name="conclusion_box")
text(s5, MX + 0.18, 5.68, 6.45, 1.53, [
    [(L("결론  ", "Conclusion  "), {"bold": True, "color": BLUE, "size": 11}),
     (L(f"'발 = 바닥'은 곡예에서 깨진다. 가장 낮은 관절로 바닥을 맞추고 놓친 프레임을 한 번 더 검출하면, "
        f"뒤집힌 구간 골반 오차가 {S[HIPU]['provided']['mean']:.0f} → {S[HIPU]['ours']['mean']:.0f} cm(뒤집힌 프레임이 있는 "
        f"{nu}개 영상, 동작 3개)로 줄고 모든 프레임에 자세가 생긴다. 실제 영상에서도 같은 실패와 개선이 보인다.",
        f"'feet = floor' breaks in acrobatics. Setting the floor from the lowest joint and detecting missed frames "
        f"again cuts the upside-down hip error from "
        f"{S[HIPU]['provided']['mean']:.0f} to {S[HIPU]['ours']['mean']:.0f} cm ({nu} videos with upside-down frames, "
        f"3 motions) and gives every frame a pose. Real videos show the same failure and the same fix."), {})],
    [(L("한계 → 기말  ", "Limits → final project  "), {"bold": True, "color": RED, "size": 10.5}),
     (L("뒤집힌 몸의 방향·좌우 오류는 MediaPipe 자체 문제라 후처리로 못 고친다 → 기말에서는 2차 검출을 그대로 쓰고 "
        "몸 방향을 맞춰서 분류기에 넣는다. 빠른 공중 동작은 놓친 구간이 길어 채우는 데 한계가 있다. 바닥 측정은 카메라가 "
        f"고정돼 있어야 한다: 카메라가 따라 움직인 실제 영상은 몸이 {M['real_cartwheel']['ours']['lowest joint |height| median (cm)']:.0f}~"
        f"{M['real_backhandspring']['ours']['lowest joint |height| median (cm)']:.0f} cm 떠 있다(고정 카메라 물구나무는 "
        f"{M['real_handstand']['ours']['lowest joint |height| median (cm)']:.0f} cm).",
        "facing and left/right errors of an upside-down body come from MediaPipe and cannot be fixed afterwards → the "
        "final project keeps the second detection and turns the body to one facing before the classifier. Long gaps "
        "in fast airborne motion are hard to fill. The floor measurement needs a fixed camera: with a following camera "
        f"the body floats {M['real_cartwheel']['ours']['lowest joint |height| median (cm)']:.0f}–"
        f"{M['real_backhandspring']['ours']['lowest joint |height| median (cm)']:.0f} cm (fixed-camera handstand "
        f"{M['real_handstand']['ours']['lowest joint |height| median (cm)']:.0f} cm)."),
      {})],
], size=9.2, space=3)
notes(s5, L("GIF: figures/compare_acro_cartwheel.gif, compare_acro_backflip.gif. viser: python s7_viser_compare.py acro_cartwheel. "
            "실제 영상: HMDB51 (CC BY 4.0) 옆돌기·물구나무·백핸드스프링, 원본은 저장소에 넣지 않았다.",
            "GIF: figures/compare_acro_cartwheel.gif, compare_acro_backflip.gif. viser: python s7_viser_compare.py "
            "acro_cartwheel. Real videos: HMDB51 (CC BY 4.0) cartwheel, handstand, back handspring; the originals are not "
            "in the repository."))

# 제출은 본문 4장만: 표지와 마지막 장 삭제
for s in (s_title, s_end):
    sid = next(x for x in prs.slides._sldIdLst if int(x.get("id")) == s.slide_id)
    prs.part.drop_rel(sid.rId)
    prs.slides._sldIdLst.remove(sid)
prs.save(OUT)
print("saved", OUT)
