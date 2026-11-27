"""Fill the course template (Assignment_3D_motiondata.pptx) with the results. The template itself is not touched.
python ppt/fill_template.py   ->  ppt/Assignment02_3D_motion_최재석.pptx
Numbers are read from results/*.json so the slides always match the code output.
The course template is not redistributed: copy it to ppt/template_src.pptx (or set TEMPLATE=path).
"""
import json
import os

import cv2
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
SRC = os.environ.get("TEMPLATE", os.path.join(HERE, "template_src.pptx"))
OUT = os.path.join(HERE, "Assignment02_3D_motion_최재석.pptx")
VID = os.path.join(os.path.dirname(ROOT), "data", "raw_videos")

M = json.load(open(os.path.join(ROOT, "results", "metrics.json"), encoding="utf-8"))
P = json.load(open(os.path.join(ROOT, "results", "problems.json"), encoding="utf-8"))
T = json.load(open(os.path.join(ROOT, "results", "tuning.json"), encoding="utf-8"))
CW, BF = M["acro_cartwheel"], M["acro_backflip"]
JR = M.get("mixkit_725")
CH = T["chosen"]
AB = {k: v["mean"] for k, v in T["ablation"].items()}


def thumb(name, frac):
    """Square still of the rendered video for the slide (videos are not stored in the repo)."""
    out = os.path.join(HERE, f"thumb_{name}.jpg")
    cap = cv2.VideoCapture(os.path.join(VID, f"{name}.mp4"))
    if cap.isOpened():
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ok, im = cap.read()
        if ok:
            h, w = im.shape[:2]
            cv2.imwrite(out, im[:, (w - h) // 2:(w + h) // 2], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return out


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


def text(slide, x, y, w, h, paras, size=11, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         name=None, space=3, font=None):
    """paras: list of str or list of [(text, opts)] runs. One list item = one paragraph."""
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
        for t, o in runs:
            r = para.add_run()
            r.text = t
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", bold)
            r.font.color.rgb = o.get("color", color)
            if o.get("font", font):
                r.font.name = o.get("font", font)
    return tb


def heading(slide, x, y, w, num, title, color=BLUE):
    runs = ([(f"{num}  ", {"color": TEAL})] if num else []) + [(title, {"color": color})]
    text(slide, x, y, w, 0.3, [runs], size=15, bold=True, name=f"heading_{num or title}")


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


def picture(slide, path, x, y, w=None, h=None, name=None):
    pic = slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)
    if name:
        pic.name = name
    return pic


def delete_shape(shape):
    shape._element.getparent().remove(shape._element)


def clear_body(slide, title):
    for sh in list(slide.shapes):
        if sh.has_text_frame and sh.name in ("TextBox 33", "TextBox 2", "TextBox 3"):
            delete_shape(sh)
        elif sh.has_text_frame and sh.name == "TextBox 6":
            sh.text_frame.paragraphs[0].runs[0].text = title
            for r in sh.text_frame.paragraphs[0].runs[1:]:
                r.text = ""


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


f1 = lambda v: f"{v:.1f}"
f0 = lambda v: f"{v:.1f}" if 0 < v < 1 else f"{v:.0f}"   # keep small non-zero values visible (e.g. 0.4 %)

prs = Presentation(SRC)
s_title, s2, s3, s4, s5, s_end = prs.slides
g = lambda v, s, k: M[v]["gt"][s][k]
HIP, HIPU, LOW, POSE, BONE, ACC, BELOW = (
    "hip height error (cm)", "hip height error, upside-down (cm)", "lowest joint height error (cm)",
    "pose error MPJPE (cm)", "bone length error (cm)", "acceleration error (m/s^2)", "below floor >2cm (% frames)")

# ============================================================== title
text(s_title, 0.74, 4.45, 6, 0.4, ["최재석"], size=18, color=WHITE, name="author")

# ============================================================== slide 2: acquisition + problems
clear_body(s2, "Data Acquisition & Problem Identification")
LX, LW = 0.5, 4.5
heading(s2, LX, 1.38, LW, "01", "Data Acquisition")
text(s2, LX, 1.75, LW, 0.45, [[("기말 주제(곡예 동작 인식)의 학습 영상", {"bold": True}),
                              (" = 모션캡처(CMU)를 Blender로 렌더링 → 프레임마다 정답 3D가 있다", {})]],
     size=9.5, space=0)
picture(s2, thumb("acro_cartwheel", 0.56), LX, 2.25, h=1.25, name="thumb_cartwheel")
picture(s2, thumb("acro_backflip", 0.64), LX + 1.35, 2.25, h=1.25, name="thumb_backflip")
text(s2, LX, 3.53, 1.3, 0.4, [[("Cartwheel", {"bold": True})], f"{CW['frames_video']} f · 24 fps"], size=9, space=0)
text(s2, LX + 1.35, 3.53, 1.3, 0.4, [[("Back flip", {"bold": True})], f"{BF['frames_video']} f · 24 fps"], size=9, space=0)
text(s2, LX + 2.8, 2.25, 1.75, 1.7, [
    [("BlazePose", {"bold": True, "color": BLUE})],
    "참고 코드와 같은 설정",
    [("+ 이미지 좌표·visibility", {"color": BLUE})],
    [("+ 검출 실패 프레임 유지", {"color": BLUE})],
    [("+ 180° 재검출", {"color": BLUE})],
    [("+ 프레임별 정답 관절", {"color": BLUE})],
], size=9, space=1)
text(s2, LX, 4.0, LW, 0.45, [f"파라미터는 다른 클립 {len(T['dev'])}개(다른 피험자·동작·마네킹 색 = DEV)에서만 고르고, "
                             "위 두 영상은 평가에만 썼다 → render/, s1_extract.py"], size=9, color=MUTED, space=0)

heading(s2, LX, 4.55, LW, "02", "Problems found")
pe = P["cartwheel_pose_err_cm"]
lo = P["raw_lowest_joint_cm"]
probs = [
    ("① 바닥 기준 없음 (c)", f"골반이 원점 → 몸이 바닥 아래 {min(lo.values()):.0f}~{max(lo.values()):.0f} cm. 백플립 실제 "
                         f"골반 변화 {P['backflip_true_hip_range_cm']:.0f} cm ↔ raw {P['backflip_raw_hip_range_cm']:.1f} cm"),
    ("② 뒤집히면 자세 붕괴 (a, b)", f"자세 오차: 바로 선 {pe['upright']:.0f} cm → 뒤집힘 {pe['upside_down']:.0f} cm"),
    ("③ 검출 실패 (b)", f"옆돌기 {CW['missing']}, 백플립 {BF['missing']}프레임, 주로 뒤집힌 순간. 참고 로더는 이 프레임을 삭제"),
    ("④ 뼈 길이 변동 (d)", f"길이 CV {P['bone_cv_raw']['acro_cartwheel']:.0f} %, 팔·정강이가 실제보다 짧다"),
]
y = 4.93
for t, d in probs:
    text(s2, LX, y, LW + 0.25, 0.5, [[(t + "  ", {"bold": True, "color": RED}), (d, {})]], size=9.5, space=0)
    y += 0.5

picture(s2, os.path.join(FIG, "fig2_problems.png"), 5.3, 1.38, w=7.55, name="fig_problems")
box(s2, 5.3, 6.4, 7.55, 0.7, fill=TINT, name="takeaway")
text(s2, 5.5, 6.47, 7.2, 0.58, [
    [("정리  ", {"bold": True, "color": BLUE}),
     ("수업 방법은 '발 = 바닥'을 가정하는데, 곡예에서는 발이 위로 간다. ①은 오히려 나빠지고 ②~④는 그대로 "
      "남는다 → 뒤집힘에 강한 후처리를 설계했다.", {})]], size=10, anchor=MSO_ANCHOR.MIDDLE)
notes(s2, "기말 프로젝트는 '가상 캐릭터로 학습한 분류기가 실제 사람의 곡예를 알아보는가'. 학습 영상이 모션캡처 렌더링이라 "
          "정답 3D가 있어서, 후처리를 '보기 좋아졌다'가 아니라 '정답에 몇 cm 가까워졌다'로 평가할 수 있다.")

# ============================================================== slide 3: post-processing
clear_body(s3, "Post-Processing")
heading(s3, 0.5, 1.38, 4.6, "01", "Provided method")
box(s3, 0.5, 1.78, 4.55, 2.0, fill=TINT2, name="provided_box")
text(s3, 0.68, 1.88, 4.25, 0.9, [
    [("p1_2_post_processing.py", {"bold": True, "color": ORANGE})],
    [("foot_y = min(y[31], y[32])   ", {"font": "Consolas", "size": 9.5}), ("# 매 프레임 발끝", {"color": MUTED, "size": 9})],
    [("y = y - foot_y", {"font": "Consolas", "size": 9.5})],
    [("y = max(y, 0)                ", {"font": "Consolas", "size": 9.5}), ("# 바닥 아래는 0으로", {"color": MUTED, "size": 9})],
], size=10, space=1)
text(s3, 0.68, 2.86, 4.25, 0.95, [
    [("효과  ", {"bold": True}), ("바닥 아래 프레임 100 % → 0 %", {})],
    [("한계  ", {"bold": True, "color": RED}),
     ("뒤집히면 발이 가장 위 → 몸이 바닥 밑으로 내려가 clamp에 눌린다(골반 0 cm). 공중 구간도 0에 붙는다. ②~④는 그대로", {})],
], size=9.5, space=2)

heading(s3, 5.4, 1.38, 7.4, "02", "Ours (bonus): 6-step pipeline")
steps = [
    ("⓪ 180° pass", "놓친 프레임을\n뒤집어 재검출\n후 되돌림"),
    ("① Gap fill", "PCHIP 보간\n(넘침 없음,\n양끝 외삽 없음)"),
    ("② Despike", "중앙값에서\n4·MAD 넘으면\n지우고 보간"),
    ("③ Bone length", "길이 = 중앙값\n방향 유지\n(골반부터 FK)"),
    ("④ Smoothing", f"Butterworth\n{CH['cutoff']:g} Hz, 양방향\n(지연 0)"),
    ("⑤ Ground", "영상에서 잰\n최저 관절의\n지면 이격"),
]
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
text(s3, 5.4, 3.1, 7.45, 0.75, [
    [("⑤ 핵심  ", {"bold": True, "color": BLUE}),
     ("발이 아니라 '가장 낮은 관절'(손·머리 포함)을 기준으로 하고, 0에 붙이지 않고 영상에서 잰 이격 높이에 둔다. "
      "px→m는 몸통 길이, 바닥선은 2초 이동 95 백분위. clamp 없음 → 뒤집혀도, 공중에 떠도 성립한다.", {})]],
     size=9.5, space=0)

picture(s3, os.path.join(FIG, "fig3_tuning.png"), 0.45, 4.0, w=7.9, name="fig_tuning")
heading(s3, 8.55, 4.0, 4.3, "03", "Why these choices (DEV)")
band = max(T["band99"][n] for n in T["dev"])
abl = lambda k, mt: (AB[k][mt] / AB["all steps"][mt] - 1) * 100
text(s3, 8.55, 4.4, 4.35, 2.95, [
    [("차단 주파수  ", {"bold": True}),
     (f"자세 오차는 거의 그대로이고 가속도 오차는 낮출수록 계속 준다 → 숫자만으로는 못 고른다. 정답 스펙트럼에서 "
      f"실제 동작의 99 %가 {band:.1f} Hz 아래 → {CH['cutoff']:g} Hz (a).", {})],
    [("게이트  ", {"bold": True}),
     ("발 가림용 visibility 게이트는 곡예에서 실제 공중 구간까지 지운다 → 끔 (b). 치마로 발이 가려진 실제 댄스 영상에만 쓴다.",
      {})],
    [("단계별  ", {"bold": True}),
     (f"빼면 스무딩 → 가속도 오차 +{abl('- smoothing', ACC):.0f} %, 뼈 고정 → 길이 오차 +{abl('- bone fix', BONE):.0f} %, "
      f"180° → 뒤집힌 골반 오차 +{abl('- 180 deg pass', HIPU):.0f} % (c).", {})],
    [("대가  ", {"bold": True, "color": RED}),
     (f"대신 자세 오차는 뼈 고정 때문에 {AB['all steps'][POSE] - AB['- bone fix'][POSE]:.1f} cm, "
      f"180° 재검출 때문에 {AB['all steps'][POSE] - AB['- 180 deg pass'][POSE]:.1f} cm 늘었다. 길이·높이를 얻고 자세를 조금 내준 것.", {})],
], size=9, space=4)
notes(s3, "모든 단계는 motionlib.py, 파라미터 선택은 s3_tune.py(DEV 4클립), 실행은 s4_postprocess.py. "
          "수업 방법은 참고 코드의 create_height_corrected_target()과 같은 6줄을 그대로 쓴다.")

# ============================================================== slide 4: quantitative results
clear_body(s4, "Results & Evaluation")
picture(s4, os.path.join(FIG, "fig4_results.png"), 0.45, 1.4, w=7.4, name="fig_results")

rows = [
    ("Frames with a pose (%)", "frames used (%)", "{:.0f}"),
    ("Hip height error (cm)", HIP, "{:.1f}"),
    ("  … when upside-down", HIPU, "{:.1f}"),
    ("Lowest joint height err. (cm)", LOW, "{:.1f}"),
    ("Pose error MPJPE (cm)", POSE, "{:.1f}"),
    ("Bone length error (cm)", BONE, "{:.1f}"),
    ("Acceleration error (m/s²)", ACC, "{:.1f}"),
    ("Frames below floor (%)", BELOW, "{:.0f}"),
]
TX, TY, TW = 8.0, 1.4, 4.85
tbl = s4.shapes.add_table(len(rows) + 2, 7, Inches(TX), Inches(TY), Inches(TW), Inches(0.3 * (len(rows) + 2))).table
for i, wd in enumerate([1.73] + [0.52] * 6):
    tbl.columns[i].width = Inches(wd)


def cell(r, c, s, bold=False, color=TEXT, fill=None, size=9, align=PP_ALIGN.CENTER):
    ce = tbl.cell(r, c)
    ce.text = ""
    p = ce.text_frame.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = s
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    ce.margin_left = ce.margin_right = Inches(0.04)
    ce.margin_top = ce.margin_bottom = Inches(0.02)
    ce.vertical_anchor = MSO_ANCHOR.MIDDLE
    ce.fill.solid()
    ce.fill.fore_color.rgb = fill or WHITE


tbl.first_row = False
tbl.horz_banding = False
cell(0, 0, "vs ground truth", bold=True, color=MUTED, align=PP_ALIGN.LEFT, size=8.5)
tbl.cell(0, 1).merge(tbl.cell(0, 3))
tbl.cell(0, 4).merge(tbl.cell(0, 6))
cell(0, 1, "Cartwheel", bold=True, color=WHITE, fill=BLUE)
cell(0, 4, "Back flip", bold=True, color=WHITE, fill=BLUE)
cell(1, 0, "metric", bold=True, color=MUTED, align=PP_ALIGN.LEFT, size=8.5)
for c, (lab, col) in enumerate([("raw", MUTED), ("prov.", ORANGE), ("ours", BLUE)] * 2, start=1):
    cell(1, c, lab, bold=True, color=col, fill=TINT)
for r, (lab, key, fmt) in enumerate(rows, start=2):
    cell(r, 0, lab, align=PP_ALIGN.LEFT, size=8.5)
    for v, vid in enumerate(("acro_cartwheel", "acro_backflip")):
        vals = [g(vid, s, key) for s in ("raw", "provided", "ours")]
        best = fmt.format((max if key == "frames used (%)" else min)(vals))
        for k, val in enumerate(vals):
            cell(r, 1 + 3 * v + k, fmt.format(val), bold=fmt.format(val) == best, color=BLUE if k == 2 else TEXT,
                 fill=WHITE if r % 2 else RGBColor(0xF7, 0xF7, 0xF7))
text(s4, TX, TY + 0.3 * (len(rows) + 2) + 0.06, TW, 0.45,
     ["굵게 = 가장 좋은 값(프레임은 높을수록, 나머지는 낮을수록). 자세 오차는 골반 위치와 클립 전체 회전 1개만 맞춘 뒤 계산 "
      "(뒤집혀 나온 프레임은 그대로 오답). 가속도 오차 = 추정과 정답의 관절 가속도 차이 → 떨림·튐."],
     size=7.5, color=MUTED, space=0)

heading(s4, 0.5, 4.55, 7.3, "", "Analysis")
text(s4, 0.5, 4.92, 7.35, 2.4, [
    [("수업 방법  ", {"bold": True, "color": ORANGE}),
     (f"서 있을 때는 잘 맞지만 뒤집히면 발끝이 기준이 되어 골반이 바닥까지 내려간다(뒤집힌 구간 골반 오차 옆돌기 "
      f"{g('acro_cartwheel', 'provided', HIPU):.0f} cm, 백플립 {g('acro_backflip', 'provided', HIPU):.0f} cm). "
      "자세와 떨림은 그대로다.", {})],
    [("우리 방법  ", {"bold": True, "color": BLUE}),
     (f"뒤집힌 구간 골반 오차 {g('acro_cartwheel', 'provided', HIPU):.0f} → {g('acro_cartwheel', 'ours', HIPU):.0f} cm, "
      f"{g('acro_backflip', 'provided', HIPU):.0f} → {g('acro_backflip', 'ours', HIPU):.0f} cm. 가속도 오차 "
      f"{g('acro_cartwheel', 'raw', ACC):.0f} → {g('acro_cartwheel', 'ours', ACC):.0f} m/s². 모든 프레임에 자세가 있다.", {})],
    [("실패  ", {"bold": True, "color": RED}),
     (f"백플립 최고점은 늦고 낮다(b). MediaPipe가 놓친 프레임({', '.join(map(str, P['missing']['acro_backflip']))})이 "
      f"공중 구간에 몰려 있어 보간으로 채웠고, 이 동작은 DEV보다 "
      f"빠르다(99 % 대역 {T['band99']['acro_backflip']:.0f} Hz). 자세 오차는 "
      f"{g('acro_backflip', 'raw', POSE):.0f} → {g('acro_backflip', 'ours', POSE):.0f} cm로 오히려 늘었다. "
      "후처리는 MediaPipe가 틀린 자세를 고치지 못한다.", {})],
], size=9.5, space=4)
real = []
if JR and "jr_hip_range_video_cm" in P:
    real = [f"실제 영상 점검(정답 없음): 줄넘기 골반 진폭 영상 {P['jr_hip_range_video_cm']:.0f} cm ↔ 우리 "
            f"{JR['ours']['hip height range (cm)']:.0f} cm, 수업 방법 {JR['provided']['hip height range (cm)']:.0f} cm."]
text(s4, TX, 5.25, TW, 2.0, [
    [("읽는 법", {"bold": True, "color": BLUE})],
    "raw 골반 오차가 ~90 cm인 이유: 골반이 원점(높이 0)이라서.",
    f"서 있을 때 남는 ~8 cm 차이: MediaPipe 다리가 정답보다 짧아서(정강이 {P['shin_cm']['raw_median']:.0f} vs "
    f"{P['shin_cm']['true']:.0f} cm) 몸 전체가 낮게 놓인다.",
] + real, size=9, space=3)
notes(s4, "수치는 results/metrics.json에서 읽어 자동으로 채웠다. s5_compare.py가 그림, s4_postprocess.py가 표를 만든다.")

# ============================================================== slide 5: visualization + conclusion
clear_body(s5, "Results & Evaluation: Visualization")
picture(s5, os.path.join(FIG, "fig5_keyframes.png"), 0.4, 1.38, h=5.85, name="fig_keyframes")
VX = 6.0
heading(s5, VX, 1.38, 6.85, "", "Bonus: better visualization")
shot = os.path.join(FIG, "viser_acro_cartwheel_crop.png")
if os.path.exists(shot):
    picture(s5, shot, VX, 1.78, w=3.6, name="viser_shot")
text(s5, VX + 3.75, 1.8, 3.1, 1.9, [
    [("viser 비교 뷰어", {"bold": True, "color": BLUE})],
    "s7_viser_compare.py",
    "정답 · raw · 수업 · 우리 방법을 한 바닥에 나란히 재생",
    [("접지 = 초록", {"color": RGBColor(0x2E, 0x8B, 0x57)}), (" · ", {}), ("관통 = 빨강", {"color": RED})],
    "프레임·속도 슬라이더, 영상 선택, 스크린샷 버튼",
], size=9, space=2)
text(s5, VX, 3.85, 6.85, 0.75, [
    [("왼쪽 그림  ", {"bold": True}), ("같은 프레임을 영상 | 정답 | raw | 수업 | 우리 방법으로 비교 (정답은 카메라 방향으로 회전). "
                                    "옆돌기 뒤집힘: 수업 방법 골반이 실제보다 50 cm 낮다. 백플립: 우리 방법도 최고점을 놓친다.", {})],
    [("+ ", {"bold": True}), ("compare_*.gif(영상과 3D 동기 재생), Unity용 CSV(참고 코드와 같은 형식) 출력.", {})],
], size=9, space=3)
text(s5, VX, 4.6, 6.85, 0.25, [[("Code  ", {"bold": True, "color": BLUE}),
                                ("github.com/kisan2970/ai-ml-3d-motion-postprocessing", {})]], size=9.5, name="repo_link")
box(s5, VX, 4.95, 6.85, 2.3, fill=TINT, name="conclusion_box")
text(s5, VX + 0.2, 5.03, 6.5, 2.15, [
    [("결론", {"bold": True, "color": BLUE, "size": 12})],
    f"'발 = 바닥'은 곡예에서 깨지는 가정이다. 가장 낮은 관절과 영상에서 잰 이격으로 바닥을 정하고 놓친 프레임을 180° "
    f"재검출로 채우면, 뒤집힌 구간의 골반 높이 오차가 "
    f"{g('acro_cartwheel', 'provided', HIPU) / g('acro_cartwheel', 'ours', HIPU):.0f}배(옆돌기), "
    f"{g('acro_backflip', 'provided', HIPU) / g('acro_backflip', 'ours', HIPU):.0f}배(백플립) 줄고 모든 프레임에 자세가 생긴다.",
    [("한계 → 기말에서", {"bold": True, "color": RED, "size": 11})],
    f"• 뒤집힌 자세 자체가 MediaPipe 오류다(정답 대비 ~{pe['upside_down']:.0f} cm) → 분류기 입력에도 180° 재검출과 회전 정규화 필요",
    "• 빠른 공중 동작은 놓친 프레임이 길어서 보간에 한계가 있다 · 수평 이동(x, z)은 복원하지 않았다",
    "• 가상 영상으로 검증했다 → 실제 촬영 영상에서 다시 확인한다",
], size=9, space=2)
notes(s5, "GIF는 figures/compare_acro_cartwheel.gif, compare_acro_backflip.gif. viser는 python s7_viser_compare.py acro_cartwheel.")

prs.save(OUT)
print("saved", OUT)
