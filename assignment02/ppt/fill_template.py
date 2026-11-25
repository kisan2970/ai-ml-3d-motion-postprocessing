"""Fill the course template (Assignment_3D_motiondata.pptx) with the results. The template itself is not touched.
python ppt/fill_template.py   ->  ppt/Assignment02_3D_motion_최재석.pptx
Numbers are read from results/*.json so the slides always match the code output.
"""
import json
import os

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "figures")
SRC = os.path.join(HERE, "template_src.pptx")
OUT = os.path.join(HERE, "Assignment02_3D_motion_최재석.pptx")

M = json.load(open(os.path.join(ROOT, "results", "metrics.json"), encoding="utf-8"))
P = json.load(open(os.path.join(ROOT, "results", "problems.json"), encoding="utf-8"))
A = json.load(open(os.path.join(ROOT, "results", "ablation.json"), encoding="utf-8"))
JR, DN = M["mixkit_725"], M["dance_reel"]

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

# ============================================================== title
text(s_title, 0.74, 4.45, 6, 0.4, ["최재석"], size=18, color=WHITE, name="author")

# ============================================================== slide 2: acquisition + problems
clear_body(s2, "Data Acquisition & Problem Identification")
LX, LW = 0.5, 4.5
heading(s2, LX, 1.38, LW, "01", "Data Acquisition")
picture(s2, os.path.join(HERE, "thumb_mixkit_725.jpg"), LX, 1.8, h=1.45, name="thumb_jump")
picture(s2, os.path.join(HERE, "thumb_dance_reel.jpg"), LX + 1.75, 1.8, h=1.45, name="thumb_dance")
text(s2, LX, 3.3, 1.65, 0.4, [[("Jump rope", {"bold": True})], f"{JR['frames_video']} f · 24 fps"], size=9.5, space=0)
text(s2, LX + 1.75, 3.3, 1.65, 0.4, [[("Contemporary dance", {"bold": True})], f"{DN['frames_video']} f · 24 fps"], size=9.5, space=0)
text(s2, LX + 3.15, 1.8, 1.35, 1.9, [
    [("BlazePose", {"bold": True, "color": BLUE})],
    "model_complexity 2",
    "world 33×3 (m)",
    [("+ 이미지 좌표", {"color": BLUE})],
    [("+ visibility", {"color": BLUE})],
    [("+ 검출 실패 프레임", {"color": BLUE})],
], size=9.5, space=1)
text(s2, LX, 3.85, LW, 0.5, ["참고 코드(p1_create_raw_keypoints.py)와 같은 설정으로 추출하고, 참고 코드가 버리는 "
                             "정보(파랑)도 함께 저장했다 → s1_extract.py"], size=10, color=MUTED)

heading(s2, LX, 4.5, LW, "02", "Problems found")
lo = P["raw_lowest_joint_cm"]
probs = [
    ("① 바닥 기준 없음 (a)", f"골반이 원점 → 몸이 바닥 아래 {min(lo.values()):.0f}~{max(lo.values()):.0f} cm"),
    ("② 점프가 사라짐 (b)", f"영상 골반 진폭 {P['jr_hip_range_video_cm']:.0f} cm ↔ raw {P['jr_hip_range_raw_cm']:.1f} cm"),
    ("③ 시간축 결함 (c)", f"검출 실패 {len(P['dn_missing'])}프레임(참고 로더는 삭제), 튐 {DN['raw']['glitch frames (>10cm pop)']}프레임"),
    ("④ 뼈 길이 변동 (d)", f"길이 CV 댄스 {P['bone_cv_raw']['dance_reel']:.1f} %, 줄넘기 {P['bone_cv_raw']['mixkit_725']:.1f} %"),
]
y = 4.9
for t, d in probs:
    text(s2, LX, y, LW + 0.2, 0.5, [[(t + "  ", {"bold": True, "color": RED}), (d, {})]], size=10, space=0)
    y += 0.5

picture(s2, os.path.join(FIG, "fig2_problems.png"), 5.25, 1.4, w=7.6, name="fig_problems")
box(s2, 5.25, 6.28, 7.6, 0.75, fill=TINT, name="takeaway")
text(s2, 5.45, 6.36, 7.25, 0.6, [
    [("정리  ", {"bold": True, "color": BLUE}),
     ("raw 데이터는 '어디가 바닥인지' 모르고(①②) 시간·형태가 흔들린다(③④). 수업 방법은 ①만 다루므로 "
      "②~④를 위한 추가 후처리를 설계했다.", {})]], size=10.5, anchor=MSO_ANCHOR.MIDDLE)
notes(s2, "줄넘기는 점프가, 댄스는 무릎 꿇기·빠른 회전이 있어서 수업 후처리의 가정(발 = 바닥, 매 프레임)을 시험하기 좋은 영상으로 골랐다.")

# ============================================================== slide 3: post-processing
clear_body(s3, "Post-Processing")
heading(s3, 0.5, 1.38, 4.6, "01", "Provided method")
box(s3, 0.5, 1.78, 4.55, 1.95, fill=TINT2, name="provided_box")
text(s3, 0.68, 1.88, 4.25, 0.9, [
    [("p1_2_post_processing.py", {"bold": True, "color": ORANGE})],
    [("foot_y = min(y[31], y[32])   ", {"font": "Consolas", "size": 9.5}), ("# 매 프레임 발끝", {"color": MUTED, "size": 9})],
    [("y = y - foot_y", {"font": "Consolas", "size": 9.5})],
    [("y = max(y, 0)                ", {"font": "Consolas", "size": 9.5}), ("# 바닥 아래는 0으로", {"color": MUTED, "size": 9})],
], size=10, space=1)
text(s3, 0.68, 2.86, 4.25, 0.95, [
    [("효과  ", {"bold": True}), (f"바닥 아래 프레임 100 % → 0 %", {})],
    [("한계  ", {"bold": True, "color": RED}),
     ("점프도 바닥에 붙임 · 발끝만 기준이라 뒤꿈치가 눌림 · 발끝 노이즈가 몸 전체 상하 떨림이 됨 · ③④는 그대로", {})],
], size=10, space=2)

heading(s3, 5.4, 1.38, 7.4, "02", "Ours (bonus): 5-step pipeline")
steps = [
    ("① Gap fill", "빈 5프레임을\ncubic spline\n보간"),
    ("② Despike", "중앙값에서\n4·MAD 넘게 튀면\n지우고 보간"),
    ("③ Bone length", "길이 = 중앙값\n방향은 유지\n(골반부터 FK)"),
    ("④ Smoothing", "Butterworth 4 Hz\n앞뒤 양방향\n(지연 0)"),
    ("⑤ Ground", "영상에서 잰\n지면 이격으로\n높이 배치"),
]
x, w_, gap = 5.4, 1.33, 0.2
for i, (t, d) in enumerate(steps):
    b = box(s3, x, 1.78, w_, 1.2, fill=BLUE if i == 4 else TINT, name=f"step{i + 1}")
    text(s3, x + 0.08, 1.85, w_ - 0.16, 1.15, [[(t, {"bold": True, "color": WHITE if i == 4 else BLUE, "size": 10.5})],
                                               [(d, {"color": WHITE if i == 4 else TEXT, "size": 9})]], space=2)
    if i < 4:
        c = s3.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x + w_ + 0.02), Inches(2.4), Inches(x + w_ + gap - 0.02), Inches(2.4))
        c.line.color.rgb = MUTED
        c.line.width = Pt(1.25)
        c.line._get_or_add_ln().append(c.line._get_or_add_ln().makeelement(qn("a:tailEnd"), {"type": "triangle"}))
    x += w_ + gap
text(s3, 5.4, 3.13, 7.45, 0.75, [
    [("⑤ 핵심  ", {"bold": True, "color": BLUE}),
     ("수업 방법처럼 최저 관절을 기준으로 하되, 0에 붙이지 않고 영상에서 측정한 '최저 관절이 바닥에서 떠 있는 높이'에 둔다. "
      "px→m 환산은 몸통 길이, 바닥선은 2초 이동 95 백분위로 추정. 발이 안 보이면(visibility < 0.5) 0으로 대체. clamp 없음.", {})]],
     size=9.5, space=0)

picture(s3, os.path.join(FIG, "fig3_smoothing.png"), 0.5, 4.05, w=7.75, name="fig_smoothing")
heading(s3, 8.5, 4.05, 4.3, "03", "Why these choices")
dn_abl = {r["stage"]: r for r in A["dance_reel"]}
text(s3, 8.5, 4.47, 4.35, 2.8, [
    [("필터 ", {"bold": True}),
     ("같은 변형량에서 Butterworth가 jitter가 가장 낮다. One-Euro는 실시간용이라 1프레임 늦고, 같은 jitter에 변형이 약 2배 (a).", {})],
    [("4 Hz ", {"bold": True}),
     (f"jitter {A and dn_abl['+ despike']['jitter']:.0f} → {dn_abl['+ smooth']['jitter']:.1f} m/s², "
      "사람 동작 대역(< 6 Hz)은 남긴다.", {})],
    [("순서 ", {"bold": True}),
     (f"뼈 고정을 스무딩 뒤에 하면 짧게 찌그러진 뼈의 방향 노이즈가 커진다: 튐 {dn_abl['+ smooth']['glitch']} → "
      f"{dn_abl['(re-fix bones)']['glitch']}프레임 (b). 그래서 고정 → 스무딩 순서.", {})],
    [("튐 제거 ", {"bold": True}),
     (f"줄넘기 {JR['spike_values_replaced']}개, 댄스 {DN['spike_values_replaced']}개 좌표값을 교체.", {})],
], size=10, space=5)
notes(s3, "모든 단계는 motionlib.py, 실행은 s3_postprocess.py. 수업 방법은 참고 코드의 create_height_corrected_target()과 동일한 6줄을 그대로 사용.")

# ============================================================== slide 4: quantitative results
clear_body(s4, "Results & Evaluation")
picture(s4, os.path.join(FIG, "fig4_results.png"), 0.45, 1.38, w=7.35, name="fig_results")

rows = [
    ("Missing frames", "missing frames", f0),
    ("Glitch frames (>10 cm pop)", "glitch frames (>10cm pop)", f0),
    ("Jitter |acc| (m/s²)", "jitter all joints (m/s^2)", f1),
    ("Bone length CV (%)", "bone length CV (%)", f1),
    ("Frames below floor (%)", "below floor >2cm (% frames)", f0),
    ("Values clamped to 0", "clamped joint values", f0),
    ("Hip height range (cm)", "hip height range (cm)", f0),
    ("Airborne frames (%)", "airborne frames (lowest >3cm, %)", f0),
]
TX, TY, TW = 8.0, 1.4, 4.85
tbl = s4.shapes.add_table(len(rows) + 2, 7, Inches(TX), Inches(TY), Inches(TW), Inches(0.3 * (len(rows) + 2))).table
widths = [1.73] + [0.52] * 6
for i, wd in enumerate(widths):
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
cell(0, 0, "", fill=WHITE)
tbl.cell(0, 1).merge(tbl.cell(0, 3))
tbl.cell(0, 4).merge(tbl.cell(0, 6))
cell(0, 1, "Jump rope", bold=True, color=WHITE, fill=BLUE)
cell(0, 4, "Dance", bold=True, color=WHITE, fill=BLUE)
cell(1, 0, "metric", bold=True, color=MUTED, align=PP_ALIGN.LEFT)
for c, (lab, col) in enumerate([("raw", MUTED), ("prov.", ORANGE), ("ours", BLUE)] * 2, start=1):
    cell(1, c, lab, bold=True, color=col, fill=TINT)
for r, (lab, key, fmt) in enumerate(rows, start=2):
    cell(r, 0, lab, align=PP_ALIGN.LEFT, size=8.5)
    for v, vid in enumerate((JR, DN)):
        for k, s in enumerate(("raw", "provided", "ours")):
            val = vid[s][key]
            cell(r, 1 + 3 * v + k, fmt(val), bold=(s == "ours"), color=BLUE if s == "ours" else TEXT,
                 fill=WHITE if r % 2 else RGBColor(0xF7, 0xF7, 0xF7))
text(s4, TX, TY + 0.3 * (len(rows) + 2) + 0.06, TW, 0.3,
     [f"영상에서 잰 줄넘기 골반 진폭 {P['jr_hip_range_video_cm']:.0f} cm · jitter = 관절 가속도 평균 · "
      "Glitch = 앞뒤 프레임 직선에서 10 cm 이상 벗어난 프레임"], size=8, color=MUTED)

heading(s4, 0.5, 5.58, 7.3, "", "Analysis")
text(s4, 0.5, 5.95, 7.3, 1.4, [
    [("수업 방법  ", {"bold": True, "color": ORANGE}),
     (f"바닥 관통은 100 % → 0 %로 해결. 하지만 매 프레임 발을 0에 붙여 줄넘기의 공중 구간이 0 %가 되고(a), "
      f"발끝 노이즈가 몸 전체로 퍼져 jitter가 오히려 늘었다({JR['raw']['jitter all joints (m/s^2)']:.1f} → "
      f"{JR['provided']['jitter all joints (m/s^2)']:.1f}). 댄스는 {DN['provided']['clamped joint values']}개 값이 0으로 눌렸다(c).", {})],
    [("우리 방법  ", {"bold": True, "color": BLUE}),
     (f"관통 0 %를 유지하면서 점프 높이(골반 진폭 {JR['ours']['hip height range (cm)']:.0f} cm, 영상 "
      f"{P['jr_hip_range_video_cm']:.0f} cm)를 되살렸고, 튐·jitter·뼈 길이 변동을 크게 줄였다(표).", {})],
], size=11, space=6)
text(s4, 8.0, 5.0, 4.85, 2.2, [
    [("읽는 법", {"bold": True, "color": BLUE})],
    "raw의 '바닥 아래 100 %'는 골반 원점 좌표 때문 (②번 슬라이드 a).",
    f"댄스 공중 {DN['ours']['airborne frames (lowest >3cm, %)']:.0f} %는 회전·도약 구간. 발이 치마에 가린 프레임은 "
    "측정 대신 0을 쓰기 때문에 줄넘기보다 낮다.",
    f"뼈 CV가 0이 아닌 이유: 고정 후 스무딩 (③번 슬라이드 b).",
], size=9.5, space=3)
notes(s4, "수치는 results/metrics.json에서 읽어 자동으로 채웠다. s4_compare.py가 그림, s3_postprocess.py가 표를 만든다.")

# ============================================================== slide 5: visualization + conclusion
clear_body(s5, "Results & Evaluation: Visualization")
picture(s5, os.path.join(FIG, "fig5_keyframes.png"), 0.4, 1.4, h=5.75, name="fig_keyframes")
VX = 6.95
heading(s5, VX, 1.38, 5.9, "", "Bonus: better visualization")
picture(s5, os.path.join(FIG, "viser_mixkit_725_65_crop.png"), VX, 1.78, w=3.3, name="viser_shot")
text(s5, VX + 3.45, 1.8, 2.45, 1.9, [
    [("viser 비교 뷰어", {"bold": True, "color": BLUE})],
    "s6_viser_compare.py",
    "3가지를 한 바닥에 나란히 재생",
    [("접지 = 초록", {"color": RGBColor(0x2E, 0x8B, 0x57)}), (" · ", {}), ("관통 = 빨강", {"color": RED})],
    "프레임·속도 슬라이더, 영상 선택,",
    "스크린샷 저장 버튼",
], size=9.5, space=2)
text(s5, VX, 3.85, 5.9, 0.75, [
    [("왼쪽 그림  ", {"bold": True}), ("영상 | raw | 수업 | 우리 방법을 같은 프레임에서 비교 (바닥 그림자, 초록 = 접지). "
                                    "공중 최고점에서 수업 방법은 0 cm, 우리 방법은 영상처럼 +14 cm.", {})],
    [("+ ", {"bold": True}), ("compare_*.gif (영상과 3D 동기 재생), Unity용 CSV(참고 코드와 같은 형식)도 두 방법 모두 출력.", {})],
], size=9.5, space=3)
text(s5, VX, 4.5, 5.9, 0.25, [[("Code  ", {"bold": True, "color": BLUE}),
                                ("github.com/kisan2970/ai-ml-3d-motion-postprocessing", {})]], size=9.5, name="repo_link")
box(s5, VX, 4.85, 5.9, 2.35, fill=TINT, name="conclusion_box")
text(s5, VX + 0.2, 4.95, 5.5, 2.2, [
    [("결론", {"bold": True, "color": BLUE, "size": 12})],
    "수업 방법은 '발 = 바닥'을 매 프레임 강제해서 바닥 관통을 없애는 대신 점프와 발 모양을 지운다. "
    "영상에서 직접 잰 지면 이격으로 높이를 정하면 관통 0 %를 유지하면서 점프가 살아난다.",
    [("한계", {"bold": True, "color": RED, "size": 11})],
    "• 수평 이동(x, z)은 아직 복원하지 않음 (골반 원점 그대로)",
    "• 카메라가 고정이고 발이 보여야 측정 가능 (안 보이면 0으로 대체)",
    "• 원근 때문에 앞뒤로 움직이면 이격 측정에 오차",
], size=9.5, space=2)
notes(s5, "GIF는 figures/compare_mixkit_725.gif, figures/compare_dance_reel.gif. viser는 python s6_viser_compare.py mixkit_725.")

prs.save(OUT)
print("saved", OUT)
