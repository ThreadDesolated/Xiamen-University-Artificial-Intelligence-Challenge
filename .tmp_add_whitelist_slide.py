"""给 AutoLab 汇报 PPT 插入「白名单」页（算子 8 个 + 模型 5 个）。"""

import copy
import shutil
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

PPTX = Path(r"D:\XMU\ai challenge\AutoLab_项目汇报.pptx")

DARK = "16211F"
BODY = "3D4A46"
MUTED = "6B7974"
GREEN_D = "0A5648"
GREEN = "0E6E5E"
ORANGE = "B8742A"
BORDER = "DED8C9"
WHITE = "FFFFFF"
SERIF = "Noto Serif SC"
SANS = "Microsoft YaHei UI"


def set_run(run, text, size, bold, color, font):
    run.text = text
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.color.rgb = RGBColor.from_string(color)
    f.name = font
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        rpr.append(ea)
    ea.set("typeface", font)


def add_rect(slide, x, y, w, h, fill, line=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(x), Emu(y), Emu(w), Emu(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = RGBColor.from_string(fill)
    if line:
        sh.line.color.rgb = RGBColor.from_string(line)
        sh.line.width = Pt(0.75)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def add_text(slide, x, y, w, h, paras, *, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=None, space_after=None):
    tb = slide.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    tf.auto_size = None
    for i, runs in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if line_spacing is not None:
            p.line_spacing = line_spacing
        if space_after is not None:
            p.space_after = space_after
        for (text, size, bold, color, font) in runs:
            set_run(p.add_run(), text, size, bold, color, font)
    return tb


def main():
    prs = Presentation(str(PPTX))

    # 备份
    backup = Path(tempfile.gettempdir()) / "AutoLab_项目汇报_backup.pptx"
    shutil.copy2(PPTX, backup)
    print("backup:", backup)

    blank = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank)

    # ---- 页眉（与其它页一致的样式）----
    add_rect(slide, 548640, 457200, 82296, 146304, ORANGE)
    add_text(slide, 731520, 402336, 5486400, 219456,
             [[("03  /  关键设计", 10.19, True, ORANGE, SANS)]])
    add_text(slide, 548640, 676656, 8138160, 502920,
             [[("白名单限定系统能做的每一步", 26.0, True, DARK, SERIF)]],
             line_spacing=Pt(33))
    add_text(slide, 8412480, 4901184, 365760, 182880,
             [[("09", 9.0, False, MUTED, SANS)]], align=PP_ALIGN.RIGHT)

    # ---- 左卡：算子白名单 ----
    add_rect(slide, 548640, 1371600, 3886200, 2926080, WHITE, BORDER)
    add_rect(slide, 548640, 1371600, 45720, 2926080, GREEN)
    add_text(slide, 777240, 1499616, 3429000, 237744,
             [[("算子白名单  ·  8 个", 10.19, True, GREEN_D, SANS)]])

    ops = [
        ("impute_mean", "用训练集均值填数值列缺失"),
        ("impute_median", "用训练集中位数填数值列缺失"),
        ("impute_zero", "用 0 填充缺失值"),
        ("drop_missing_rows", "删掉含缺失值的训练行"),
        ("scale_standard", "标准化，只用训练集统计量"),
        ("onehot", "类别列独热编码，未知类别全 0"),
        ("variance_filter", "删方差过低的数值列"),
        ("log1p", "对非负列做 log1p 变换"),
    ]
    paras = [
        [(name, 8.7, True, DARK, SANS), ("　" + desc, 8.7, False, BODY, SANS)]
        for name, desc in ops
    ]
    add_text(slide, 777240, 1773936, 3429000, 1900000, paras, line_spacing=Pt(14.2))
    add_text(slide, 777240, 3260000, 3429000, 560000,
             [[("参数区间：onehot 单列最多 20 类（未知类别归入 __other__）；"
                "variance_filter 阈值 0–0.5。", 7.8, False, MUTED, SANS)]],
             line_spacing=Pt(12))

    # ---- 右卡：模型白名单 ----
    add_rect(slide, 4572000, 1371600, 3886200, 2926080, WHITE, BORDER)
    add_rect(slide, 4572000, 1371600, 45720, 2926080, ORANGE)
    add_text(slide, 4800600, 1499616, 3429000, 237744,
             [[("模型白名单  ·  5 个", 10.19, True, GREEN_D, SANS)]])

    models = [
        ("nearest_centroid", "最近质心，弱基线；故意选弱，给归因留改进空间", True),
        ("logistic_gd", "numpy 逻辑回归，支持 balanced 类别权重", True),
        ("linear_gd", "numpy 线性回归，用于回归任务", True),
        ("random_forest", "sklearn 随机森林，线性欠拟合时升级容量", True),
        ("random_forest_regressor", "随机森林回归，回归任务升级容量", True),
    ]
    mparas = []
    for name, desc, _ in models:
        mparas.append([(name, 8.7, True, DARK, SANS), ("　" + desc, 8.7, False, BODY, SANS)])
    add_text(slide, 4800600, 1773936, 3429000, 1700000, mparas, line_spacing=Pt(14.2))
    add_text(slide, 4800600, 3180000, 3429000, 620000,
             [[("随机森林：树数 50–500、深度 2–20、叶子 1–20；"
                "逻辑回归：lr、epochs、l2、class_weight。", 7.8, False, MUTED, SANS)]],
             line_spacing=Pt(12))

    # ---- 底部说明 ----
    add_text(slide, 548640, 4462272, 8046720, 311000,
             [[("方案只能引用白名单里的算子与模型，参数必须落在区间内；一个方案最多 8 个算子、"
                "不超过 20000 字节，越界由 validate_plan 拒绝并回退模板方案。",
                9.6, False, MUTED, SANS)]])

    # 演讲备注（新页的备注占位可能为空，先从已有页克隆一个备注占位）
    notes = slide.notes_slide
    if notes.notes_text_frame is None:
        template = prs.slides[0].notes_slide
        candidates = [sp for sp in template.shapes if sp.has_text_frame and sp.text_frame.text.strip()]
        src_sp = candidates[0] if candidates else next(sp for sp in template.shapes if sp.has_text_frame)
        el = copy.deepcopy(src_sp._element)
        el.find(".//" + qn("p:cNvPr")).set("id", "9001")
        notes.shapes._spTree.append(el)
    notes.notes_text_frame.text = (
        "系统的动作空间是白名单：8 个算子，5 个模型。算子覆盖缺失值处理、标准化、独热编码、"
        "方差过滤和 log1p。模型包括最近质心基线、numpy 逻辑回归、线性回归，以及 sklearn 随机森林"
        "和随机森林回归。参数都有区间，比如随机森林树数 50 到 500、深度 2 到 20；一个方案最多 8 个"
        "算子，越界由 validate_plan 拒绝并回退模板。所以模型能改什么、改到什么程度，都是被限定的。"
    )

    # ---- 把新页移到第 10 页（「关键设计」之后）----
    sld_ids = prs.slides._sldIdLst
    ids = list(sld_ids)
    new_id = ids[-1]
    sld_ids.remove(new_id)
    sld_ids.insert(9, new_id)

    # ---- 页码重排（页码 = 页面序号）----
    for idx, s in enumerate(prs.slides, start=1):
        for sh in s.shapes:
            if not sh.has_text_frame:
                continue
            if abs(sh.left - 8412480) < 20000 and abs(sh.top - 4901184) < 20000:
                txt = sh.text_frame.text.strip()
                if len(txt) == 2 and txt.isdigit():
                    sh.text_frame.paragraphs[0].runs[0].text = f"{idx:02d}"

    # ---- 修掉「边界」页里过时的备注（正文已改成“已完成大模型自主规划”）----
    for s in prs.slides:
        title = ""
        for sh in s.shapes:
            if sh.has_text_frame and sh.top < 900000 and sh.left < 1000000:
                title += sh.text_frame.text
        if "没做完" in title:
            s.notes_slide.notes_text_frame.text = (
                "规划已经接上大模型：默认由大模型给方案和归因，模型不可用时回退模板加规则库，"
                "每次调用失败都写进 trace。迁移只验证了同类型任务，跨任务类型没有证据；"
                "目标解析只认阈值、预算、轮数，其他表达还没覆盖。语音输入依赖浏览器 Web Speech API，"
                "其他浏览器还没验收；部署是本地单机，没有账号和权限。核心流程跑通了，"
                "外围能力按实际验收情况标注，我们不写“全部完成”。"
            )
            print("updated notes on slide:", title)

    prs.save(str(PPTX))
    print("saved, slides:", len(prs.slides))


if __name__ == "__main__":
    main()
