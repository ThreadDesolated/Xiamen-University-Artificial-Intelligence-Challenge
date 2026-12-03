# -*- coding: utf-8 -*-
import io
from pptx import Presentation

path = r'D:\XMU\ai challenge\AutoLab_项目汇报.pptx'
prs = Presentation(path)
out = io.StringIO()

def color_of(run):
    try:
        c = run.font.color
        if c and c.type is not None:
            try:
                return str(c.rgb)
            except Exception:
                return f'theme:{c.theme_color}'
    except Exception as exc:
        return f'err:{exc}'
    return None

for idx in (10, 11):
    slide = prs.slides[idx]
    out.write(f'===== SLIDE {idx + 1} =====\n')
    for si, shape in enumerate(slide.shapes):
        if not shape.has_text_frame:
            continue
        for pi, para in enumerate(shape.text_frame.paragraphs):
            for ri, run in enumerate(para.runs):
                if run.text.strip():
                    out.write(f'shape[{si}] p{pi} r{ri} color={color_of(run)} size={run.font.size.pt if run.font.size else None} text={run.text!r}\n')

io.open(r'D:\XMU\ai challenge\.tmp_color_dump.txt', 'w', encoding='utf-8').write(out.getvalue())
print('ok')