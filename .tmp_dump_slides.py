# -*- coding: utf-8 -*-
import io
import sys
from pptx import Presentation
from pptx.util import Pt

path = r'D:\XMU\ai challenge\AutoLab_项目汇报.pptx'
prs = Presentation(path)

out = io.StringIO()
for idx in (10, 11):  # slides 11 and 12 (0-based)
    slide = prs.slides[idx]
    out.write(f'===== SLIDE {idx + 1} =====\n')
    for si, shape in enumerate(slide.shapes):
        out.write(f'-- shape[{si}] name={shape.shape_type} pos=({shape.left},{shape.top}) size=({shape.width},{shape.height})\n')
        if not shape.has_text_frame:
            continue
        for pi, para in enumerate(shape.text_frame.paragraphs):
            runs = [(ri, r.text, r.font.size.pt if r.font.size else None, r.font.bold, r.font.name) for ri, r in enumerate(para.runs)]
            out.write(f'   p[{pi}] align={para.alignment} text={para.text!r}\n')
            for r in runs:
                out.write(f'       run[{r[0]}] {r[1]!r} size={r[2]} bold={r[3]} font={r[4]}\n')

io.open(r'D:\XMU\ai challenge\.tmp_slide_dump.txt', 'w', encoding='utf-8').write(out.getvalue())
print('ok')