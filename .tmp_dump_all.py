# -*- coding: utf-8 -*-
import io
from pptx import Presentation

path = r'D:\XMU\ai challenge\AutoLab_项目汇报.pptx'
prs = Presentation(path)
out = io.StringIO()
for idx, slide in enumerate(prs.slides, start=1):
    out.write(f'\n===== SLIDE {idx} =====\n')
    for si, shape in enumerate(slide.shapes):
        if not shape.has_text_frame:
            continue
        txt = shape.text_frame.text.strip()
        if txt:
            out.write(f'[{si}] {txt}\n')
io.open(r'D:\XMU\ai challenge\.tmp_all_slides.txt', 'w', encoding='utf-8').write(out.getvalue())
print('ok')