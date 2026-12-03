# -*- coding: utf-8 -*-
import io
from pptx import Presentation
from pptx.util import Emu

path = r'D:\XMU\ai challenge\AutoLab_项目汇报.pptx'
prs = Presentation(path)
out = io.StringIO()

for idx in (10, 11):
    slide = prs.slides[idx]
    out.write(f'===== SLIDE {idx + 1} =====\n')
    for si, shape in enumerate(slide.shapes):
        try:
            fill = shape.fill
            ftype = fill.type
            color = None
            if ftype is not None and ftype == 1:  # solid
                try:
                    color = fill.fore_color.rgb
                except Exception:
                    color = 'theme/index'
            line = None
            try:
                line = shape.line.color.rgb
            except Exception:
                pass
            if ftype is not None:
                out.write(f'  shape[{si}] type={shape.shape_type} filltype={ftype} fillcolor={color} line={line}\n')
        except Exception as exc:
            out.write(f'  shape[{si}] fill-err {exc}\n')

io.open(r'D:\XMU\ai challenge\.tmp_fill_dump.txt', 'w', encoding='utf-8').write(out.getvalue())
print('ok')