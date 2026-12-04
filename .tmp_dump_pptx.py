import json
import pathlib

from pptx import Presentation
from pptx.util import Emu

PPTX = r"D:\XMU\ai challenge\AutoLab_项目汇报.pptx"

prs = Presentation(PPTX)
out = []
out.append(f"slides={len(prs.slides)} size={prs.slide_width}x{prs.slide_height} ({prs.slide_width/914400:.2f}x{prs.slide_height/914400:.2f} in)")
for idx, slide in enumerate(prs.slides, 1):
    out.append(f"\n===== slide {idx} layout={slide.slide_layout.name}")
    for sh in slide.shapes:
        kind = str(sh.shape_type)
        info = f"[{sh.shape_id}] {sh.name} <{kind}> L={sh.left} T={sh.top} W={sh.width} H={sh.height}"
        if sh.has_text_frame:
            txt = " | ".join(p.text for p in sh.text_frame.paragraphs if p.text)
            info += " TEXT=" + txt[:400]
            for p in sh.text_frame.paragraphs:
                for r in p.runs:
                    f = r.font
                    if r.text.strip():
                        info += f"  [run {r.text[:40]!r} sz={f.size.pt if f.size else None} b={f.bold} color={f.color.rgb if f.color and f.color.type is not None else None}]"
                        break
                break
        if sh.has_table:
            rows = []
            for row in sh.table.rows:
                rows.append(" / ".join(c.text for c in row.cells))
            info += " TABLE=" + " || ".join(rows)[:600]
        try:
            if sh.fill.type is not None:
                info += f" fill={sh.fill.fore_color.rgb}"
        except Exception:
            pass
        out.append(info)
    if slide.has_notes_slide:
        notes = slide.notes_slide.notes_text_frame.text
        if notes.strip():
            out.append("NOTES=" + notes[:600])

pathlib.Path(".tmp_pptx_dump.txt").write_text("\n".join(out), encoding="utf-8")
print("dumped", len(out), "lines")
