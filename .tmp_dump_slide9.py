import pathlib

from pptx import Presentation

PPTX = r"D:\XMU\ai challenge\AutoLab_项目汇报.pptx"
prs = Presentation(PPTX)
slide = prs.slides[8]  # slide 9 (1-based 9)
out = []
for sh in slide.shapes:
    if sh.shape_id in (2, 3, 4, 5, 6, 8, 9):
        out.append(f"\n##### shape id={sh.shape_id} name={sh.name}")
        out.append(sh._element.xml)
        # replace long theme lists for readability
print("\n".join(out)[:14000])
pathlib.Path(".tmp_slide9_xml.txt").write_text("\n".join(out), encoding="utf-8")
print("\nwrote .tmp_slide9_xml.txt", sum(len(x) for x in out))
