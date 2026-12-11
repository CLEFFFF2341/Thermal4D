"""Show the middle test view of each registered scene at native evaluation resolution."""
from io import BytesIO
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE=Path(__file__).resolve().parent
SCENES=("PourHotWater","Heatingtable")


def run():
    columns=(("gt","RGB 真值"),("thermal","同步热图"),("dtg","原版 DTG"),("faster_refined","FasterGS4D＋IR 精修"))
    font=ImageFont.truetype("C:/Windows/Fonts/msyh.ttc",19)
    bold=ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",21)
    margin,gap,width,height=18,8,320,240
    sheet=Image.new("RGB",(margin*2+4*width+3*gap,660),"white")
    draw=ImageDraw.Draw(sheet)
    draw.text((margin,8),"两个新场景的官方测试中帧",fill="#171c21",font=bold)
    for j,(_,label) in enumerate(columns):
        draw.text((margin+j*(width+gap),47),label,fill="#27353d",font=font)
    for i,scene in enumerate(SCENES):
        q=HERE/scene/"native_evaluation/quality"
        summary=json.loads((q/"result.json").read_bytes())
        inputs=(q/"inputs.json").read_bytes()
        if hashlib.sha256(inputs).hexdigest()!=summary["inputs_sha256"]: raise ValueError(scene)
        data=json.loads(inputs)
        n=summary["frames"]
        name=f"{n//2:05d}.png"
        y=82+i*286
        draw.text((margin,y),f"{scene}    测试视图 {n//2+1} / {n}",font=font,fill="#27353d")
        for j,(role,_) in enumerate(columns):
            raw=(Path(data["folders"][role])/name).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=data["png_sha256"][role][name]: raise ValueError(f"{scene}/{role}")
            with Image.open(BytesIO(raw)) as frame:
                if frame.size!=(width,height): raise ValueError(frame.size)
                sheet.paste(frame.convert("RGB"),(margin+j*(width+gap),y+31))
    sheet.save(HERE/"official_midpoints.png")


if __name__=="__main__":
    run()
