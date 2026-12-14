"""Render one H.264 overview video without creating intermediate frame files."""

import json
from pathlib import Path
import shutil
import subprocess

import matplotlib
import numpy as np
from PIL import Image,ImageDraw,ImageFont


ROOT = Path(__file__).resolve().parent
W,H = 1376,1440
CELL,PANEL,LEFT,TOP,DX,DY = 11,264,150,192,288,296


def font(size,bold=False):
  name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
  return ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts'/'ttf'/name),size)


def main():
  with np.load(ROOT/'R1_frames.npz') as raw:
    p,errors,pos = raw['p'],raw['errors'],raw['pos']
  assert p.shape==(257,4,4,24,24) and np.isfinite(p).all()
  meta = json.loads((ROOT/'R1_video_metadata.json').read_text())
  base = Image.new('RGB',(W,H),'#f1f3f6')
  draw = ImageDraw.Draw(base)
  draw.text((W/2,22),'R1 · F-Morphogenese mit eingefrorenen Winkeln',font=font(34,True),fill='#132238',anchor='mt')
  draw.text((W/2,72),f"Task20 · gewählter Checkpoint: Update {meta['selected_update']} · Seed zentriert (+)",
    font=font(22),fill='#4c566a',anchor='mt')
  for col,sigma in enumerate((0,5,10,15)):
    draw.text((LEFT+col*DX+PANEL/2,145),f'Winkel-SD σ = {sigma}°',font=font(24,True),fill='#132238',anchor='mt')
  for row,phi in enumerate((0,90,180,270)):
    draw.text((72,TOP+row*DY+PANEL/2),f'φ={phi}°',font=font(25,True),fill='#132238',anchor='mm')
  draw.text((W/2,1380),'Schwarz: F-Readout p≈1 · Weiß: p≈0 · alle Zellwinkel bleiben konstant',
    font=font(21),fill='#4c566a',anchor='mt')
  draw.text((W/2,1410),'t=0–48: 4 Schritte/s · t=49–256: 12 Schritte/s · keine zeitliche Glättung',
    font=font(17),fill='#4c566a',anchor='mt')
  output = ROOT/'R1_Morphogenese_t0-256.mp4'
  ffmpeg = shutil.which('ffmpeg')
  if not ffmpeg:
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
  command = [ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{W}x{H}',
    '-r','24','-i','-','-an','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p',
    '-movflags','+faststart',str(output)]
  worker = subprocess.Popen(command,stdin=subprocess.PIPE)
  count = 0
  try:
    for t in range(257):
      frame = base.copy()
      draw = ImageDraw.Draw(frame)
      draw.text((W/2,108),f'Automatenschritt t = {t:03d} / 256',font=font(25,True),fill='#132238',anchor='mt')
      for col in range(4):
        for row in range(4):
          shift = (12-int(pos[row])//24,12-int(pos[row])%24)
          grid = np.roll(p[t,col,row],shift,(0,1))
          gray = np.clip(np.rint((1-grid)*255),0,255).astype(np.uint8)
          tile = Image.fromarray(gray,'L').resize((PANEL,PANEL),Image.NEAREST).convert('RGB')
          x,y = LEFT+col*DX,TOP+row*DY
          frame.paste(tile,(x,y))
          draw.rectangle((x-1,y-1,x+PANEL,y+PANEL),outline='#c7ced8',width=1)
          sx,sy = x+12*CELL+CELL//2,y+12*CELL+CELL//2
          draw.line((sx-4,sy,sx+4,sy),fill='#e24a33',width=2)
          draw.line((sx,sy-4,sx,sy+4),fill='#e24a33',width=2)
          e = int(errors[t,col,row])
          draw.text((x+PANEL/2,y+PANEL+3),f'Fehlpixel: {e}',font=font(17),
            fill='#006d4d' if e==0 else '#6a5260',anchor='mt')
      if t in (0,28,48,128,256):
        frame.save(ROOT/f'preview_t{t:03d}.png')
      repeats = 6 if t<=48 else 2
      if t==0:
        repeats += 24
      if t==256:
        repeats += 48
      pixels = frame.tobytes()
      for _ in range(repeats):
        worker.stdin.write(pixels)
        count += 1
  finally:
    worker.stdin.close()
  assert worker.wait()==0,'ffmpeg encoding failed'
  meta.update(video_file=output.name,output_fps=24,encoded_frames=count,duration_seconds=count/24,
    simulation_frames=257,dimensions=[W,H],render='grayscale probabilities, nearest-neighbor pixels, seed-centered torus')
  (ROOT/'R1_video_metadata.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
  print(json.dumps(dict(video=str(output),frames=count,duration_seconds=count/24),indent=2))


if __name__=='__main__':
  main()
