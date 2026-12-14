"""Render the matured control's angles on a seed-centered toroidal crop."""

import argparse
from pathlib import Path
import subprocess

import matplotlib
from matplotlib import cm
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from model import SIZE, TAU, SteerableNCA
from targets import offsets, targets


WIDTH, HEIGHT = 1000, 1040
CELL, EDGE, TOP = 66, 104, 118
BACKGROUND, INK = "#10151e", "#eef2f8"
PALETTE = (cm.get_cmap("twilight")(np.arange(4096) / 4096)[:, :3] * 255).astype(np.uint8)


def font(size, bold=False):
  family = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
  return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / family), size)


def background(outline):
  image = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
  draw = ImageDraw.Draw(image)
  draw.text((EDGE, 40), "Zellorientierung θ", font=font(35, True), fill=INK)
  bar = np.minimum(np.arange(793) * len(PALETTE) // 792, len(PALETTE)-1)
  ramp = Image.fromarray(np.tile(PALETTE[bar][None, :, :], (22, 1, 1)))
  image.paste(ramp, (EDGE, 941))
  for i, label in enumerate(("0", "π/2", "π", "3π/2", "2π")):
    x = EDGE + i * 198
    draw.line((x, 964, x, 972), fill=INK, width=1)
    draw.text((x, 982), label, font=font(22), fill=INK, anchor="mt")
  lines = []
  for row, col in zip(*np.nonzero(outline)):
    x0, y0 = EDGE + col*CELL, TOP + row*CELL
    for dr, dc, x, y, u, v in (
      (-1, 0, 0, 0, CELL, 0), (1, 0, 0, CELL, CELL, CELL),
      (0, -1, 0, 0, 0, CELL), (0, 1, CELL, 0, CELL, CELL),
    ):
      if not outline[row+dr, col+dc]:
        lines.append((x0+x, y0+y, x0+u, y0+v))
  return image, lines


def frame(base, lines, theta, step, label_font):
  indices = (np.remainder(theta.astype(np.float64), TAU) / TAU * len(PALETTE)).astype(int)
  colors = Image.fromarray(PALETTE[indices]).resize((12*CELL, 12*CELL), Image.NEAREST)
  result = base.copy()
  result.paste(colors, (EDGE, TOP))
  draw = ImageDraw.Draw(result)
  for i in range(13):
    x, y = EDGE+i*CELL, TOP+i*CELL
    draw.line((x, TOP, x, TOP+12*CELL), fill="#252936", width=1)
    draw.line((EDGE, y, EDGE+12*CELL, y), fill="#252936", width=1)
  for width, color in ((6, "#151924"), (2, "#ffffff")):
    for line in lines:
      draw.line(line, fill=color, width=width)
  draw.text((WIDTH-EDGE, 55), f"Schritt {step}", font=label_font, fill=INK, anchor="rt")
  return result.tobytes()


@torch.inference_mode()
def render(path):
  root = Path(__file__).resolve().parent
  torch.set_num_threads(2)
  with np.load(root / "runs/main_v1/anchor_64.npz") as anchor:
    index = int(np.flatnonzero(anchor["eligible"])[0])
    h = torch.from_numpy(anchor["h"][index:index+1].copy())
    theta = torch.from_numpy(anchor["theta"][index:index+1].copy())
    position = int(anchor["pos"][index])
  row, col = divmod(position, SIZE)
  crop = np.ix_((row+np.arange(-6, 6)) % SIZE, (col+np.arange(-6, 6)) % SIZE)
  target = targets(torch.tensor([position]), offsets("cpu"), 1)[0, 0].bool()
  model = SteerableNCA().eval()
  model.load_state_dict(torch.load(root / "phase_b.pt", map_location="cpu", weights_only=True))
  image, lines = background(target.numpy()[crop])
  label_font = font(24)
  with subprocess.Popen(
    ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
     "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", "24", "-i", "-", "-an", "-c:v", "libx264",
     "-preset", "fast", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)],
    stdin=subprocess.PIPE,
  ) as encoder:
    try:
      for step in range(64, 352):
        assert torch.equal(model.logits(h)[0].sigmoid() >= 0.5, target), step
        encoder.stdin.write(frame(image, lines, theta[0].numpy()[crop], step, label_font))
        h, theta = model.step(h, theta)
    finally:
      encoder.stdin.close()
    if encoder.wait():
      raise RuntimeError("FFmpeg failed to encode the video")


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("output", type=Path)
  render(parser.parse_args().output)
