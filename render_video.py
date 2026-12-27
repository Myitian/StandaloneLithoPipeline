import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

from litho_pipeline import LithoPipeline, _float_to_binary_image, _float_to_uint8_image

ILT = "NeuralILT"
LITHO = "DOINN"
WORKING_DIR = Path("D:/Videos/BadApple/frames_360p")
OUTPUT = WORKING_DIR.parent / "output.mkv"
AUDIO = WORKING_DIR.parent / "【東方】Bad Apple!! ＰＶ【影絵】.mp4"
FILE_REGEX = re.compile("(\\d+)\\.png")
FPS = 30
W = 2560
H = 1440
FONT = ImageFont.truetype("SourceHanMono.ttc", 54, index=34)  # Index 34: Source Han Mono SC


FFMPEG_CMD = [
    "ffmpeg",
    "-hide_banner",
    "-y",
    "-vn",
    "-i",
    str(AUDIO),
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgb24",
    "-s",
    f"{W}x{H}",
    "-r",
    str(FPS),
    "-i",
    "-",
    "-c:a",
    "copy",
    "-c:v",
    "libx264",
    "-preset",
    "fast",
    "-crf",
    "18",
    "-pix_fmt",
    "yuv444p",
    str(OUTPUT),
]


def draw_rotated_text(
    image: Image.Image,
    xy: tuple,
    text: str,
    angle: int = 0,
    font=None,
    fill=(255, 255, 255, 255),
    anchor: str | None = None,
):
    if angle % 90 != 0:
        raise ValueError("angle must be a multiple of 90 degrees")
    if len(anchor) != 2:
        raise ValueError("anchor must contain exactly two characters")
    ax, ay = anchor.lower()
    if ax not in ("l", "m", "r") or ay not in ("t", "m", "b"):
        raise ValueError("anchor must be one of lt, mt, rt, lm, mm, rm, lb, mb, rb")
    dummy = Image.new("RGBA", (0, 0))
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    left, top, right, bottom = bbox
    width = right - left
    height = bottom - top
    text_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    text_draw = ImageDraw.Draw(text_layer)
    text_draw.text((-left, -top), text, font=font, fill=fill)
    if angle:
        text_layer = text_layer.rotate(angle, expand=True)
    width, height = text_layer.size
    anchor_x = {"l": 0, "m": width / 2, "r": width}[ax]
    anchor_y = {"t": 0, "m": height / 2, "b": height}[ay]
    paste_x = round(xy[0] - anchor_x)
    paste_y = round(xy[1] - anchor_y)
    image.paste(text_layer, (paste_x, paste_y), text_layer)
    return image


frames: list[Path] = []
for entry in WORKING_DIR.iterdir():
    if not entry.is_file():
        continue
    m = FILE_REGEX.match(entry.name)
    if not m:
        continue
    frames.append(entry)
print(f"Total frames: {len(frames)}")
pipeline = LithoPipeline(ilt=ILT, litho=LITHO, binarize_target=False)
print(f"Using pipeline: ilt={pipeline.ilt}, litho={pipeline.litho}")
process = subprocess.Popen(FFMPEG_CMD, stdin=subprocess.PIPE)
try:
    base_image = Image.new("RGB", (W, H), (0, 0, 0))
    for frame in frames:
        base_image.paste((0, 0, 0), (0, 0, W, H))

        result = pipeline.run(frame, False)
        ssim = structural_similarity(result.printed, result.target, data_range=1.0)
        invert = bool(result.info["inverted_input"])
        # 光刻胶轮廓
        printed_image_src = _float_to_binary_image(result.printed)
        printed_image = printed_image_src.resize((1920, 1440), Image.Resampling.NEAREST)
        base_image.paste(printed_image, (100, 0))
        # 目标图形
        design_image_src = _float_to_uint8_image(result.target)
        design_image = design_image_src.resize((480, 360), Image.Resampling.NEAREST)
        base_image.paste(design_image, (2080, 120))
        # 掩膜版图形
        mask_image_src = _float_to_binary_image(result.mask_binary)
        mask_image = mask_image_src.resize((480, 360), Image.Resampling.NEAREST)
        base_image.paste(mask_image, (2080, 600))
        # 空间像(光强分布)
        aerial_image_src = _float_to_uint8_image(result.aerial)
        aerial_image = aerial_image_src.resize((480, 360), Image.Resampling.NEAREST)
        base_image.paste(aerial_image, (2080, 1080))

        base_image = draw_rotated_text(base_image, (50, 720), f"SSIM={ssim:.6f}", -90, FONT, anchor="mm")
        base_image = draw_rotated_text(base_image, (50, 1400), FILE_REGEX.match(frame.name).group(1), -90, FONT, anchor="mb")
        draw = ImageDraw.Draw(base_image)
        draw.text((50, 40), "光刻胶轮廓", (255, 255, 255), FONT, "mt", direction="ttb")
        draw.text((2100, 60), "目标图形", (255, 255, 255), FONT, "lm")
        draw.text((2100, 540), "掩膜版图形", (255, 255, 255), FONT, "lm")
        draw.text((2100, 1020), "空间像(光强分布)", (255, 255, 255), FONT, "lm")

        frame_array = np.asarray(base_image, dtype=np.uint8)
        process.stdin.write(frame_array.tobytes())
finally:
    process.stdin.close()
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"FFmpeg failed: {return_code}")

print("Video generated:", OUTPUT)
