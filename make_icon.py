"""Generate a crisp multi-size Windows .ico icon for OpenSCQ30 5D AI Studio."""

from __future__ import annotations

import os
from PIL import Image, ImageDraw


def create_icon(out_ico: str) -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Rounded midnight background
    draw.rounded_rectangle([8, 8, size - 8, size - 8], radius=54, fill=(11, 15, 23, 255), outline=(0, 194, 255, 255), width=8)

    # Concentric 5D spatial wave rings
    cx, cy = size // 2, size // 2
    draw.ellipse([cx - 88, cy - 88, cx + 88, cy + 88], outline=(139, 92, 246, 210), width=6)
    draw.ellipse([cx - 60, cy - 60, cx + 60, cy + 60], outline=(0, 194, 255, 235), width=6)

    # Stylized headphone arc + earcups
    draw.arc([cx - 46, cy - 48, cx + 46, cy + 44], start=190, end=350, fill=(241, 245, 249, 255), width=11)
    draw.rounded_rectangle([cx - 54, cy - 8, cx - 30, cy + 36], radius=10, fill=(0, 194, 255, 255))
    draw.rounded_rectangle([cx + 30, cy - 8, cx + 54, cy + 36], radius=10, fill=(0, 194, 255, 255))

    # Central 5D core dot
    draw.ellipse([cx - 12, cy + 2, cx + 12, cy + 26], fill=(139, 92, 246, 255))

    os.makedirs(os.path.dirname(out_ico), exist_ok=True)
    img.save(out_ico, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(f"Generated icon: {out_ico}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    create_icon(os.path.join(here, "assets", "app_icon.ico"))
