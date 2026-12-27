"""Images [3, H, W] in about [-1, 1], as the latent decoders return them, as PNG files."""
from PIL import Image

from utils.io import atomic


def save_png(image, path):
    pixels = image.div(2).add(0.5).clamp(0, 1).mul(255).round().byte()
    with atomic(path) as tmp:
        Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy()).save(tmp, format="PNG", compress_level=1)
