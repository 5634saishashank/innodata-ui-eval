import argparse
import io
from pathlib import Path
from PIL import Image


def create_degraded_copy(src_path: Path, out_dir: Path, scale: float = 0.65, jpeg_quality: int = 35) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        new_w = max(1, int(rgb.width * scale))
        new_h = max(1, int(rgb.height * scale))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=jpeg_quality)
        buf.seek(0)
        degraded = Image.open(buf).convert("RGB")
        dest = out_dir / f"{src_path.stem}_q{jpeg_quality}_s{int(scale*100)}.jpg"
        degraded.save(dest, format="JPEG", quality=jpeg_quality)
        return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Create downscaled & compressed UI image variants.")
    parser.add_argument("image", help="Input image path.")
    parser.add_argument("--out-dir", default="outputs/perturbed", help="Output folder.")
    parser.add_argument("--scale", type=float, default=0.65, help="Resize factor (0.1 to 1.0).")
    parser.add_argument("--quality", type=int, default=35, help="JPEG quality (1 to 95).")
    args = parser.parse_args()

    out_file = create_degraded_copy(Path(args.image), Path(args.out_dir), args.scale, args.quality)
    print(f"Saved perturbed image -> {out_file}")


if __name__ == "__main__":
    main()
