"""Package the imagegen training illustration as a 180 mm raster PDF.

No editing, cropping, or upscaling of the source image is performed.
"""
from pathlib import Path
import subprocess

from PIL import Image
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "training.png"
with Image.open(source) as illustration:
    width = 180 / 25.4 * 72
    height = width * illustration.height / illustration.width
    output = ROOT / "training.pdf"
    pdf = canvas.Canvas(str(output), pagesize=(width, height))
    pdf.setTitle("AeroMeanFlow — Joint training")
    pdf.setSubject("Raster illustration; two shared network calls and three joint training objectives")
    pdf.drawImage(ImageReader(illustration), 0, 0, width, height, mask="auto")
    pdf.showPage()
    pdf.save()
    preview = ROOT / "build" / "training-pdf-preview"
    preview.parent.mkdir(exist_ok=True)
    subprocess.run([
        "pdftoppm", "-scale-to-x", str(illustration.width), "-scale-to-y", "-1",
        "-singlefile", "-png", str(output), str(preview)
    ], check=True)
    print(f"PNG: {illustration.width} x {illustration.height}; PDF: {output}")
