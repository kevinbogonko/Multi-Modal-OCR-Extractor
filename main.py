import fitz
import easyocr
import uuid
import os
import json

from PIL import Image
from transformers import pipeline
from pix2tex.cli import LatexOCR

# -----------------------------
# INIT MODELS
# -----------------------------
reader = easyocr.Reader(['en'])

captioner = pipeline(
    "image-to-text",
    model="Salesforce/blip-image-captioning-base"
)

math_ocr = LatexOCR()

# -----------------------------
# PATHS
# -----------------------------
pdf_path = "G.pdf"

output_dir = "output"
assets_dir = os.path.join(output_dir, "assets")

os.makedirs(output_dir, exist_ok=True)
os.makedirs(assets_dir, exist_ok=True)

doc = fitz.open(pdf_path)

structured = {
    "document_id": str(uuid.uuid4()),
    "pages": []
}

# -----------------------------
# CLASSIFY IMAGE
# -----------------------------
def analyze_image(path):
    """
    Returns:
    - caption
    - type: image / graph / diagram / formula_candidate
    """

    try:
        img = Image.open(path)

        caption = captioner(img)[0]["generated_text"].lower()

        # GRAPH detection
        if any(k in caption for k in ["graph", "chart", "plot"]):
            return caption, "graph"

        # BIO / DIAGRAM detection
        if any(k in caption for k in ["cell", "heart", "biology", "structure", "organ"]):
            return caption, "diagram"

        # FORMULA detection (heuristic)
        if any(k in caption for k in ["equation", "formula", "math", "integral"]):
            try:
                latex = math_ocr(img)
                return latex, "formula"
            except:
                return caption, "formula_candidate"

        return caption, "image"

    except:
        return "unknown", "image"

# -----------------------------
# PROCESS PDF
# -----------------------------
for i in range(len(doc)):
    page = doc.load_page(i)

    page_obj = {
        "page": i + 1,
        "items": []
    }

    # ---------------- TEXT ----------------
    text = page.get_text().strip()

    if text:
        page_obj["items"].append({
            "id": str(uuid.uuid4()),
            "type": "text",
            "content": text
        })

    # ---------------- IMAGES ----------------
    for img_index, img in enumerate(page.get_images(full=True)):
        xref = img[0]
        base = doc.extract_image(xref)

        img_bytes = base["image"]
        ext = base["ext"]

        img_path = os.path.join(
            assets_dir,
            f"page{i+1}_{img_index}.{ext}"
        )

        with open(img_path, "wb") as f:
            f.write(img_bytes)

        caption, label = analyze_image(img_path)

        item = {
            "id": str(uuid.uuid4()),
            "type": label,
            "path": img_path,
            "caption": caption
        }

        # If it's a formula → store LaTeX separately
        if label == "formula":
            item["latex"] = caption

        page_obj["items"].append(item)

    # ---------------- OCR FALLBACK ----------------
    if not text and len(page.get_images(full=True)) == 0:
        pix = page.get_pixmap()

        img_path = os.path.join(assets_dir, f"page_{i}.png")
        pix.save(img_path)

        result = reader.readtext(img_path)
        ocr_text = " ".join([r[1] for r in result])

        page_obj["items"].append({
            "id": str(uuid.uuid4()),
            "type": "ocr_text",
            "content": ocr_text
        })

    structured["pages"].append(page_obj)

# -----------------------------
# SAVE OUTPUT
# -----------------------------
out_file = os.path.join(output_dir, "structured.json")

with open(out_file, "w", encoding="utf-8") as f:
    json.dump(structured, f, indent=2)

print("DONE ✔ Full multimodal extraction complete")
print("Saved:", out_file)