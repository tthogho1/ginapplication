"""
BLIPキャプション生成サービス
HuggingFace transformersを使用してキャプションを生成するHTTPサービス
"""

from flask import Flask, request, jsonify
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import io
import torch

app = Flask(__name__)

# モデルをグローバルに読み込み（起動時に1回だけ）
print("Loading BLIP model...")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
model.eval()
print("Model loaded!")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


@app.route("/caption", methods=["POST"])
def caption():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # 画像を読み込み
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # 画像を処理
        inputs = processor(image, return_tensors="pt")

        # キャプション生成
        with torch.no_grad():
            output = model.generate(**inputs, max_length=50)

        # デコード
        caption = processor.decode(output[0], skip_special_tokens=True)

        return jsonify(
            {
                "filename": file.filename,
                "caption": caption,
            }
        )

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting caption service on port 5000...")
    app.run(host="0.0.0.0", port=5000, debug=False)
