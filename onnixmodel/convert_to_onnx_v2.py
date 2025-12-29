"""
BLIPモデルをONNXにエクスポート（テキスト生成対応版）
Vision Encoderのみをエクスポートし、テキスト生成はHugging Face transformersのgenerate()を使用
"""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import numpy as np


def export_vision_encoder_only():
    """
    Vision Encoderのみをエクスポートする方法
    テキスト生成はgenerate()に任せる
    """
    model_id = "Salesforce/blip-image-captioning-base"
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    processor = BlipProcessor.from_pretrained(model_id)
    model.eval()

    # BLIPの構造を確認
    print("Model structure:")
    print(f"- vision_model: {type(model.vision_model)}")
    print(f"- text_decoder: {type(model.text_decoder)}")

    # ダミー画像入力
    dummy_image = torch.randn(1, 3, 384, 384)

    # Vision Encoderのみエクスポート
    class VisionEncoder(torch.nn.Module):
        def __init__(self, blip_model):
            super().__init__()
            self.vision_model = blip_model.vision_model

        def forward(self, pixel_values):
            return self.vision_model(pixel_values).last_hidden_state

    vision_encoder = VisionEncoder(model)
    vision_encoder.eval()

    torch.onnx.export(
        vision_encoder,
        (dummy_image,),
        "../blip-vision-encoder.onnx",
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        opset_version=17,
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "image_embeds": {0: "batch_size"},
        },
    )
    print("Vision Encoder exported to blip-vision-encoder.onnx")


def export_full_model_with_generate():
    """
    generate()関数をラップしてエクスポートする試み
    注意: これは通常動作しない（generate()は複雑なロジックを含む）
    """
    model_id = "Salesforce/blip-image-captioning-base"
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    processor = BlipProcessor.from_pretrained(model_id)
    model.eval()

    # テスト: Pythonでの正常な推論
    print("\n=== Testing Python inference ===")
    # ダミー画像を作成
    dummy_pil = Image.new("RGB", (384, 384), color="blue")
    inputs = processor(dummy_pil, return_tensors="pt")

    with torch.no_grad():
        out = model.generate(**inputs, max_length=20)
        caption = processor.decode(out[0], skip_special_tokens=True)
        print(f"Generated caption: {caption}")

    return model, processor


def create_single_step_decoder():
    """
    1ステップのデコーダーをエクスポート（KV-cacheなし、シンプル版）
    """
    model_id = "Salesforce/blip-image-captioning-base"
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    model.eval()

    class SingleStepDecoder(torch.nn.Module):
        def __init__(self, blip_model):
            super().__init__()
            self.model = blip_model

        def forward(self, pixel_values, input_ids):
            # モデルの内部forward
            outputs = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                return_dict=True,
            )
            # logitsを返す
            return outputs.logits

    decoder = SingleStepDecoder(model)
    decoder.eval()

    # テスト入力
    dummy_image = torch.randn(1, 3, 384, 384)
    dummy_ids = torch.zeros((1, 1), dtype=torch.long)

    # テスト実行
    with torch.no_grad():
        test_out = decoder(dummy_image, dummy_ids)
        print(f"Test output shape: {test_out.shape}")

    # 異なるシーケンス長でもテスト
    dummy_ids_2 = torch.zeros((1, 5), dtype=torch.long)
    with torch.no_grad():
        test_out_2 = decoder(dummy_image, dummy_ids_2)
        print(f"Test output shape (seq_len=5): {test_out_2.shape}")

    # ONNXエクスポート（旧API使用）
    torch.onnx.export(
        decoder,
        (dummy_image, dummy_ids),
        "../blip-decoder.onnx",
        input_names=["pixel_values", "input_ids"],
        output_names=["logits"],
        opset_version=14,  # 古いopset
        do_constant_folding=True,
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
    )
    print("Single step decoder exported to blip-decoder.onnx")


if __name__ == "__main__":
    print("=== Testing full model generation ===")
    model, processor = export_full_model_with_generate()

    print("\n=== Exporting single step decoder ===")
    create_single_step_decoder()
