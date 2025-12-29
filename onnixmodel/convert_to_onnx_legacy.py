"""
BLIPモデルをONNXにエクスポート（レガシーモード）
動的シーケンス長をサポートするため、古いエクスポート方式を使用
"""

import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
import os

# 環境変数で新しいdynamoベースのエクスポートを無効化
os.environ["TORCH_ONNX_USE_DYNAMO"] = "0"


def main():
    model_id = "Salesforce/blip-image-captioning-base"
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    model.eval()

    class BLIPWrapper(torch.nn.Module):
        def __init__(self, blip_model):
            super().__init__()
            self.model = blip_model

        def forward(self, pixel_values, input_ids):
            outputs = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                return_dict=True,
            )
            return outputs.logits

    wrapper = BLIPWrapper(model)
    wrapper.eval()

    # テスト入力
    dummy_image = torch.randn(1, 3, 384, 384)
    dummy_ids = torch.zeros((1, 1), dtype=torch.long)

    # テスト実行
    with torch.no_grad():
        test_out = wrapper(dummy_image, dummy_ids)
        print(f"Test output shape (seq_len=1): {test_out.shape}")

    # 異なるシーケンス長でもテスト
    dummy_ids_5 = torch.zeros((1, 5), dtype=torch.long)
    with torch.no_grad():
        test_out_5 = wrapper(dummy_image, dummy_ids_5)
        print(f"Test output shape (seq_len=5): {test_out_5.shape}")

    # ONNXエクスポート（レガシーモード強制）
    print("\nExporting ONNX model (legacy mode)...")
    torch.onnx.export(
        wrapper,
        (dummy_image, dummy_ids),
        "blip-captioning-dynamic.onnx",
        input_names=["pixel_values", "input_ids"],
        output_names=["logits"],
        opset_version=14,
        do_constant_folding=True,
        export_params=True,
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size", 1: "sequence_length"},
        },
    )
    print("Exported to blip-captioning-dynamic.onnx")


if __name__ == "__main__":
    main()
