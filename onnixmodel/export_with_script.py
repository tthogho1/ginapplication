"""
BLIPモデルをONNXにエクスポート - TorchScriptを経由
動的シーケンス長をサポートするためTorchScriptを使用
"""

import torch
from transformers import BlipForConditionalGeneration

# TorchDynamoを無効化
torch._dynamo.config.suppress_errors = True


class BLIPCaptioner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        self.model.eval()

    def forward(
        self, pixel_values: torch.Tensor, input_ids: torch.Tensor
    ) -> torch.Tensor:
        outputs = self.model(
            pixel_values=pixel_values,
            input_ids=input_ids,
            return_dict=True,
        )
        return outputs.logits


def main():
    model = BLIPCaptioner()
    model.eval()

    # 複数のサイズでテスト
    dummy_image = torch.randn(1, 3, 384, 384)

    for seq_len in [1, 3, 5]:
        dummy_ids = torch.zeros((1, seq_len), dtype=torch.long)
        with torch.no_grad():
            out = model(dummy_image, dummy_ids)
            print(f"seq_len={seq_len}: output shape = {out.shape}")

    # TorchScriptでトレース (複数の例を使用)
    print("\nTracing with TorchScript...")
    dummy_ids_1 = torch.zeros((1, 1), dtype=torch.long)

    # TorchScriptトレーシング
    with torch.no_grad():
        traced = torch.jit.trace(model, (dummy_image, dummy_ids_1))

    # トレースされたモデルをテスト
    print("\nTesting traced model...")
    for seq_len in [1, 3, 5]:
        dummy_ids = torch.zeros((1, seq_len), dtype=torch.long)
        try:
            with torch.no_grad():
                out = traced(dummy_image, dummy_ids)
                print(f"seq_len={seq_len}: traced output shape = {out.shape}")
        except Exception as e:
            print(f"seq_len={seq_len}: ERROR - {e}")

    # ONNXエクスポート (TorchScript経由、dynamic_shapesを使用)
    print("\nExporting to ONNX via TorchScript...")
    dummy_ids_1 = torch.zeros((1, 1), dtype=torch.long)

    # dynamic_shapesを使用
    batch_dim = torch.export.Dim("batch", min=1, max=8)
    seq_dim = torch.export.Dim("seq_len", min=1, max=512)

    dynamic_shapes = {
        "pixel_values": {0: batch_dim},
        "input_ids": {0: batch_dim, 1: seq_dim},
    }

    # まずtorch.exportでエクスポートしてからONNXに変換
    try:
        exported = torch.export.export(
            model,
            (dummy_image, dummy_ids_1),
            dynamic_shapes=dynamic_shapes,
        )

        # ONNXに変換
        torch.onnx.export(
            exported,
            "blip-dynamic.onnx",
            opset_version=18,
        )
        print("Exported to blip-dynamic.onnx")
    except Exception as e:
        print(f"Export with dynamic_shapes failed: {e}")
        print("\nTrying legacy export without dynamic shapes...")

        # フォールバック: 動的軸なしでエクスポート
        torch.onnx.export(
            traced,
            (dummy_image, dummy_ids_1),
            "blip-traced.onnx",
            input_names=["pixel_values", "input_ids"],
            output_names=["logits"],
            opset_version=14,
            do_constant_folding=True,
        )
        print("Exported to blip-traced.onnx (without dynamic shapes)")


if __name__ == "__main__":
    main()
