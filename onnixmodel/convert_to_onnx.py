import torch
from transformers import BlipProcessor, BlipForConditionalGeneration


def main():
    model_id = "Salesforce/blip-image-captioning-base"
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    model.eval()

    # ダミーの入力（モデル仕様に合わせて調整が必要）
    dummy_image = torch.randn(1, 3, 384, 384)  # BLIP base default image size
    dummy_input_ids = torch.zeros((1, 1), dtype=torch.long)

    # ONNXにエクスポート
    torch.onnx.export(
        model,
        (dummy_image, dummy_input_ids),  # pixel_values, input_ids order for forward
        "blip-image-captioning-base.onnx",
        input_names=["pixel_values", "input_ids"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes={
            "pixel_values": {0: "batch_size"},
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "output": {0: "batch_size", 1: "sequence_length"},  # sequence_lengthを追加
        },
    )
    print("ONNXエクスポート完了: blip-image-captioning-base.onnx")


if __name__ == "__main__":
    main()
