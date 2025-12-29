"""
Hugging Face Optimumを使用してBLIPモデルをONNXにエクスポート
"""

from optimum.onnxruntime import ORTModelForVision2Seq
from transformers import BlipProcessor
import shutil
import os


def main():
    model_id = "Salesforce/blip-image-captioning-base"
    output_dir = "blip-onnx-optimum"

    print(f"Exporting {model_id} to ONNX using Optimum...")

    # Optimumを使ってONNXモデルをエクスポート
    try:
        model = ORTModelForVision2Seq.from_pretrained(
            model_id,
            export=True,
        )

        # モデルを保存
        model.save_pretrained(output_dir)
        print(f"Model exported to {output_dir}/")

        # 処理器も保存
        processor = BlipProcessor.from_pretrained(model_id)
        processor.save_pretrained(output_dir)
        print("Processor saved")

        # ファイル一覧を表示
        print("\nExported files:")
        for f in os.listdir(output_dir):
            filepath = os.path.join(output_dir, f)
            size = os.path.getsize(filepath) if os.path.isfile(filepath) else 0
            print(f"  {f}: {size / 1024 / 1024:.2f} MB")

    except Exception as e:
        print(f"Error: {e}")
        print("\nTrying alternative approach with exporters...")

        # 代替: exportersを使用
        try:
            from optimum.exporters.onnx import main_export

            main_export(
                model_id,
                output=output_dir,
                task="image-to-text",
            )
            print(f"Model exported to {output_dir}/ using exporters")
        except Exception as e2:
            print(f"Alternative approach also failed: {e2}")


if __name__ == "__main__":
    main()
