from transformers import BlipProcessor, BlipForConditionalGeneration

if __name__ == "__main__":
    print("モデルをダウンロードしています...")
    # modelname = "stabilityai/japanese-instructblip-alpha"
    model_id = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(model_id)
    model = BlipForConditionalGeneration.from_pretrained(model_id)
    print("モデルのダウンロードが完了しました。")
