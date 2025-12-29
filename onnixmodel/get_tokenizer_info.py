from transformers import BlipProcessor
import os


def main():
    model_id = "Salesforce/blip-image-captioning-base"
    processor = BlipProcessor.from_pretrained(model_id)

    # Save vocab.txt
    vocab_path = "vocab.txt"
    processor.tokenizer.save_vocabulary(".")
    print(f"Vocab saved to {os.path.abspath(vocab_path)}")

    # Print special tokens
    print(
        f"BOS Token ID: {processor.tokenizer.cls_token_id}"
    )  # BLIP uses CLS as BOS usually, or specific decoder start token
    print(f"EOS Token ID: {processor.tokenizer.sep_token_id}")
    print(f"PAD Token ID: {processor.tokenizer.pad_token_id}")
    print(f"UNK Token ID: {processor.tokenizer.unk_token_id}")

    # Check if there is a specific decoder_start_token_id in the model config
    from transformers import BlipConfig

    config = BlipConfig.from_pretrained(model_id)
    print(f"Decoder Start Token ID (Config): {config.text_config.bos_token_id}")


if __name__ == "__main__":
    main()
