from transformers import BlipForConditionalGeneration
import inspect

model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
)
sig = inspect.signature(model.forward)
print(sig)
