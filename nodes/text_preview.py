class Qwen2VLTextPreview:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"forceInput": True}),
            }
        }
    
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "preview_text"
    CATEGORY = "Qwen2-VL"
    OUTPUT_NODE = True
    
    def preview_text(self, text):
        return {"ui": {"text": [text]}, "result": (text,)}