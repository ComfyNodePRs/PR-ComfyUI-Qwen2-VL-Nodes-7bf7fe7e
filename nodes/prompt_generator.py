import torch
from ..utils.image_utils import tensor_to_pil
from qwen_vl_utils import process_vision_info

PROMPT_STYLE_TEMPLATES = {
    "detailed": "Describe this image in comprehensive natural language detail, focusing on visual elements, subjects, setting, and composition. This will be used as a positive prompt for image generation.",
    "booru_tags": "Extract Danbooru/e621 style comma-separated tags describing this image, focusing on characters, clothing, background, and art style. Output ONLY the comma-separated tags.",
    "simple": "Provide a brief 1-2 sentence description of the main subject and setting of this image.",
    "artistic": "Describe the artistic style, lighting, composition, camera angle, and mood of this image in detail."
}

NEGATIVE_PROMPT_INSTRUCTION = "\n\nAdditionally, provide a negative prompt that describes flaws, low quality elements, or things missing from this image. Format your output as:\nPOSITIVE: <positive prompt>\nNEGATIVE: <negative prompt>"

class Qwen2VLPromptGenerator:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("QWEN2VL_MODEL",),
                "processor": ("QWEN2VL_PROCESSOR",),
                "image": ("IMAGE",),
                "prompt_style": (["detailed", "booru_tags", "simple", "artistic"], {"default": "detailed"}),
                "include_negative": ("BOOLEAN", {"default": True}),
                "max_tokens": ("INT", {"default": 256, "min": 32, "max": 1024}),
            }
        }
    
    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("positive_prompt", "negative_prompt")
    FUNCTION = "generate_prompt"
    CATEGORY = "Qwen2-VL"
    
    def generate_prompt(self, model, processor, image, prompt_style, include_negative, max_tokens):
        pil_image = tensor_to_pil(image)
        
        instruction = PROMPT_STYLE_TEMPLATES.get(prompt_style, PROMPT_STYLE_TEMPLATES["detailed"])
        if include_negative:
            instruction += NEGATIVE_PROMPT_INSTRUCTION
            
        messages = [
            {
                "role": "system",
                "content": "You are an expert prompt engineer for Stable Diffusion and Flux."
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": pil_image,
                    },
                    {
                        "type": "text",
                        "text": instruction
                    }
                ]
            }
        ]
        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)
        
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True
        )
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        positive_prompt = output_text
        negative_prompt = ""
        
        if include_negative and "POSITIVE:" in output_text and "NEGATIVE:" in output_text:
            parts = output_text.split("NEGATIVE:")
            if len(parts) == 2:
                positive_prompt = parts[0].replace("POSITIVE:", "").strip()
                negative_prompt = parts[1].strip()
                
        return (positive_prompt, negative_prompt)