import torch
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from transformers import BitsAndBytesConfig
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ComfyUI-Qwen2-VL")

def load_model_quantized(model_path, quantization="4bit", device="auto", attention_mode="auto", use_torch_compile=False):
    quantization_config = None
    torch_dtype = torch.float16
    
    if quantization == "4bit":
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
    elif quantization == "8bit":
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True
        )
    elif quantization == "None (BF16)":
        torch_dtype = torch.bfloat16
    elif quantization == "None (FP32)":
        torch_dtype = torch.float32

    kwargs = {
        "torch_dtype": torch_dtype,
        "device_map": device if device != "auto" else "auto",
        "trust_remote_code": True,
    }
    
    if quantization_config is not None:
        kwargs["quantization_config"] = quantization_config
        
    if attention_mode != "auto":
        kwargs["attn_implementation"] = attention_mode

    try:
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
    except Exception as e:
        logger.warning(f"Failed to load with attention_mode={attention_mode}, falling back to eager. Error: {e}")
        if "attn_implementation" in kwargs:
            del kwargs["attn_implementation"]
        model = Qwen2VLForConditionalGeneration.from_pretrained(model_path, **kwargs)
        
    if use_torch_compile:
        logger.info("Compiling model with torch.compile...")
        model = torch.compile(model)
        
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True
    )
    
    return model, processor