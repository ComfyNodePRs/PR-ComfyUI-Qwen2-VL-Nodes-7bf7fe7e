from .nodes.vlm_machine import QWENVLMMachineSafetensors, QWENVLMMachineGGUF
from .nodes.text_preview import Qwen2VLTextPreview
from .nodes.prompt_generator import Qwen2VLPromptGenerator

NODE_CLASS_MAPPINGS = {
    "QWENVLMMachineSafetensors": QWENVLMMachineSafetensors,
    "QWENVLMMachineGGUF": QWENVLMMachineGGUF,
    "Qwen2VLTextPreview": Qwen2VLTextPreview,
    "Qwen2VLPromptGenerator": Qwen2VLPromptGenerator,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "QWENVLMMachineSafetensors": "QWEN VLM MACHINE (Safetensors)",
    "QWENVLMMachineGGUF": "QWEN VLM MACHINE (GGUF)",
    "Qwen2VLTextPreview": "Qwen2-VL Text Preview",
    "Qwen2VLPromptGenerator": "Qwen2-VL Prompt Generator",
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]