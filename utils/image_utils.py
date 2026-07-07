import torch
import numpy as np
from PIL import Image

def tensor_to_pil(image_tensor):
    """
    Convert ComfyUI IMAGE tensor to PIL Image.
    ComfyUI format: [B, H, W, C] with values 0-1
    """
    if len(image_tensor.shape) == 4:
        image_tensor = image_tensor[0]  # Take first image from batch
        
    # Convert to numpy and scale to 0-255
    image_np = (image_tensor.cpu().numpy() * 255).astype(np.uint8)
    
    return Image.fromarray(image_np)