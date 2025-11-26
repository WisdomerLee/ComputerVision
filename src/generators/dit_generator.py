import torch
from diffusers import PixArtAlphaPipeline
from PIL import Image
from typing import Optional, Any
from ..generator_interface import ImageGenerator

class DiTGenerator(ImageGenerator):
    """
    Concrete Strategy for Diffusion Transformer Models (e.g., PixArt-Alpha).
    """
    def __init__(self):
        self.pipe = None
        self.device = "cpu"

    def load_model(self, model_id: str, device: str = "cuda", **kwargs: Any) -> None:
        print(f"Loading DiT Model: {model_id}...")
        try:
            torch_dtype = torch.float16 if device == "cuda" else torch.float32
            
            self.pipe = PixArtAlphaPipeline.from_pretrained(
                model_id, 
                torch_dtype=torch_dtype,
                **kwargs
            )
            self.device = device
            self.pipe.to(self.device)
            print("DiT Model loaded successfully.")
        except Exception as e:
            print(f"Error loading DiT model: {e}")
            raise

    def generate(self, prompt: str, negative_prompt: Optional[str] = None, **kwargs: Any) -> Image.Image:
        if not self.pipe:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print(f"Generating image with DiT (Prompt: {prompt})...")
        
        # PixArt-Alpha specific defaults
        steps = kwargs.get("num_inference_steps", 20)
        guidance_scale = kwargs.get("guidance_scale", 4.5)

        # PixArt typically doesn't use negative prompts as heavily as SD1.5, but we pass it if supported/needed
        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale
        ).images[0]
        
        return image
