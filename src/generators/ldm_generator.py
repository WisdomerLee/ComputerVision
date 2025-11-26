import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
from typing import Optional, Any
from ..generator_interface import ImageGenerator

class LDMGenerator(ImageGenerator):
    """
    Concrete Strategy for Latent Diffusion Models (e.g., Stable Diffusion v1.5).
    """
    def __init__(self):
        self.pipe = None
        self.device = "cpu"

    def load_model(self, model_id: str, device: str = "cuda", **kwargs: Any) -> None:
        print(f"Loading LDM Model: {model_id}...")
        try:
            # Use float16 for GPU to save memory, float32 for CPU
            torch_dtype = torch.float16 if device == "cuda" else torch.float32
            
            self.pipe = StableDiffusionPipeline.from_pretrained(
                model_id, 
                torch_dtype=torch_dtype,
                **kwargs
            )
            self.device = device
            self.pipe.to(self.device)
            print("LDM Model loaded successfully.")
        except Exception as e:
            print(f"Error loading LDM model: {e}")
            raise

    def generate(self, prompt: str, negative_prompt: Optional[str] = None, **kwargs: Any) -> Image.Image:
        if not self.pipe:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print(f"Generating image with LDM (Prompt: {prompt})...")
        # Default parameters if not provided
        steps = kwargs.get("num_inference_steps", 30)
        guidance_scale = kwargs.get("guidance_scale", 7.5)

        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale
        ).images[0]
        
        return image
