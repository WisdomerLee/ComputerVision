import torch
from diffusers import StableDiffusion3Pipeline
from PIL import Image
from typing import Optional, Any
from ..generator_interface import ImageGenerator

class FlowGenerator(ImageGenerator):
    """
    Concrete Strategy for Flow Matching Models (e.g., Stable Diffusion 3).
    """
    def __init__(self):
        self.pipe = None
        self.device = "cpu"

    def load_model(self, model_id: str, device: str = "cuda", **kwargs: Any) -> None:
        print(f"Loading Flow Matching Model: {model_id}...")
        try:
            torch_dtype = torch.float16 if device == "cuda" else torch.float32
            
            # SD3 often requires an access token. It should be passed in kwargs or set in env.
            self.pipe = StableDiffusion3Pipeline.from_pretrained(
                model_id, 
                torch_dtype=torch_dtype,
                **kwargs
            )
            self.device = device
            self.pipe.to(self.device)
            print("Flow Matching Model loaded successfully.")
        except Exception as e:
            print(f"Error loading Flow Matching model: {e}")
            raise

    def generate(self, prompt: str, negative_prompt: Optional[str] = None, **kwargs: Any) -> Image.Image:
        if not self.pipe:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print(f"Generating image with Flow Matching (Prompt: {prompt})...")
        
        steps = kwargs.get("num_inference_steps", 28) # SD3 defaults often around 28
        guidance_scale = kwargs.get("guidance_scale", 7.0)

        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=steps,
            guidance_scale=guidance_scale
        ).images[0]
        
        return image
