from abc import ABC, abstractmethod
from PIL import Image
from typing import Optional, Any

class ImageGenerator(ABC):
    """
    Abstract Base Class for Image Generators.
    Defines the contract for all image generation strategies.
    """

    @abstractmethod
    def load_model(self, model_id: str, device: str = "cuda", **kwargs: Any) -> None:
        """
        Loads the model into memory.
        
        Args:
            model_id: The identifier for the model (e.g., Hugging Face repo ID).
            device: The device to load the model onto ('cuda' or 'cpu').
            **kwargs: Additional model-specific arguments.
        """
        pass

    @abstractmethod
    def generate(self, prompt: str, negative_prompt: Optional[str] = None, **kwargs: Any) -> Image.Image:
        """
        Generates an image based on the prompt.

        Args:
            prompt: The text description of the image to generate.
            negative_prompt: Text description of what to avoid in the image.
            **kwargs: Additional generation parameters (steps, guidance_scale, etc.).

        Returns:
            A PIL Image object.
        """
        pass
