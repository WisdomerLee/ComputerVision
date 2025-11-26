from typing import Optional
from .generator_interface import ImageGenerator
from .generators.ldm_generator import LDMGenerator
from .generators.dit_generator import DiTGenerator
from .generators.flow_generator import FlowGenerator

class GeneratorFactory:
    """
    Factory Class for creating Image Generator instances.
    Follows the Factory Method Pattern.
    """

    @staticmethod
    def create_generator(architecture_type: str) -> ImageGenerator:
        """
        Creates and returns an instance of the specified generator type.

        Args:
            architecture_type: The type of architecture ('ldm', 'dit', 'flow').

        Returns:
            An instance of a class implementing ImageGenerator.
        """
        architecture_type = architecture_type.lower()

        if architecture_type == "ldm":
            return LDMGenerator()
        elif architecture_type == "dit":
            return DiTGenerator()
        elif architecture_type == "flow":
            return FlowGenerator()
        else:
            raise ValueError(f"Unknown architecture type: {architecture_type}. Supported: 'ldm', 'dit', 'flow'")
