import argparse
import torch
from src.factory import GeneratorFactory

def main():
    parser = argparse.ArgumentParser(description="AI Image Generation System (SOLID Principles)")
    parser.add_argument("--prompt", type=str, required=True, help="Text prompt for image generation")
    parser.add_argument("--arch", type=str, default="ldm", choices=["ldm", "dit", "flow"], help="Architecture to use")
    parser.add_argument("--output", type=str, default="output.png", help="Output filename")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to run on")
    
    args = parser.parse_args()

    print(f"Initializing Image Generator with architecture: {args.arch.upper()}")
    
    try:
        # 1. Create the generator using the Factory
        generator = GeneratorFactory.create_generator(args.arch)

        # 2. Select appropriate model ID based on architecture
        # In a real app, this might be configurable via config files
        if args.arch == "ldm":
            model_id = "runwayml/stable-diffusion-v1-5"
        elif args.arch == "dit":
            model_id = "PixArt-alpha/PixArt-XL-2-1024-MS"
        elif args.arch == "flow":
            model_id = "stabilityai/stable-diffusion-3-medium-diffusers"
        
        # 3. Load the model
        # Note: SD3 (flow) might require HF_TOKEN environment variable or passing token=...
        generator.load_model(model_id, device=args.device)

        # 4. Generate the image
        image = generator.generate(args.prompt)

        # 5. Save the result
        image.save(args.output)
        print(f"Image saved to {args.output}")

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
