import os
import io
import json
from datetime import datetime
from pathlib import Path
import gradio as gr
from dotenv import load_dotenv
from PIL import Image
from PIL import PngImagePlugin
from google import genai
from google.genai import types


# Load environment variables
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file. Please add your API key.")


# Configuration
MODEL_ID = "gemini-3-pro-image-preview"
OUTPUT_DIR = "output"
Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)


def prepare_png_info(metadata_dict):
    """Helper to package metadata for PNG format."""
    info = PngImagePlugin.PngInfo()
    for key, value in metadata_dict.items():
        info.add_text(key, str(value))
    return info


def generate_image(text_input, image_path1, image_path2=None, aspect_ratio="5:4", resolution="2K"):
    """
    Generate an image using Gemini 3 Pro Image model with 1 or 2 image inputs and 1 text input.
    
    Args:
        text_input (str): Text prompt for image generation
        image_path1 (str): Path to first input image (required)
        image_path2 (str, optional): Path to second input image (optional)
        aspect_ratio (str): Aspect ratio for the generated image (default: "5:4")
        resolution (str): Resolution for the generated image (default: "2K")
    
    Returns:
        str: Path to the saved generated image
    """
    # Initialize the Gemini Client
    client = genai.Client(api_key=API_KEY)
    
    # Load and validate input images
    if not os.path.exists(image_path1):
        raise FileNotFoundError(f"Image 1 not found: {image_path1}")
    
    img1 = Image.open(image_path1)
    contents = [text_input, img1]
    
    if image_path2:
        if not os.path.exists(image_path2):
            raise FileNotFoundError(f"Image 2 not found: {image_path2}")
        img2 = Image.open(image_path2)
        contents.append(img2)
    
    print(f"Calling {MODEL_ID}...")
    print(f"Text prompt: {text_input}")
    print(f"Input image 1: {image_path1}")
    if image_path2:
        print(f"Input image 2: {image_path2}")
    
    try:
        # Call the Gemini API with multimodal inputs (1 or 2 images)
        response = client.models.generate_content(
            model=MODEL_ID,
            contents=contents,
            config=types.GenerateContentConfig(
                response_modalities=['TEXT', 'IMAGE'],
                image_config=types.ImageConfig(
                    aspect_ratio=aspect_ratio,
                    image_size=resolution
                )
            )
        )
        
        # Process and save output
        saved_files = []
        text_output = []
        
        # Handle response parts - can be from candidates[0].content.parts or response.parts
        parts = []
        if hasattr(response, 'candidates') and response.candidates:
            if hasattr(response.candidates[0], 'content') and hasattr(response.candidates[0].content, 'parts'):
                parts = response.candidates[0].content.parts
        elif hasattr(response, 'parts'):
            parts = response.parts
        
        for i, part in enumerate(parts):
            # Check for text output
            if hasattr(part, 'text') and part.text is not None:
                text_output.append(part.text)
            
            # Check for image output - try both methods
            image_data = None
            if hasattr(part, 'inline_data') and part.inline_data:
                image_data = part.inline_data.data
            elif hasattr(part, 'as_image'):
                try:
                    img_obj = part.as_image()
                    if img_obj:
                        # Convert PIL Image to bytes
                        buffer = io.BytesIO()
                        img_obj.save(buffer, format='PNG')
                        image_data = buffer.getvalue()
                except:
                    pass
            
            if image_data:
                # Generate timestamped filename that sorts chronologically
                # Format: YYYYMMDD_HHMMSS_microseconds_index.png
                # This ensures files sort in generation order
                now = datetime.now()
                timestamp = now.strftime("%Y%m%d_%H%M%S")
                microseconds = f"{now.microsecond:06d}"  # 6 digits for microseconds
                filename = f"gemini_gen_{timestamp}_{microseconds}_{i:03d}.png"
                filepath = os.path.join(OUTPUT_DIR, filename)
                
                # Convert bytes to PIL Image
                generated_img = Image.open(io.BytesIO(image_data))
                
                # Prepare metadata to embed
                metadata = {
                    "model": MODEL_ID,
                    "prompt": text_input,
                    "input_image_1": os.path.basename(image_path1),
                    "aspect_ratio": aspect_ratio,
                    "resolution": resolution,
                    "generation_time": timestamp,
                    "generation_date": now.isoformat(),
                    "filename": filename
                }
                if image_path2:
                    metadata["input_image_2"] = os.path.basename(image_path2)
                
                # Embed metadata into PNG
                png_info = prepare_png_info(metadata)
                generated_img.save(filepath, "PNG", pnginfo=png_info)
                
                print(f"✓ Image saved to: {filepath}")
                print(f"  Metadata embedded: {json.dumps(metadata, indent=2)}")
                saved_files.append(filepath)
        
        if text_output:
            print("Text response:", "\n".join(text_output))
        
        if not saved_files:
            print("Warning: No images were generated in the response.")
            return None
        
        return saved_files[0] if len(saved_files) == 1 else saved_files
    
    except Exception as e:
        print(f"Error generating image: {str(e)}")
        raise


def process_generation(text_prompt, image1, image2, aspect_ratio, resolution):
    """
    Process image generation with error handling and metadata display.
    Supports 1 or 2 input images (second is optional).
    
    Args:
        text_prompt: Text input from user
        image1: First uploaded image (required)
        image2: Second uploaded image (optional)
        aspect_ratio: Aspect ratio for the generated image
        resolution: Resolution for the generated image
    
    Returns:
        tuple: (generated_image_path, metadata_text, status_message)
    """
    # Validate inputs
    if not text_prompt or not text_prompt.strip():
        return None, "", "❌ Error: Please enter a text prompt."
    
    if image1 is None:
        return None, "", "❌ Error: Please upload at least the first image."
    
    try:
        # Gradio Image with type="filepath" returns a string path
        # Handle both string paths and file objects for compatibility
        if isinstance(image1, str):
            image1_path = image1
        elif hasattr(image1, 'name'):
            image1_path = image1.name
        else:
            image1_path = str(image1)
        
        image2_path = None
        if image2 is not None:
            if isinstance(image2, str):
                image2_path = image2
            elif hasattr(image2, 'name'):
                image2_path = image2.name
            else:
                image2_path = str(image2)
        
        # Generate the image (1 or 2 images)
        result_path = generate_image(
            text_input=text_prompt.strip(),
            image_path1=image1_path,
            image_path2=image2_path,
            aspect_ratio=aspect_ratio,
            resolution=resolution
        )
        
        if result_path is None:
            return None, "", "❌ Error: No image was generated. Please try again."
        
        # Read metadata from the saved image
        try:
            img = Image.open(result_path)
            metadata_text = "**Generation Metadata:**\n\n"
            metadata_dict = {}
            
            # Try to read metadata from PNG text chunks
            # Method 1: Check if text attribute exists (PIL may populate this)
            if hasattr(img, 'text') and img.text:
                metadata_dict = dict(img.text)
            else:
                # Method 2: Read directly from PNG chunks
                try:
                    with open(result_path, 'rb') as f:
                        png_reader = PngImagePlugin.PngImageFile(f)
                        if hasattr(png_reader, 'text') and png_reader.text:
                            metadata_dict = dict(png_reader.text)
                except:
                    pass
            
            # Display metadata if found
            if metadata_dict:
                metadata_text += f"**Model:** {metadata_dict.get('model', 'N/A')}\n"
                metadata_text += f"**Prompt:** {metadata_dict.get('prompt', 'N/A')}\n"
                metadata_text += f"**Aspect Ratio:** {metadata_dict.get('aspect_ratio', 'N/A')}\n"
                metadata_text += f"**Resolution:** {metadata_dict.get('resolution', 'N/A')}\n"
                metadata_text += f"**Input Image 1:** {metadata_dict.get('input_image_1', 'N/A')}\n"
                if metadata_dict.get('input_image_2'):
                    metadata_text += f"**Input Image 2:** {metadata_dict.get('input_image_2')}\n"
                metadata_text += f"**Generation Time:** {metadata_dict.get('generation_time', 'N/A')}\n"
                metadata_text += f"**Generation Date:** {metadata_dict.get('generation_date', 'N/A')}\n"
            else:
                metadata_text += "Metadata embedded in image file.\n"
                metadata_text += "(Use image metadata viewer to see full details)\n"
            
            status_msg = f"✅ Success! Image generated and saved to: `{result_path}`\n\n"
            status_msg += "The image has been saved as PNG with embedded metadata."
            
            return result_path, metadata_text, status_msg
            
        except Exception as e:
            # If metadata reading fails, still return the image
            status_msg = f"✅ Success! Image generated and saved to: `{result_path}`\n\n"
            status_msg += f"Note: Could not read metadata ({str(e)})"
            return result_path, "", status_msg
        
    except FileNotFoundError as e:
        return None, "", f"❌ Error: {str(e)}"
    except Exception as e:
        return None, "", f"❌ Error: {str(e)}"


# Create Gradio interface
with gr.Blocks(title="Gemini 3 Pro Image Generation", theme=gr.themes.Soft()) as app:
    gr.Markdown(
        """
        # 🎨 Gemini 3 Pro Image Generation
        
        Generate images using Google's Gemini 3 Pro Image model with multimodal inputs.
        Upload one or two images and provide a text prompt to create a new image.
        
        **Model:** `gemini-3-pro-image-preview`
        """
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 📤 Input Images")
            image1_input = gr.Image(
                label="First Image",
                type="filepath",
                height=300
            )
            image2_input = gr.Image(
                label="Second Image (optional)",
                type="filepath",
                height=300
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### ✍️ Text Prompt")
            text_input = gr.Textbox(
                label="Enter your prompt",
                placeholder="Combine the artistic style of the first image with the subject matter of the second image to create a high-resolution masterpiece.",
                lines=5,
                max_lines=10
            )
            
            with gr.Row():
                aspect_ratio_input = gr.Dropdown(
                    label="Aspect Ratio",
                    choices=["1:1", "2:3", "3:2", "3:4", "4:3", "4:5", "5:4", "9:16", "16:9", "21:9"],
                    value="5:4",
                    info="Select the aspect ratio for the generated image"
                )
                resolution_input = gr.Dropdown(
                    label="Resolution",
                    choices=["1K", "2K", "4K"],
                    value="2K",
                    info="Select the resolution for the generated image"
                )
            
            generate_btn = gr.Button(
                "🚀 Generate Image",
                variant="primary",
                size="lg"
            )
    
    gr.Markdown("---")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🖼️ Generated Image")
            output_image = gr.Image(
                label="Generated Image",
                type="filepath",
                height=500
            )
        
        with gr.Column(scale=1):
            gr.Markdown("### 📊 Status & Metadata")
            status_output = gr.Textbox(
                label="Status",
                lines=5,
                interactive=False
            )
            metadata_output = gr.Markdown(
                label="Metadata"
            )
    
    # Set up the generation function
    generate_btn.click(
        fn=process_generation,
        inputs=[text_input, image1_input, image2_input, aspect_ratio_input, resolution_input],
        outputs=[output_image, metadata_output, status_output],
        show_progress=True
    )
    
    # Example section
    gr.Markdown("---")
    with gr.Accordion("💡 Tips", open=False):
        gr.Markdown(
            """
            - **Image Quality:** Upload high-quality images for better results
            - **Prompt Clarity:** Be specific about what you want to combine or create
            - **Processing Time:** Generation may take 30-60 seconds depending on complexity
            - **Output Format:** Images are saved as PNG with embedded metadata
            - **Storage:** Generated images are saved in the `output/` directory
            """
        )


if __name__ == "__main__":
    # Check if API key is set (already loaded at top, but check again)
    if not API_KEY:
        print("⚠️  Warning: GEMINI_API_KEY not found in .env file.")
        print("   Please add your API key to the .env file before running the app.")
    
    # Launch the app
    app.launch(
        server_name="0.0.0.0",
        server_port=8001,
        share=False
    )

