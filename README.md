# Gemini 3 Pro Image Generation

Simple inference code to call the Gemini image generation API using the Gemini 3 Pro Image model with multimodal inputs (2 images + 1 text prompt).

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Add your Gemini API key to the `.env` file:
```
GEMINI_API_KEY=your_actual_api_key_here
```

## Usage

1. Place your two input images in the project directory (or update the paths in `inference.py`)

2. Run the inference script:
```bash
python inference.py
```

3. Generated images will be saved in the `output/` directory with embedded metadata.

## Customization

Edit the `inference.py` file to customize:
- Text prompt
- Input image paths
- Output directory
- Model configuration

## Features

- Uses Gemini 3 Pro Image model (`gemini-3-pro-image-preview`)
- Supports 2 image inputs + 1 text input
- Automatically creates output directory
- Embeds metadata (model, prompt, input images, timestamp) into generated PNG files
- Error handling and validation

## Metadata

Each generated image contains embedded metadata including:
- Model name
- Text prompt
- Input image filenames
- Generation timestamp

