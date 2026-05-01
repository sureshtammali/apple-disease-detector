"""
Generate placeholder images for the AgriVision AI website
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_placeholder_image(width, height, text, filename, bg_color=(46, 125, 50), text_color=(255, 255, 255)):
    """Create a placeholder image with text"""
    # Create image
    img = Image.new('RGB', (width, height), bg_color)
    draw = ImageDraw.Draw(img)
    
    # Try to use a better font, fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", size=min(width, height) // 10)
    except:
        font = ImageFont.load_default()
    
    # Calculate text position (center)
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (width - text_width) // 2
    y = (height - text_height) // 2
    
    # Draw text
    draw.text((x, y), text, fill=text_color, font=font)
    
    # Save image
    img.save(filename)
    print(f"Created: {filename}")

def main():
    # Create images directory if it doesn't exist
    images_dir = "static/images"
    os.makedirs(images_dir, exist_ok=True)
    
    # Create placeholder images
    images_to_create = [
        (1200, 800, "Apple Disease Detection\nAI Technology", "apple-hero.jpg"),
        (800, 600, "About AgriVision AI\nAdvanced Technology", "about-hero.jpg"),
        (1000, 600, "Future of Agriculture\nAI-Powered Solutions", "future-vision.jpg"),
        (600, 400, "Sample Apple Image\nFor Testing", "sample-apple.jpg"),
        (400, 300, "Healthy Apple", "healthy-apple.jpg"),
        (400, 300, "Diseased Apple", "diseased-apple.jpg"),
    ]
    
    for width, height, text, filename in images_to_create:
        filepath = os.path.join(images_dir, filename)
        create_placeholder_image(width, height, text, filepath)
    
    print(f"\nAll placeholder images created in {images_dir}/")
    print("You can replace these with actual images later.")

if __name__ == "__main__":
    main()