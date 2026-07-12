import sys
import numpy as np
from PIL import Image

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 save_image.py <input_bin> <output_png>")
        return
    
    input_bin = sys.argv[1]
    output_png = sys.argv[2]
    
    try:
        with open(input_bin, "rb") as f:
            num_images = int.from_bytes(f.read(4), byteorder="little")
            data = np.frombuffer(f.read(), dtype=np.float32)
        
        if len(data) != num_images * 784:
            print(f"Data size mismatch: expected {num_images * 784} floats, got {len(data)}")
            return
            
        images = data.reshape((num_images, 28, 28))
        
        # Stitch images horizontally
        stitched = np.hstack([img for img in images])
        
        # Normalize to 0-255 range
        stitched_img = (stitched * 255.0).clip(0, 255).astype(np.uint8)
        
        # Create image and upscale for clarity (nearest neighbor resizing to keep pixels crisp)
        img = Image.fromarray(stitched_img, mode="L")
        img = img.resize((stitched_img.shape[1] * 6, stitched_img.shape[0] * 6), Image.Resampling.NEAREST)
        img.save(output_png)
        print(f"Successfully saved stitched digits image to: {output_png}")
        
    except Exception as e:
        print(f"Error saving image: {e}")

if __name__ == "__main__":
    main()
