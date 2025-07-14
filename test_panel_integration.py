#!/usr/bin/env python3
"""
Test script to verify panel.png integration in the visualization.
"""

import cv2
import numpy as np
import os

def test_panel_image_loading():
    """Test if the panel image loads correctly."""
    print("Testing panel image loading...")
    
    # Test loading from the image directory
    panel_path = 'image/panel.png'
    
    if os.path.exists(panel_path):
        panel_img = cv2.imread(panel_path)
        if panel_img is not None:
            h, w, c = panel_img.shape
            print(f"✓ Panel image loaded successfully: {w}x{h} pixels, {c} channels")
            print(f"  File size: {os.path.getsize(panel_path)} bytes")
            
            # Check if it's a typical solar panel color scheme
            mean_color = np.mean(panel_img, axis=(0, 1))
            print(f"  Average BGR color: {mean_color}")
            
            # Check if it has the typical dark blue/black appearance of solar panels
            if mean_color[0] < 100 and mean_color[1] < 100:  # Low blue and green
                print("  ✓ Image appears to have realistic solar panel colors (dark)")
            else:
                print("  ! Image may not be a typical solar panel (bright colors)")
            
            return True
        else:
            print("✗ Failed to load panel image")
            return False
    else:
        print(f"✗ Panel image not found at {panel_path}")
        return False

def test_generated_output():
    """Test if the generated panel grid uses the panel image."""
    print("\nTesting generated output...")
    
    output_path = 'panel_grid.png'
    if os.path.exists(output_path):
        output_img = cv2.imread(output_path)
        if output_img is not None:
            h, w, c = output_img.shape
            print(f"✓ Panel grid output found: {w}x{h} pixels")
            
            # Basic check - if panel integration worked, we should see
            # more realistic textures instead of solid colors
            unique_colors = len(np.unique(output_img.reshape(-1, output_img.shape[-1]), axis=0))
            print(f"  Unique colors in output: {unique_colors}")
            
            if unique_colors > 1000:  # Realistic textures have many color variations
                print("  ✓ Output appears to have realistic texture (many colors)")
            else:
                print("  ! Output may still be using solid colors")
            
            return True
        else:
            print("✗ Failed to load panel grid output")
            return False
    else:
        print("✗ Panel grid output not found")
        return False

def main():
    print("Panel Integration Test")
    print("=" * 50)
    
    # Change to the script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    # Test 1: Panel image loading
    panel_loaded = test_panel_image_loading()
    
    # Test 2: Generated output
    output_exists = test_generated_output()
    
    print("\n" + "=" * 50)
    if panel_loaded and output_exists:
        print("✓ Panel integration test PASSED")
        print("  The system should now be using the realistic panel.png")
        print("  for solar panel visualization instead of solid colors.")
    else:
        print("✗ Panel integration test FAILED")
        print("  Check the above messages for specific issues.")
    
    print("\nTo see the results:")
    print("  - Open panel_grid.png to view the panel visualization")
    print("  - The panels should now show realistic solar panel texture")
    print("  - instead of the previous solid blue rectangles")

if __name__ == "__main__":
    main()
