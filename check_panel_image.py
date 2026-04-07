#!/usr/bin/env python3
import cv2
import numpy as np

# Load the panel grid image
img = cv2.imread('panel_grid.png')
if img is None:
    print("Could not load panel_grid.png")
    exit(1)

print(f"Image dimensions: {img.shape}")
print(f"Image type: {img.dtype}")

# Check if there are any dark blue regions (solar panels should be dark blue)
# Solar panels should be around BGR (45, 45, 80) 
blue_mask = cv2.inRange(img, (35, 35, 70), (55, 55, 90))
blue_pixels = np.sum(blue_mask > 0)
total_pixels = img.shape[0] * img.shape[1]
blue_ratio = blue_pixels / total_pixels

print(f"Dark blue pixels (solar panels): {blue_pixels} ({blue_ratio*100:.1f}% of image)")

# Check for any text-like patterns (look for thin white/black lines)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 150)
edge_pixels = np.sum(edges > 0)
edge_ratio = edge_pixels / total_pixels

print(f"Edge pixels (could be text/lines): {edge_pixels} ({edge_ratio*100:.1f}% of image)")

# Check if image is just the original (no solar panels added)
# Look for the characteristic dark blue color of solar panels
if blue_pixels < 100:
    print("⚠️  WARNING: Very few dark blue pixels found - panels may not be visible")
else:
    print("✅ Dark blue regions detected - solar panels likely present")

# Check for white text patterns
white_mask = cv2.inRange(img, (200, 200, 200), (255, 255, 255))
white_pixels = np.sum(white_mask > 0)
white_ratio = white_pixels / total_pixels

print(f"White pixels (potential text): {white_pixels} ({white_ratio*100:.1f}% of image)")

if white_ratio > 0.05:  # More than 5% white could indicate text
    print("⚠️  WARNING: High white pixel ratio - may contain text overlays")
else:
    print("✅ Low white pixel ratio - likely clean image")
