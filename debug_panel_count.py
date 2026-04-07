#!/usr/bin/env python3

import cv2
import numpy as np
import json

# Debug the panel grid generation to understand why we're getting only 7 panels

def debug_panel_generation():
    """Debug panel generation to see what's wrong."""
    
    # Load the roof mask that was generated
    roof_mask = cv2.imread('roof_mask.png', cv2.IMREAD_GRAYSCALE)
    if roof_mask is None:
        print("Could not load roof mask!")
        return
    
    print(f"Roof mask shape: {roof_mask.shape}")
    print(f"Roof mask non-zero pixels: {np.sum(roof_mask > 0)}")
    
    # Panel dimensions in pixels (at 0.1 meters per pixel)
    meters_per_pixel = 0.1
    panel_width_m = 2.094   # Jinko Solar 550W width
    panel_height_m = 1.038  # Jinko Solar 550W height
    
    panel_width_px = int(panel_width_m / meters_per_pixel)  # Should be ~21px
    panel_height_px = int(panel_height_m / meters_per_pixel)  # Should be ~10px
    
    print(f"Panel dimensions in pixels: {panel_width_px} x {panel_height_px}")
    print(f"Panel area in pixels: {panel_width_px * panel_height_px}")
    
    # Get roof area bounds
    rows, cols = np.where(roof_mask > 0)
    if len(rows) == 0:
        print("No usable pixels in mask!")
        return
        
    min_row, max_row = int(np.min(rows)), int(np.max(rows))
    min_col, max_col = int(np.min(cols)), int(np.max(cols))
    
    roof_width = max_col - min_col
    roof_height = max_row - min_row
    
    print(f"Roof bounds: ({min_col}, {min_row}) to ({max_col}, {max_row})")
    print(f"Roof dimensions: {roof_width} x {roof_height} pixels")
    print(f"Roof area (bounding box): {roof_width * roof_height} pixels")
    
    # Theoretical maximum panels (simple grid fit)
    panels_x = roof_width // panel_width_px
    panels_y = roof_height // panel_height_px
    theoretical_max = panels_x * panels_y
    
    print(f"Theoretical max panels (simple grid): {panels_x} x {panels_y} = {theoretical_max}")
    
    # Check actual usable area
    usable_pixels = np.sum(roof_mask > 0)
    usable_area_m2 = usable_pixels * (meters_per_pixel ** 2)
    panel_area_m2 = panel_width_m * panel_height_m
    theoretical_by_area = int(usable_area_m2 / panel_area_m2)
    
    print(f"Usable area: {usable_pixels} pixels = {usable_area_m2:.1f} m²")
    print(f"Panel area: {panel_area_m2:.3f} m²")
    print(f"Theoretical panels by area: {theoretical_by_area}")
    
    # Now let's manually check what's happening in the grid generation
    print("\n=== MANUAL GRID GENERATION DEBUG ===")
    
    # Portrait mode: width < height (panel_height_px x panel_width_px)
    grid_width = panel_height_px   # Portrait width (narrow) = 10
    grid_height = panel_width_px   # Portrait height (tall) = 21
    
    print(f"Portrait grid cell: {grid_width} x {grid_height}")
    
    # Check how many fit in each direction
    cells_x = roof_width // grid_width
    cells_y = roof_height // grid_height
    
    print(f"Portrait cells that fit: {cells_x} x {cells_y} = {cells_x * cells_y}")
    
    # Landscape mode: width > height (panel_width_px x panel_height_px)
    grid_width_landscape = panel_width_px   # Landscape width (wide) = 21
    grid_height_landscape = panel_height_px  # Landscape height (short) = 10
    
    print(f"Landscape grid cell: {grid_width_landscape} x {grid_height_landscape}")
    
    cells_x_landscape = roof_width // grid_width_landscape
    cells_y_landscape = roof_height // grid_height_landscape
    
    print(f"Landscape cells that fit: {cells_x_landscape} x {cells_y_landscape} = {cells_x_landscape * cells_y_landscape}")
    
    # Check row spacing issue
    row_spacing = int(grid_height * 2.5)  # Shading distance factor = 2.5
    print(f"Row spacing with shading: {row_spacing}")
    print(f"Effective rows with spacing: {roof_height // (grid_height + row_spacing)}")

if __name__ == "__main__":
    debug_panel_generation()
