#!/usr/bin/env python3

import sys
sys.path.append('app')
from main import SolarPanelGrid

# Debug the shading distance calculation
def test_shading_calculation():
    grid = SolarPanelGrid()
    
    # Test with flat roof (0° tilt)
    panel_height_px = 20  # Portrait mode height
    
    spacing_flat = grid.calculate_shading_distance_px(panel_height_px, tilt_angle=0.0, azimuth_deviation=0.0)
    print(f"Flat roof spacing (tilt=0°): {spacing_flat} pixels")
    
    spacing_tilted = grid.calculate_shading_distance_px(panel_height_px, tilt_angle=35.0, azimuth_deviation=0.0)
    print(f"Tilted roof spacing (tilt=35°): {spacing_tilted} pixels")
    
    # For landscape mode
    panel_height_px_landscape = 10
    spacing_flat_landscape = grid.calculate_shading_distance_px(panel_height_px_landscape, tilt_angle=0.0, azimuth_deviation=0.0)
    print(f"Flat roof spacing landscape (tilt=0°): {spacing_flat_landscape} pixels")

if __name__ == "__main__":
    test_shading_calculation()
