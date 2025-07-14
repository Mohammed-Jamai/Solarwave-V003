"""
Test script for the /process-image endpoint of the FastAPI app.

Usage:
    python test_api.py --image path/to/image.jpg [--region '[ [x1,y1], [x2,y2], ... ]']

Example:
    python test_api.py --image sample.jpg --region '[[100,100],[100,300],[300,300],[300,100]]'

This script prints the polygon coordinates and saves the result image as result.png.
"""
import requests
import argparse
import json
import base64

API_URL = "http://localhost:8001/process-image"

def main():

    parser = argparse.ArgumentParser(description="Test the /process-image API endpoint.")
    parser.add_argument('--image', required=True, help='Path to the image file to upload')
    parser.add_argument('--region', required=False, help='Region coordinates as a JSON string, e.g. "[[100,100],[200,200],[200,100]]"')
    parser.add_argument('--disable-preprocessing', action='store_true', help='Disable all image preprocessing before SAM (for debugging)')
    parser.add_argument('--roof-type', choices=['flat', 'tilted'], default='flat', help='Roof type: flat or tilted (default: flat)')
    parser.add_argument('--meters-per-pixel', type=float, default=0.3, help='Scale: meters per pixel (default: 0.3)')
    args = parser.parse_args()

    files = {'image': open(args.image, 'rb')}
    data = {}
    if args.region:
        data['region_coordinates'] = args.region
    if args.disable_preprocessing:
        data['disable_preprocessing'] = 'true'
    
    # Add roof type parameter
    data['roof_type'] = args.roof_type
    data['meters_per_pixel'] = str(args.meters_per_pixel)

    # --- USER: Paste your JSON strings for point prompts here ---
    # Example:
    # point_prompt_json = '''{
    #   "roof_point_prompt": [[51,105],[110,44],[159,93],[85,153]],
    #   "roof_point_label": [1,1,1,1],
    #   "obstacle_point_prompt": [[97,81],[132,130],[130,69],[79,114]],
    #   "obstacle_point_label": [1,1,1,1]
    # }'''
    point_prompt_json = '''{
  "roof_point_prompt": [
    [
      113,
      36
    ],
    [
      46,
      95
    ],
    [
      88,
      159
    ],
    [
      165,
      99
    ]
  ],
  "roof_point_label": [
    1,
    1,
    1,
    1
  ],
  "obstacle_point_prompt": [
    [
      131,
      68
    ],
    [
      102,
      82
    ],
    [
      77,
      109
    ],
    [
      131,
      130
    ]
  ],
  "obstacle_point_label": [
    1,
    1,
    1,
    1
  ]
}'''
    
    try:
        point_data = json.loads(point_prompt_json)
        # Convert lists to JSON strings for form fields
        for k, v in point_data.items():
            data[k] = json.dumps(v)
    except Exception as e:
        print("Warning: Could not parse point prompt JSON. Skipping.", e)

    print(f"Sending request to {API_URL} ...")
    response = requests.post(API_URL, files=files, data=data)

    if response.status_code == 200:
        result = response.json()
        print("Roof polygon coordinates:")
        print(json.dumps(result.get('roof_polygon', []), indent=2))
        print("Obstacles:")
        for obs in result.get('obstacles', []):
            print(f"Type: {obs['type']}, Area ratio: {obs['area_ratio']:.4f}")
            print(f"Polygon: {obs['polygon']}")
        
        # Print obstacle debug information
        if 'obstacle_debug' in result:
            print("\nObstacle Debug Info:")
            for debug in result['obstacle_debug']:
                print(f"  {debug}")
        
        # Print azimuth information
        if 'azimuth_info' in result:
            azimuth = result['azimuth_info']
            print(f"\nBuilding Orientation Analysis:")
            if azimuth.get('azimuth_angle') is not None:
                print(f"  Southern Face Azimuth: {azimuth['azimuth_angle']}°")
                print(f"  Southern Face Direction: {azimuth['building_orientation']}")
                if azimuth.get('original_azimuth'):
                    print(f"  Original Building Direction: {azimuth['original_azimuth']}°")
                print(f"  Confidence: {azimuth['confidence']:.3f}")
                print(f"  Analysis Method: {azimuth['method']}")
                if azimuth.get('aspect_ratio'):
                    print(f"  Building Aspect Ratio: {azimuth['aspect_ratio']}")
                if azimuth.get('mask_pixels'):
                    print(f"  Analyzed Pixels: {azimuth['mask_pixels']}")
            else:
                print(f"  Status: {azimuth.get('method', 'unknown')}")
        
        # Print solar panel placement analysis
        if 'solar_analysis' in result:
            solar = result['solar_analysis']
            print(f"\nSolar Panel Placement Analysis:")
            print(f"  Overall Efficiency: {solar.get('overall_efficiency', 'N/A'):.1%}")
            print(f"  Efficiency Rating: {solar.get('efficiency_rating', 'N/A').title()}")
            print(f"  Optimal for Solar: {'Yes' if solar.get('optimal_for_solar', False) else 'No'}")
            
            # Print detailed metrics
            if 'solar_metrics' in solar:
                metrics = solar['solar_metrics']
                print(f"  Detailed Metrics:")
                print(f"    • Azimuth Efficiency: {metrics.get('azimuth_efficiency', 'N/A'):.1%} ({metrics.get('azimuth_rating', 'N/A')})")
                print(f"    • Deviation from South: {metrics.get('azimuth_deviation_degrees', 'N/A')}°")
                print(f"    • Roof Tilt Efficiency: {metrics.get('tilt_efficiency', 'N/A'):.1%} ({metrics.get('tilt_rating', 'N/A')})")
                print(f"    • Area Efficiency: {metrics.get('area_efficiency', 'N/A'):.1%} ({metrics.get('area_rating', 'N/A')})")
                print(f"    • Obstacle Impact: {metrics.get('obstacle_efficiency', 'N/A'):.1%} ({metrics.get('obstacle_rating', 'N/A')})")
                if metrics.get('obstacle_count', 0) > 0:
                    print(f"    • Obstacles: {metrics.get('obstacle_count')} covering {metrics.get('total_obstacle_ratio', 0):.1%} of roof")
                print(f"    • Estimated Capacity Factor: {metrics.get('estimated_capacity_factor', 'N/A'):.1%}")
            
            # Print recommendations
            if 'recommendations' in solar and solar['recommendations']:
                print(f"  Recommendations:")
                for rec in solar['recommendations']:
                    print(f"    • {rec}")
            
            # Print warnings
            if 'warnings' in solar and solar['warnings']:
                print(f"  Warnings:")
                for warning in solar['warnings']:
                    print(f"    ⚠ {warning}")
        else:
            print("\nSolar Analysis: Not available")
        
        # Print enhanced angle optimization
        if 'angle_optimization' in result:
            opt = result['angle_optimization']
            print(f"\nOptimal Solar Panel Angles:")
            print(f"  Recommended Tilt: {opt.get('optimal_tilt', 'N/A')}°")
            print(f"  Recommended Azimuth: {opt.get('optimal_azimuth', 'N/A')}° (Due South)")
            if opt.get('efficiency_gain'):
                print(f"  Potential Efficiency Gain: {opt['efficiency_gain']}%")
            
            if 'theoretical_best' in opt:
                best = opt['theoretical_best']
                print(f"  Theoretical Best Combination: {best['tilt']}° tilt, {best['azimuth']}° azimuth (efficiency: {best['efficiency']:.1%})")
            
            if 'recommendations' in opt and opt['recommendations']:
                print(f"  Angle Recommendations:")
                for rec in opt['recommendations']:
                    print(f"    • {rec}")
        else:
            print("\nAngle Optimization: Not available")
        
        # Print solar panel grid analysis
        if 'panel_grid' in result and result['panel_grid']:
            grid = result['panel_grid']
            best_config = grid.get('best_configuration', {})
            portrait_config = grid.get('portrait_configuration', {})
            landscape_config = grid.get('landscape_configuration', {})
            
            print(f"\nSolar Panel Grid Analysis (Jinko Solar 550W):")
            print(f"  Best Configuration: {best_config.get('mode', 'N/A').title()}")
            print(f"  Panels Fitted: {best_config.get('panel_count', 0)}")
            print(f"  Panel Strings: {best_config.get('string_count', 0)}")
            print(f"  Total Power: {best_config.get('total_power', 0)}W ({best_config.get('total_power', 0)/1000:.1f}kW)")
            
            if 'comparison' in best_config:
                comp = best_config['comparison']
                print(f"  Comparison: Portrait({comp.get('portrait_panels', 0)}) vs Landscape({comp.get('landscape_panels', 0)})")
                print(f"  Reason: {comp.get('reason', 'N/A')}")
            
            if 'panel_dimensions_m' in best_config:
                dims = best_config['panel_dimensions_m']
                print(f"  Panel Orientation: {dims[0]:.3f}m x {dims[1]:.3f}m")
            
            if best_config.get('grid_spacing'):
                print(f"  Row Spacing: {best_config['grid_spacing']}px (anti-shading)")
            
            if best_config.get('azimuth_deviation') is not None:
                print(f"  Azimuth Deviation from South: {best_config['azimuth_deviation']:.1f}°")
            
            # Print string details
            if 'panel_strings' in best_config and best_config['panel_strings']:
                print(f"  String Configuration:")
                for i, string in enumerate(best_config['panel_strings']):
                    print(f"    String {i+1}: {string['panel_count']} panels, {string['total_power']}W")
        else:
            print("\nSolar Panel Grid: Not available")
        
        # Print facade filtering info
        if 'roof_type' in result:
            print(f"\nRoof Type: {result['roof_type']}")
            print(f"Facade Filtering Applied: {result.get('facade_filtering_applied', 'N/A')}")
            print(f"Facade Reduction Ratio: {result.get('facade_reduction_ratio', 'N/A'):.1%}")
        # Save the result image
        img_data = base64.b64decode(result.get('overlay_image', ''))
        
        # Determine the correct path based on current working directory
        import os
        if os.path.basename(os.getcwd()) == 'app':
            # Running from app directory - save to parent
            result_path = '../result.png'
            mask_path_prefix = '../mask_'
        else:
            # Running from parent directory - save to current
            result_path = 'result.png'
            mask_path_prefix = 'mask_'
            
        with open(result_path, 'wb') as f:
            f.write(img_data)
        print(f"Result image saved as {result_path}")
        
        # Save the roof mask image (NEW)
        if 'roof_mask_image' in result:
            roof_mask_data = base64.b64decode(result['roof_mask_image'])
            if os.path.basename(os.getcwd()) == 'app':
                roof_mask_path = '../roof_mask.png'
            else:
                roof_mask_path = 'roof_mask.png'
            with open(roof_mask_path, 'wb') as f:
                f.write(roof_mask_data)
            print(f"Roof mask image saved as {roof_mask_path}")
        else:
            print("No roof_mask_image field in response.")
        
        # Save the panel grid visualization (NEW)
        if 'panel_grid_image' in result and result['panel_grid_image']:
            grid_image_data = base64.b64decode(result['panel_grid_image'])
            if os.path.basename(os.getcwd()) == 'app':
                grid_image_path = '../panel_grid.png'
            else:
                grid_image_path = 'panel_grid.png'
            with open(grid_image_path, 'wb') as f:
                f.write(grid_image_data)
            print(f"Panel grid visualization saved as {grid_image_path}")
        else:
            print("No panel_grid_image field in response.")
        
        # Save all SAM masks
        if 'sam_masks' in result:
            for i, mask_b64 in enumerate(result['sam_masks']):
                mask_data = base64.b64decode(mask_b64)
                mask_path = f"{mask_path_prefix}{i}.png"
                with open(mask_path, "wb") as f:
                    f.write(mask_data)
            print(f"Saved {len(result['sam_masks'])} SAM masks as {mask_path_prefix}0.png, {mask_path_prefix}1.png, ...")
        else:
            print("No sam_masks field in response.")
    else:
        print(f"Error: {response.status_code}")
        try:
            print(response.json())
        except Exception:
            print(response.text)

if __name__ == "__main__":
    main()
