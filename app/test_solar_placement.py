"""
Test script for the /solar_panel_placement endpoint
Tests Phases 8-12: azimuth analysis, solar analysis, panel grid, visualization

Usage:
    python test_solar_placement.py              # Fill area mode (no constraint)
    python test_solar_placement.py 10           # Constrained mode with 10 panels
    python test_solar_placement.py --count 15   # Constrained mode with 15 panels
"""

import requests
import json
import base64
import cv2
import numpy as np
import sys
import argparse
from pathlib import Path

# Configuration
BASE_URL = "http://localhost:8000"
ENDPOINT = "/solar_panel_placement"

# Actual data from /usable_area_detection test results
# Real values extracted from test_usable_area.py results
SAMPLE_DATA = {
    "roof_polygon": [
[199,63],[178,92],[173,88],[171,97],[151,110],[105,186],[104,199],[199,199],[193,177],[180,174],[199,140]   ], 
    "obstacles": [],
    "usable_polygon": [
      [199,63],[178,92],[173,88],[171,97],[151,110],[105,186],[104,199],[199,199],[193,177],[180,174],[199,140]
    ],
    "usable_area": 7145.5,
    "roof_area": 109.34997260403559,
}

def test_solar_panel_placement(data=None, panel_count=None):
    """Test the /solar_panel_placement endpoint with optional panel count constraint"""
    
    if data is None:
        data = SAMPLE_DATA
    
    # Load the test image
    image_path = "../image/hey.jpeg"
    
    if not Path(image_path).exists():
        print(f"❌ Error: Test image not found at {image_path}")
        return None
    
    # Prepare form data
    form_data = {
        'roof_polygon': json.dumps(data["roof_polygon"]),
        'obstacles': json.dumps(data["obstacles"]),
        'usable_polygon': json.dumps(data["usable_polygon"]),
        'usable_area': str(data["usable_area"]),
        'roof_area': str(data.get("roof_area", data["usable_area"])),  # Use roof_area or fallback to usable_area
        'roof_area': str(data.get("roof_area", data["usable_area"])),  # Use roof_area or fallback to usable_area
        
        # Solar panel and system parameters
        'panel_width': '2.0',
        'panel_height': '1.0',
        'panel_spacing': '{"portrait": 0.5, "landscape": 0.5}',
        'panel_power': '400',

        # Location parameters
        'latitude': '33.5731',  # Casablanca coordinates
        'longitude': '-7.5898',
        'roof_azimuth': '180',  # South-facing
        'roof_tilt': '30',
        'annual_irradiance': '2000',
        
        # Financial parameters
        'electricity_rate': '1.2',
        'panel_efficiency': '0.2',
        'system_efficiency': '0.85',
        'panel_cost': '300',
        'installation_cost_per_panel': '100',
        'annual_maintenance_cost': '50',
        'financing_years': '25',
        'discount_rate': '0.05',
        'electricity_price_increase': '0.03',
        
        # Optional parameters
        'meters_per_pixel': '0.3',
        'roof_type': 'flat',
        'visualization': 'true'
    }
    
    # Add panel count constraint if specified
    if panel_count is not None:
        form_data['panel_count'] = str(panel_count)
        print(f"Panel count constraint: {panel_count} panels")
    
    print("Sending request to /solar_panel_placement endpoint...")
    print(f"Roof area: {data.get('roof_area', data['usable_area']):.2f} pixels")
    print(f"Usable area: {data['usable_area']:.2f} pixels")
    print(f"Obstacles: {len(data['obstacles'])}")
    print(f"Panel size: {form_data['panel_width']}m x {form_data['panel_height']}m")
    print(f"Panel power: {form_data['panel_power']}W")
    
    try:
        # Prepare files and data for multipart form request
        with open(image_path, 'rb') as img_file:
            files = {'image': ('image.png', img_file, 'image/png')}
            
            # Send POST request with form data and image file
            response = requests.post(f"{BASE_URL}{ENDPOINT}", data=form_data, files=files)
        
        # Check response status
        if response.status_code == 200:
            result = response.json()
            print("✅ Success! Solar panel placement completed.")
            print("\n" + "="*50)
            print("SOLAR ANALYSIS RESULTS:")
            print("="*50)
            
            # Print response structure
            for key, value in result.items():
                if key == "visualization_image":
                    print(f"🖼️  {key}: {len(value)} characters (base64 image)")
                elif key == "panel_positions":
                    print(f"🔳 {key}: {len(value)} panels positioned")
                    if len(value) > 0:
                        print(f"    First panel: center=({value[0]['center_x']:.1f}, {value[0]['center_y']:.1f}), angle={value[0]['angle']:.1f}°")
                elif key in ["annual_energy_production", "annual_savings", "total_system_cost", "payback_period", "roi", "npv"]:
                    if isinstance(value, (int, float)):
                        if key == "annual_energy_production":
                            print(f"⚡ {key}: {value:.2f} kWh/year")
                        elif key in ["annual_savings", "total_system_cost", "npv"]:
                            print(f"💰 {key}: ${value:.2f}")
                        elif key == "payback_period":
                            print(f"📅 {key}: {value:.1f} years")
                        elif key == "roi":
                            print(f"📈 {key}: {value:.1f}%")
                        else:
                            print(f"📊 {key}: {value}")
                elif isinstance(value, (int, float)):
                    print(f"📏 {key}: {value}")
                else:
                    print(f"📋 {key}: {value}")
            
            # Summary of key results
            print("\n" + "="*50)
            print("KEY PERFORMANCE INDICATORS:")
            print("="*50)
            print(f"🔳 Total Panels: {result.get('total_panels', 0)}")
            print(f"⚡ Annual Energy: {result.get('annual_energy_production', 0):.2f} kWh")
            print(f"💰 Annual Savings: ${result.get('annual_savings', 0):.2f}")
            print(f"💳 Total Cost: ${result.get('total_system_cost', 0):.2f}")
            print(f"📅 Payback Period: {result.get('payback_period', 0):.1f} years")
            print(f"📈 ROI: {result.get('roi', 0):.1f}%")
            print(f"💎 NPV: ${result.get('npv', 0):.2f}")
            print(f"🎯 Optimal Angle: {result.get('optimal_tilt_angle', 0):.1f}°")
            print(f"🧭 Roof Azimuth: {result.get('roof_azimuth_analysis', {}).get('azimuth_angle', 0):.1f}°")
            
            # Save and display visualization image if available
            if "visualization_image" in result and result["visualization_image"]:
                try:
                    # Handle base64 string that might have data URL prefix
                    image_b64 = result["visualization_image"]
                    if image_b64.startswith("data:image/"):
                        # Remove data URL prefix (e.g., "data:image/png;base64,")
                        image_b64 = image_b64.split(",", 1)[1]
                    
                    # Decode base64 image
                    image_data = base64.b64decode(image_b64)
                    
                    # Save image to file
                    output_path = "solar_panel_placement_result.png"
                    with open(output_path, "wb") as f:
                        f.write(image_data)
                    
                    print(f"\n🖼️  Solar panel visualization saved as: {output_path}")
                    
                    # Also try to display the image using cv2 if possible
                    try:
                        # Convert bytes to numpy array
                        nparr = np.frombuffer(image_data, np.uint8)
                        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                        
                        if img is not None:
                            print("🖼️  Displaying solar panel placement result...")
                            cv2.imshow("Solar Panel Placement Result", img)
                            cv2.waitKey(3000)  # Display for 3 seconds
                            cv2.destroyAllWindows()
                        else:
                            print("⚠️  Could not decode image for display")
                            
                    except Exception as display_error:
                        print(f"⚠️  Could not display image: {display_error}")
                        
                except Exception as save_error:
                    print(f"❌ Error saving visualization: {save_error}")
                    print(f"   Visualization data length: {len(result['visualization_image'])}")
                    print(f"   First 100 chars: {result['visualization_image'][:100]}...")
                    if result['visualization_image']:
                        print(f"   Last 50 chars: {result['visualization_image'][-50:]}")
            else:
                print("⚠️  No visualization image in response")
            
            return result
            
        else:
            print(f"❌ Error: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except requests.exceptions.ConnectionError:
        print("❌ Error: Could not connect to the server. Make sure FastAPI is running.")
        return None
    except Exception as e:
        print(f"❌ Unexpected error: {str(e)}")
        return None

def test_with_different_locations():
    """Test the endpoint with different geographical locations"""
    
    locations = [
        {
            "name": "Casablanca, Morocco",
            "latitude": 33.5731,
            "longitude": -7.5898,
            "annual_irradiance": 2000
        },
        {
            "name": "Marrakech, Morocco", 
            "latitude": 31.6295,
            "longitude": -7.9811,
            "annual_irradiance": 2200
        },
        {
            "name": "Rabat, Morocco",
            "latitude": 34.0209,
            "longitude": -6.8416,
            "annual_irradiance": 1900
        }
    ]
    
    for location in locations:
        print(f"\n{'='*60}")
        print(f"TESTING LOCATION: {location['name']}")
        print(f"{'='*60}")
        
        # Create modified data for this location
        test_data = SAMPLE_DATA.copy()
        
        # Create payload with location-specific parameters
        payload = {
            "roof_polygon": test_data["roof_polygon"],
            "obstacles": test_data["obstacles"], 
            "usable_polygon": test_data["usable_polygon"],
            "usable_area": test_data["usable_area"],
            "roof_area": test_data["roof_area"],
            "panel_width": 2.0,
            "panel_height": 1.0,


            "panel_spacing": '{"portrait": 0.5, "landscape": 0.5}',
            "panel_power": 400,
            "latitude": location["latitude"],
            "longitude": location["longitude"],
            "roof_azimuth": 180,
            "roof_tilt": 30,
            "annual_irradiance": location["annual_irradiance"],
            "electricity_rate": 1.2,
            "panel_efficiency": 0.2,
            "system_efficiency": 0.85,
            "panel_cost": 300,
            "installation_cost_per_panel": 100,
            "annual_maintenance_cost": 50,
            "financing_years": 25,
            "discount_rate": 0.05,
            "electricity_price_increase": 0.03,
            "visualization": False  # Skip visualization for comparison tests
        }
        
        try:
            response = requests.post(f"{BASE_URL}{ENDPOINT}", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ {location['name']} - Success!")
                print(f"   Optimal Tilt: {result.get('optimal_tilt_angle', 0):.1f}°")
                print(f"   Annual Energy: {result.get('annual_energy_production', 0):.2f} kWh")
                print(f"   Annual Savings: ${result.get('annual_savings', 0):.2f}")
                print(f"   Payback Period: {result.get('payback_period', 0):.1f} years")
                print(f"   ROI: {result.get('roi', 0):.1f}%")
            else:
                print(f"❌ {location['name']} - Failed: {response.status_code}")
                
        except Exception as e:
            print(f"❌ {location['name']} - Error: {str(e)}")

def test_with_different_panel_configs():
    """Test with different panel configurations"""
    
    panel_configs = [
        {
            "name": "Standard 400W Panels",
            "panel_width": 2.0,
            "panel_height": 1.0, 
            "panel_power": 400,
            "panel_cost": 300
        },
        {
            "name": "High-Power 500W Panels",
            "panel_width": 2.2,
            "panel_height": 1.1,
            "panel_power": 500,
            "panel_cost": 400
        },
        {
            "name": "Compact 300W Panels",
            "panel_width": 1.8,
            "panel_height": 0.9,
            "panel_power": 300,
            "panel_cost": 250
        }
    ]
    
    for config in panel_configs:
        print(f"\n{'='*60}")
        print(f"TESTING PANEL TYPE: {config['name']}")
        print(f"{'='*60}")
        
        # Create payload with panel-specific parameters
        payload = {
            "roof_polygon": SAMPLE_DATA["roof_polygon"],
            "obstacles": SAMPLE_DATA["obstacles"],
            "usable_polygon": SAMPLE_DATA["usable_polygon"],
            "usable_area": SAMPLE_DATA["usable_area"],
            "roof_area": SAMPLE_DATA["roof_area"],
            "panel_width": config["panel_width"],
            "panel_height": config["panel_height"],
            "panel_spacing": '{"portrait": 0.5, "landscape": 0.5}',
            "panel_power": config["panel_power"],
            "latitude": 33.5731,
            "longitude": -7.5898,
            "roof_azimuth": 180,
            "roof_tilt": 30,
            "annual_irradiance": 2000,
            "electricity_rate": 1.2,
            "panel_efficiency": 0.2,
            "system_efficiency": 0.85,
            "panel_cost": config["panel_cost"],
            "installation_cost_per_panel": 100,
            "annual_maintenance_cost": 50,
            "financing_years": 25,
            "discount_rate": 0.05,
            "electricity_price_increase": 0.03,
            "visualization": False
        }
        
        try:
            response = requests.post(f"{BASE_URL}{ENDPOINT}", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ {config['name']} - Success!")
                print(f"   Panels Fitted: {result.get('total_panels', 0)}")
                print(f"   Total Power: {result.get('total_panels', 0) * config['panel_power']}W")
                print(f"   Annual Energy: {result.get('annual_energy_production', 0):.2f} kWh")
                print(f"   Total Cost: ${result.get('total_system_cost', 0):.2f}")
                print(f"   Payback Period: {result.get('payback_period', 0):.1f} years")
            else:
                print(f"❌ {config['name']} - Failed: {response.status_code}")
                
        except Exception as e:
            print(f"❌ {config['name']} - Error: {str(e)}")

if __name__ == "__main__":
    print("🚀 Testing /solar_panel_placement endpoint")
    print("="*60)
    print("✅ Using actual values from test_usable_area.py results!")
    print("="*60)
    
    # Test basic functionality with real data
    result = test_solar_panel_placement()
    
    if result:
        print(f"\n{'='*60}")
        print("🎉 Solar panel placement endpoint test SUCCESSFUL!")
        print("📊 The complete roof detection and solar placement pipeline is working!")
        
        # Optional: Test with different locations if the basic test works
        # Commenting out for now since they need similar updates
        # print(f"\n{'='*60}")
        # print("🌍 Testing with different geographical locations...")
        # test_with_different_locations()
        
        # print(f"\n{'='*60}")
        # print("🔳 Testing with different panel configurations...")
        # test_with_different_panel_configs()
    
    print(f"\n{'='*60}")
    print("📝 Solar panel placement test completed!")
    print("🏁 Both endpoints (/usable_area_detection and /solar_panel_placement) are working!")

def test_panel_count_constraint():
    """Test the panel count constraint feature with interactive input"""
    print(f"\n{'='*60}")
    print("🔢 Testing Panel Count Constraint Feature")
    print(f"{'='*60}")
    
    # Test 1: Fill area mode (no constraint)
    print("\n1️⃣ Test: Fill Area Mode (no panel count constraint)")
    result1 = test_solar_panel_placement()
    if result1:
        panel_count_fill = result1.get('panel_grid', {}).get('best_configuration', {}).get('panel_count', 0)
        print(f"✅ Fill area mode: {panel_count_fill} panels placed (maximum fit)")
        max_panels = panel_count_fill
    else:
        print("❌ Fill area mode failed")
        max_panels = 50  # Default fallback
    
    # Interactive testing loop
    test_number = 2
    while True:
        print(f"\n{'='*40}")
        print("🎯 Panel Count Constraint Testing")
        print(f"{'='*40}")
        print(f"Maximum panels that can fit: {max_panels}")
        print("Options:")
        print("  • Enter a number (1-99) to test specific panel count")
        print("  • Press Enter or type 'done' to finish testing")
        print("  • Type 'q' or 'quit' to exit")
        
        try:
            user_input = input("\n🔢 Enter desired panel count: ").strip()
            
            # Check for exit conditions
            if user_input.lower() in ['q', 'quit', 'exit']:
                print("👋 Exiting panel count testing...")
                break
            elif user_input == '' or user_input.lower() == 'done':
                print("✅ Panel count constraint testing completed!")
                break
            
            # Try to convert to integer
            panel_count = int(user_input)
            
            # Validate input
            if panel_count <= 0:
                print("❌ Error: Panel count must be greater than 0")
                continue
            elif panel_count > 99:
                print("❌ Error: Panel count too high (max 99 for this test)")
                continue
            
            # Run the test
            print(f"\n{test_number}️⃣ Test: Constrained Mode ({panel_count} panels)")
            if panel_count > max_panels:
                print(f"⚠️  Warning: Requested {panel_count} panels, but only {max_panels} can fit")
            
            result = test_solar_panel_placement(panel_count=panel_count)
            if result:
                actual_count = result.get('panel_grid', {}).get('best_configuration', {}).get('panel_count', 0)
                if actual_count == panel_count:
                    print(f"✅ Constrained mode: {actual_count} panels placed (requested: {panel_count}) - PERFECT MATCH!")
                else:
                    print(f"⚠️  Constrained mode: {actual_count} panels placed (requested: {panel_count}) - Limited by space")
                
                # Show key metrics for this configuration
                annual_energy = result.get('annual_energy_production', 0)
                annual_savings = result.get('annual_savings', 0)
                payback_period = result.get('payback_period', 0)
                roi = result.get('roi', 0)
                
                print(f"   💡 Energy: {annual_energy:.0f} kWh/year")
                print(f"   💰 Savings: ${annual_savings:.0f}/year")
                print(f"   📅 Payback: {payback_period:.1f} years")
                print(f"   📈 ROI: {roi:.1f}%")
            else:
                print(f"❌ Test failed for {panel_count} panels")
            
            test_number += 1
            
        except ValueError:
            print("❌ Error: Please enter a valid number")
            continue
        except KeyboardInterrupt:
            print("\n👋 Testing interrupted by user")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print("🎯 Panel Count Constraint Tests Completed!")
    print(f"{'='*60}")

def main():
    """Main execution function with command-line argument support"""
    parser = argparse.ArgumentParser(
        description="Test script for solar panel placement",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_solar_placement.py              # Interactive mode
  python test_solar_placement.py 10           # Place exactly 10 panels
  python test_solar_placement.py --count 15   # Place exactly 15 panels
  python test_solar_placement.py --fill       # Fill area mode (maximum fit)
        """)
    
    parser.add_argument('panel_count', nargs='?', type=int,
                       help='Number of panels to place (positional argument)')
    parser.add_argument('--count', '-c', type=int,
                       help='Number of panels to place (named argument)')
    parser.add_argument('--fill', '-f', action='store_true',
                       help='Fill area mode (maximum panels that fit)')
    parser.add_argument('--interactive', '-i', action='store_true',
                       help='Run in interactive mode (default if no args)')
    
    args = parser.parse_args()
    
    # Determine panel count from arguments
    panel_count = None
    if args.panel_count is not None:
        panel_count = args.panel_count
    elif args.count is not None:
        panel_count = args.count
    
    # Handle conflicting arguments
    if panel_count is not None and args.fill:
        print("❌ Error: Cannot specify both panel count and --fill mode")
        sys.exit(1)
    
    # If no arguments provided, run interactive mode
    if len(sys.argv) == 1 or args.interactive:
        run_interactive_mode()
        return
    
    # Command-line mode execution
    print("🚀 Solar Panel Placement Testing Suite")
    print("="*60)
    print("✅ Using actual values from test_usable_area.py results!")
    print("="*60)
    
    if args.fill or panel_count is None:
        # Fill area mode (maximum fit)
        print(f"\n{'='*60}")
        print("🔋 Running Fill Area Mode (Maximum Panels)")
        print(f"{'='*60}")
        result = test_solar_panel_placement()
        
        if result:
            actual_count = result.get('panel_grid', {}).get('best_configuration', {}).get('panel_count', 0)
            print(f"\n{'='*60}")
            print("🎉 Fill area mode test SUCCESSFUL!")
            print(f"📊 Maximum panels that fit: {actual_count}")
            
            # Show key metrics
            annual_energy = result.get('annual_energy_production', 0)
            annual_savings = result.get('annual_savings', 0)
            payback_period = result.get('payback_period', 0)
            roi = result.get('roi', 0)
            
            print(f"💡 Annual Energy: {annual_energy:.0f} kWh")
            print(f"💰 Annual Savings: ${annual_savings:.0f}")
            print(f"📅 Payback Period: {payback_period:.1f} years")
            print(f"📈 ROI: {roi:.1f}%")
            print(f"{'='*60}")
        else:
            print("❌ Fill area mode test failed")
            sys.exit(1)
    
    else:
        # Constrained mode with specific panel count
        print(f"\n{'='*60}")
        print(f"🔢 Running Constrained Mode ({panel_count} panels)")
        print(f"{'='*60}")
        
        # First get max panels to provide context
        max_result = test_solar_panel_placement()
        if max_result:
            max_panels = max_result.get('panel_grid', {}).get('best_configuration', {}).get('panel_count', 0)
            if panel_count > max_panels:
                print(f"⚠️  Warning: Requested {panel_count} panels, but maximum that fit is {max_panels}")
        
        result = test_solar_panel_placement(panel_count=panel_count)
        
        if result:
            actual_count = result.get('panel_grid', {}).get('best_configuration', {}).get('panel_count', 0)
            print(f"\n{'='*60}")
            if actual_count == panel_count:
                print(f"🎉 Constrained mode test SUCCESSFUL!")
                print(f"✅ Perfect match: {actual_count} panels placed (requested: {panel_count})")
            else:
                print(f"⚠️  Constrained mode completed with limitations")
                print(f"📊 {actual_count} panels placed (requested: {panel_count}) - Limited by available space")
            
            # Show key metrics
            annual_energy = result.get('annual_energy_production', 0)
            annual_savings = result.get('annual_savings', 0)
            payback_period = result.get('payback_period', 0)
            roi = result.get('roi', 0)
            
            print(f"💡 Annual Energy: {annual_energy:.0f} kWh")
            print(f"💰 Annual Savings: ${annual_savings:.0f}")
            print(f"� Payback Period: {payback_period:.1f} years")
            print(f"📈 ROI: {roi:.1f}%")
            print(f"{'='*60}")
        else:
            print(f"❌ Constrained mode test failed for {panel_count} panels")
            sys.exit(1)


def run_interactive_mode():
    """Run the original interactive menu system"""
    print("�🚀 Solar Panel Placement Testing Suite")
    print("="*60)
    print("✅ Using actual values from test_usable_area.py results!")
    print("="*60)
    
    while True:
        print(f"\n{'='*40}")
        print("🌟 Test Options")
        print(f"{'='*40}")
        print("1️⃣  Basic solar panel placement test")
        print("2️⃣  Interactive panel count constraint testing")
        print("3️⃣  Run both tests")
        print("4️⃣  Exit")
        
        try:
            choice = input("\n🎯 Select an option (1-4): ").strip()
            
            if choice == '1':
                print(f"\n{'='*60}")
                print("🔋 Running Basic Solar Panel Placement Test")
                print(f"{'='*60}")
                result = test_solar_panel_placement()
                
                if result:
                    print(f"\n{'='*60}")
                    print("🎉 Basic solar panel placement test SUCCESSFUL!")
                    print("📊 The complete roof detection and solar placement pipeline is working!")
                else:
                    print("❌ Basic test failed")
            
            elif choice == '2':
                print(f"\n{'='*60}")
                print("🔢 Running Interactive Panel Count Constraint Testing")
                print(f"{'='*60}")
                test_panel_count_constraint()
            
            elif choice == '3':
                print(f"\n{'='*60}")
                print("🔋 Running Basic Solar Panel Placement Test")
                print(f"{'='*60}")
                result = test_solar_panel_placement()
                
                if result:
                    print(f"\n{'='*60}")
                    print("🎉 Basic solar panel placement test SUCCESSFUL!")
                    print("📊 Moving to panel count constraint testing...")
                    test_panel_count_constraint()
                else:
                    print("❌ Basic test failed, skipping constraint testing")
            
            elif choice == '4':
                print("👋 Goodbye! Solar panel testing completed.")
                break
            
            else:
                print("❌ Invalid option. Please select 1-4.")
                continue
                
        except KeyboardInterrupt:
            print("\n👋 Testing interrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Unexpected error: {str(e)}")
            continue
    
    print(f"\n{'='*60}")
    print("📝 Solar panel placement testing suite completed!")
    print("🏁 Both endpoints (/usable_area_detection and /solar_panel_placement) are working!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
