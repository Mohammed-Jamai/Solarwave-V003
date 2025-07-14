# Trac-X: AI-Powered Solar Panel Placement System

A comprehensive FastAPI-based system for roof detection and optimal solar panel placement using SAM (Segment Anything Model) for satellite and aerial imagery.

## 🚀 Features

### Core Functionality
- **Advanced Roof Detection**: Uses SAM for precise building segmentation
- **Facade Filtering**: Automatically removes building facades to focus on usable roof area
- **Obstacle Detection**: Identifies and classifies roof obstacles (vents, HVAC units, etc.)
- **Solar Panel Optimization**: Calculates optimal panel placement with real-world scaling

### Solar Analysis
- **Building Orientation Analysis**: Determines azimuth angle using PCA on roof masks
- **Solar Suitability Assessment**: Comprehensive efficiency analysis considering:
  - Azimuth deviation from south
  - Roof type (flat vs tilted)
  - Available area and obstacles
  - Shading optimization
- **Panel Grid Generation**: Creates optimized panel layouts with:
  - Portrait vs landscape orientation comparison
  - String-based panel grouping
  - Anti-shading row spacing
  - Real-world panel dimensions (Jinko Solar 550W)

### Performance Optimizations
- **Fast Grid Generation**: Optimized algorithm for rapid panel placement (< 5ms)
- **Efficient Collision Detection**: Point-based checks instead of polygon operations
- **Reduced Image Processing**: Smaller preprocessing for faster SAM inference
- **Simplified Spacing Calculations**: Fast row spacing without complex shadow geometry

## 📋 Requirements

```txt
fastapi
uvicorn
numpy
opencv-python
torch
torchvision
segment-anything
shapely
Pillow
requests
```

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone https://github.com/Mohammed-Jamai/Trac-X.git
cd Trac-X
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Download SAM model**:
Download the SAM ViT-H model checkpoint:
```bash
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
```

## 🚀 Usage

### Start the API Server
```bash
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Test with Sample Image
```bash
cd app
python test_api.py --image ../image/roof2.png --roof-type flat --meters-per-pixel 0.2625
```

### API Parameters

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `image` | File | Satellite/aerial image | Required |
| `meters_per_pixel` | Float | Image scale for real-world measurements | None |
| `roof_type` | String | "flat" or "tilted" | "flat" |
| `region_coordinates` | JSON | Manual roof region selection | None |
| `roof_point_prompt` | JSON | SAM point prompts for roof | None |
| `obstacle_point_prompt` | JSON | SAM point prompts for obstacles | None |

## 📊 API Response

The system returns comprehensive analysis including:

```json
{
  "roof_polygon": [[x1,y1], [x2,y2], ...],
  "usable_polygon": [[x1,y1], [x2,y2], ...],
  "obstacles": [...],
  "azimuth_info": {
    "azimuth_angle": 180.0,
    "building_orientation": "S",
    "confidence": 0.85
  },
  "solar_analysis": {
    "optimal_for_solar": true,
    "efficiency_rating": "good",
    "overall_efficiency": 0.75,
    "recommendations": [...]
  },
  "panel_grid": {
    "best_configuration": {
      "panel_count": 112,
      "total_power": 61600,
      "string_count": 13,
      "mode": "landscape"
    }
  },
  "overlay_image": "base64_png",
  "panel_grid_image": "base64_png"
}
```

## 🏗️ Project Structure

```
Trac-X/
├── app/
│   ├── main.py                 # Main FastAPI application
│   ├── test_api.py            # API testing script
│   ├── facade_filter.py       # Advanced facade filtering
│   ├── simple_facade_filter.py # Fast facade filtering
│   └── ...
├── image/                     # Sample images
├── requirements.txt           # Dependencies
├── README.md                 # Documentation
└── .gitignore               # Git ignore rules
```

## 🔧 Key Components

### 1. SolarPanelGrid Class
High-performance panel placement algorithm:
- **Fast collision detection** using point sampling
- **Orientation optimization** (portrait vs landscape)
- **String-based grouping** for electrical configuration
- **Real-world scaling** with meters-per-pixel conversion

### 2. Building Orientation Analysis
- **PCA-based azimuth calculation** on roof masks
- **Southern face detection** for optimal solar orientation
- **Confidence scoring** based on building shape

### 3. Solar Suitability Assessment
- **Multi-factor efficiency calculation**
- **Azimuth, tilt, area, and obstacle analysis**
- **Detailed recommendations** for installation

## 📈 Performance

- **Grid Generation**: < 5ms for typical roof
- **Visualization**: < 1ms
- **Total Processing**: ~2-3 seconds (including SAM inference)

## 🎯 Use Cases

- **Solar Installation Planning**: Generate installation-ready panel layouts
- **Energy Assessment**: Calculate potential solar capacity
- **Roof Analysis**: Comprehensive roof condition evaluation
- **Automated Quotes**: Generate technical specifications for solar projects

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test with various roof types
5. Submit a pull request

## 📄 License

This project is private and proprietary.

## 👨‍💻 Author

**Mohammed Jamai**
- GitHub: [@Mohammed-Jamai](https://github.com/Mohammed-Jamai)

## 🔮 Future Enhancements

- [ ] Integration with satellite image APIs
- [ ] Advanced shading simulation
- [ ] Economic analysis and ROI calculations
- [ ] 3D roof modeling
- [ ] Multi-building processing
- [ ] Mobile app interface

---

*Built with ❤️ using FastAPI, SAM, and OpenCV*
