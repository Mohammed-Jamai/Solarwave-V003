from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.responses import JSONResponse
import numpy as np
import cv2
import base64
import json
import os
from typing import Optional, List, Dict
import logging
import torch
from segment_anything import sam_model_registry, SamPredictor
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from facade_filter import FacadeFilter, apply_facade_filter_to_sam_mask
from simple_facade_filter import simple_facade_filter
import math
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Image Processing API",
    description="API for processing images and detecting contours with facade filtering",
    version="1.0.0"
)

# Initialize facade filter
facade_filter = FacadeFilter(
    pattern_threshold=0.5,  # Moderate sensitivity
    min_roof_area=100,      # Allow smaller roof segments
    texture_window_size=20  # Balanced texture analysis
)

# ────────────────────────────────────────────────────────────
# POINT PROMPT PARSING
# ────────────────────────────────────────────────────────────
def parse_point_prompts(point_str: Optional[str]) -> Optional[np.ndarray]:
    if not point_str:
        return None
    try:
        pts = json.loads(point_str)
        arr = np.array(pts, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[1] != 2:
            return None
        return arr
    except Exception:
        return None

def parse_label_prompts(label_str: Optional[str], n_points: int) -> Optional[np.ndarray]:
    if not label_str:
        return None
    try:
        labels = json.loads(label_str)
        arr = np.array(labels, dtype=int)
        if arr.ndim == 0:
            arr = arr[None]
        if arr.shape[0] != n_points:
            return None
        return arr
    except Exception:
        return None

SAM_CHECKPOINT = "../sam_vit_h_4b8939.pth"
SAM_TYPE = "vit_h"
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 SAM Model device: {device}")  # Show device info for debugging
sam = sam_model_registry[SAM_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(device)
predictor = SamPredictor(sam)

# ────────────────────────────────────────────────────────────
# PREPROCESSING
# ────────────────────────────────────────────────────────────
def preprocess_image(img: np.ndarray, max_size: int = 1024) -> np.ndarray:  # Full resolution (1024px max)
    # Resize to smaller size for faster processing
    h, w = img.shape[:2]
    scale = min(max_size / max(h, w), 1.0)
    if scale < 1.0:
        new_h, new_w = int(h * scale), int(w * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    # CLAHE
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    # Sharpening
    kernel = np.array([[0, -1, 0], [-1, 5,-1], [0, -1, 0]])
    img = cv2.filter2D(img, -1, kernel)
    return img

def generate_sam_prompts(
    img: np.ndarray,
    region_coordinates: Optional[str],
    roof_point_prompt: Optional[str] = None,
    roof_point_label: Optional[str] = None
) -> tuple:
    h, w = img.shape[:2]
    # Priority: explicit point prompt > region > default center
    if roof_point_prompt:
        pts = parse_point_prompts(roof_point_prompt)
        if pts is not None:
            labels = parse_label_prompts(roof_point_label, len(pts))
            if labels is None:
                labels = np.ones(len(pts), dtype=int)
            return pts, labels
    if region_coordinates:
        try:
            coords = json.loads(region_coordinates)
            coords_np = np.array(coords)
            input_points = np.array(coords_np)
            input_labels = np.ones(len(coords_np), dtype=int)
            return input_points, input_labels
        except Exception:
            pass
    center = np.array([[w // 2, h // 2]])
    return center, np.array([1])

def mask_overlap_with_region(mask: np.ndarray, region: np.ndarray) -> float:
    # region: Nx2 array of pixel coordinates (polygon)
    region_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.fillPoly(region_mask, [region.astype(np.int32)], 1)
    overlap = np.logical_and(mask > 0, region_mask > 0).sum()
    return overlap / (np.sum(mask > 0) + 1e-6)

def select_roof_mask_with_debug(masks: np.ndarray, img_shape: tuple, region_coordinates: Optional[str]):
    h, w = img_shape[:2]
    debug_scores = []
    # Use region polygon if available
    if region_coordinates:
        try:
            coords = np.array(json.loads(region_coordinates))
        except Exception:
            coords = None
    else:
        coords = None
    if coords is not None:
        overlaps = [mask_overlap_with_region(mask, coords) for mask in masks]
        for i, overlap in enumerate(overlaps):
            debug_scores.append({"mask_index": i, "score": overlap, "reason": "region overlap"})
        best_idx = int(np.argmax(overlaps))
        return best_idx, debug_scores
    # Fallback: use best-practices scoring
    scores = [mask_score_best_practices(mask, img_shape) for mask in masks]
    for i, score in enumerate(scores):
        debug_scores.append({"mask_index": i, "score": score, "reason": "roof scoring"})
    best_idx = int(np.argmax(scores))
    return best_idx, debug_scores

def mask_score_best_practices(mask: np.ndarray, img_shape: tuple) -> float:
    area = np.sum(mask)
    if area == 0:
        return 0
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    compactness = (4 * np.pi * area) / (peri ** 2 + 1e-6)
    x, y, w, h = cv2.boundingRect(cnt)
    aspect = min(w, h) / max(w, h)
    # Penalize masks touching border
    border_penalty = 1.0
    img_h, img_w = img_shape[:2]
    border_margin = int(0.04 * max(img_w, img_h))  # 4% of image size
    if x <= border_margin or y <= border_margin or x + w >= img_w - border_margin or y + h >= img_h - border_margin:
        border_penalty = 0.01
    # Prefer largest mask near center
    cx, cy = x + w/2, y + h/2
    dist_to_center = np.sqrt((cx - img_w/2)**2 + (cy - img_h/2)**2)
    center_score = 1.0 - (dist_to_center / (0.5 * max(img_w, img_h)))
    # Emphasize area and center preference
    return area * center_score * compactness * aspect * border_penalty

def filter_sam_masks_best(masks: np.ndarray, img_shape: tuple) -> int:
    scores = [mask_score_best_practices(mask, img_shape) for mask in masks]
    best_idx = int(np.argmax(scores))
    return best_idx

def post_filter_polygon(poly: List[List[int]], img_shape: tuple, aspect_thresh: float = 0.05, border_margin: int = 0) -> bool:
    # Remove polygons with extreme aspect ratio or near border
    if not poly or len(poly) < 3:
        logger.info("Polygon rejected: too few points.")
        return False
    poly_np = np.array(poly)
    x, y, w, h = cv2.boundingRect(poly_np)
    aspect = min(w, h) / max(w, h)
    if aspect < aspect_thresh:
        logger.info(f"Polygon rejected: aspect ratio {aspect:.3f} < {aspect_thresh}")
        return False
    img_h, img_w = img_shape[:2]
    # Use a larger default border margin (4% of image size)
    margin = border_margin if border_margin > 0 else int(0.04 * max(img_w, img_h))
    if x <= margin or y <= margin or x + w >= img_w - margin or y + h >= img_h - margin:
        logger.info(f"Polygon rejected: touches border (margin {margin})")
        return False
    return True

# ────────────────────────────────────────────────────────────
# MASK FILTERING & ROOF SELECTION
# ────────────────────────────────────────────────────────────
def mask_compactness(mask: np.ndarray) -> float:
    area = np.sum(mask)
    if area == 0:
        return 0
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    if peri == 0:
        return 0
    # Compactness: area / (perimeter^2 / 4pi), aspect ratio penalty
    compactness = (4 * np.pi * area) / (peri ** 2)
    x, y, w, h = cv2.boundingRect(cnt)
    aspect = min(w, h) / max(w, h)
    return area * compactness * aspect

def filter_sam_masks(masks: np.ndarray) -> int:
    # Return index of best mask
    scores = [mask_compactness(mask) for mask in masks]
    best_idx = int(np.argmax(scores))
    return best_idx

# ────────────────────────────────────────────────────────────
# CONTOUR & POLYGON EXTRACTION
# ────────────────────────────────────────────────────────────
def extract_roof_polygon(mask: np.ndarray) -> List[List[int]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    epsilon = 0.01 * peri
    poly = cv2.approxPolyDP(cnt, epsilon, True)
    return poly.reshape(-1, 2).tolist()

# ────────────────────────────────────────────────────────────
# OBSTACLE DETECTION
# ────────────────────────────────────────────────────────────
def extract_obstacles(masks: np.ndarray, roof_mask: np.ndarray, roof_area: float) -> List[Dict]:
    obstacles = []
    for i, mask in enumerate(masks):
        # Skip if this is the roof mask
        if np.array_equal(mask, roof_mask):
            continue
        # Overlap with roof
        overlap = np.logical_and(mask, roof_mask).sum() / (np.sum(mask) + 1e-6)
        area = np.sum(mask)
        area_ratio = area / (roof_area + 1e-6)
        # Debug logging for mask filtering
        logger.info(f"Obstacle mask {i}: overlap={overlap:.3f}, area_ratio={area_ratio:.3f}")
        # Check if mask is nearly identical to roof mask (more lenient)
        roof_overlap = np.logical_and(mask, roof_mask).sum() / (np.sum(roof_mask) + 1e-6)
        if roof_overlap > 0.85:  # More lenient than 0.95
            logger.info(f"Mask {i} rejected: too similar to roof mask (roof_overlap={roof_overlap:.3f})")
            continue
        # More lenient thresholds to catch real obstacles
        if overlap < 0.3:  # 30% overlap required
            logger.info(f"Mask {i} rejected: overlap too low ({overlap:.3f})")
            continue
        if area_ratio < 0.0005:  # Very small threshold for tiny obstacles
            logger.info(f"Mask {i} rejected: area_ratio too small ({area_ratio:.4f})")
            continue
        if area_ratio > 0.5:  # Allow larger obstacles up to 50% of roof
            logger.info(f"Mask {i} rejected: area_ratio too large ({area_ratio:.4f})")
            continue
        # Optionally save mask for debugging
        try:
            import cv2
            cv2.imwrite(f"debug_obstacle_mask_{i}.png", (mask * 255).astype('uint8'))
        except Exception as e:
            logger.info(f"Could not save debug mask {i}: {e}")
        # Extract polygon
        poly = extract_roof_polygon(mask)
        if not poly:
            logger.info(f"Mask {i} rejected: no valid polygon")
            continue
        obs_type = classify_obstacle(area_ratio)
        obstacles.append({
            "polygon": poly,
            "type": obs_type,
            "area_ratio": float(area_ratio)
        })
    return obstacles

def classify_obstacle(area_ratio: float) -> str:
    if area_ratio < 0.03:
        return "small vent"
    elif area_ratio < 0.15:
        return "medium obstacle"
    else:
        return "large obstacle"

# ────────────────────────────────────────────────────────────
# AZIMUTH ANGLE CALCULATION
# ────────────────────────────────────────────────────────────
def calculate_building_azimuth_from_mask(mask: np.ndarray, image_orientation_deg: float = 180.0) -> Dict:
    """
    Calculate the azimuth angle of a building based on its binary mask (more accurate than polygon).
    
    Args:
        mask: Binary mask array where building pixels are 1 and background is 0
        image_orientation_deg: The orientation of the image in degrees (default 180° for south-facing)
    
    Returns:
        Dictionary containing azimuth information
    """
    if mask is None or np.sum(mask) < 10:  # Need at least 10 pixels
        return {
            "azimuth_angle": None,
            "building_orientation": "unknown",
            "confidence": 0.0,
            "method": "insufficient_mask_data"
        }
    
    try:
        # Method 1: Extract all building pixels for PCA analysis
        building_pixels = np.column_stack(np.where(mask > 0))  # Get (y, x) coordinates
        
        if len(building_pixels) < 10:
            return {
                "azimuth_angle": None,
                "building_orientation": "unknown", 
                "confidence": 0.0,
                "method": "insufficient_pixels"
            }
        
        # Convert to (x, y) format for consistency
        building_points = building_pixels[:, [1, 0]]  # Swap to (x, y)
        
        # Principal Component Analysis (PCA) to find main building axis
        center = np.mean(building_points, axis=0)
        centered_points = building_points - center
        
        # Calculate covariance matrix and eigenvectors
        cov_matrix = np.cov(centered_points.T)
        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        
        # The first eigenvector (largest eigenvalue) represents the main axis
        main_axis = eigenvectors[:, np.argmax(eigenvalues)]
        
        # Calculate angle of main axis relative to image coordinates
        angle_rad = np.arctan2(main_axis[1], main_axis[0])
        angle_deg = np.degrees(angle_rad)
        
        # Normalize angle to 0-360 degrees
        if angle_deg < 0:
            angle_deg += 360
        
        # Method 2: Minimum bounding rectangle for validation
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            rect = cv2.minAreaRect(largest_contour)
            rect_angle = rect[2]
            
            # Normalize rectangle angle
            if rect_angle < -45:
                rect_angle += 90
        else:
            rect_angle = 0
        
        # Convert image coordinate angle to geographic azimuth
        # Since image is oriented south (180°):
        geographic_azimuth = (90 - angle_deg + image_orientation_deg) % 360
        
        # ALWAYS RETURN SOUTHERN FACE: Add 180° to get opposite (southern) side
        southern_face_azimuth = (geographic_azimuth + 180) % 360
        
        # Calculate confidence based on eigenvalue ratio (how elongated the shape is)
        eigenvalue_ratio = eigenvalues[0] / eigenvalues[1] if eigenvalues[1] > 0 else 1.0
        aspect_ratio = np.sqrt(eigenvalue_ratio)
        
        # Confidence: higher for more elongated buildings, scaled 0-1
        confidence = min(1.0, max(0.0, (aspect_ratio - 1.0) / 3.0))
        
        # Determine cardinal direction
        def angle_to_direction(azimuth):
            directions = [
                (337.5, 22.5, "N"),   # North: 337.5° to 22.5°
                (22.5, 67.5, "NE"),  # Northeast: 22.5° to 67.5°
                (67.5, 112.5, "E"),  # East: 67.5° to 112.5°
                (112.5, 157.5, "SE"), # Southeast: 112.5° to 157.5°
                (157.5, 202.5, "S"),  # South: 157.5° to 202.5°
                (202.5, 247.5, "SW"), # Southwest: 202.5° to 247.5°
                (247.5, 292.5, "W"),  # West: 247.5° to 292.5°
                (292.5, 337.5, "NW")  # Northwest: 292.5° to 337.5°
            ]
            
            for start, end, direction in directions:
                if start > end:  # Handle wrap-around for North
                    if azimuth >= start or azimuth < end:
                        return direction
                elif start <= azimuth < end:
                    return direction
            return "N"  # Default fallback
        
        building_orientation = angle_to_direction(southern_face_azimuth)
        
        return {
            "azimuth_angle": round(southern_face_azimuth, 1),
            "building_orientation": building_orientation,
            "confidence": round(confidence, 3),
            "method": "mask_based_pca_southern_face",
            "raw_image_angle": round(angle_deg, 1),
            "aspect_ratio": round(aspect_ratio, 2),
            "rect_validation_angle": round(rect_angle, 1),
            "mask_pixels": len(building_points),
            "eigenvalue_ratio": round(eigenvalue_ratio, 3),
            "original_azimuth": round(geographic_azimuth, 1),  # Original direction before +180°
            "southern_face_azimuth": round(southern_face_azimuth, 1)  # Southern face direction
        }
        
    except Exception as e:
        logger.error(f"Error calculating azimuth from mask: {str(e)}")
        return {
            "azimuth_angle": None,
            "building_orientation": "error",
            "confidence": 0.0,
            "method": "mask_calculation_failed",
            "error": str(e)
        }

# ────────────────────────────────────────────────────────────
# PER-POINT OBSTACLE DETECTION
# ────────────────────────────────────────────────────────────
def detect_obstacles_per_point(
    predictor,
    obs_pts: np.ndarray,
    obs_labels: np.ndarray,
    roof_mask: np.ndarray,
    roof_area: float,
    img_shape: tuple,
    obstacle_debug: Optional[List] = None,
) -> List[Dict]:
    """Run one SAM call per obstacle point, clip masks to the roof,
    and pick the best mask using SAM's confidence scores."""
    obstacles: List[Dict] = []
    if obstacle_debug is None:
        obstacle_debug = []

    existing_obs_mask = np.zeros(img_shape[:2], dtype=np.uint8)

    for pt_idx in range(len(obs_pts)):
        single_pt = obs_pts[pt_idx : pt_idx + 1]
        single_label = obs_labels[pt_idx : pt_idx + 1]

        masks_3, scores_3, _ = predictor.predict(
            point_coords=single_pt,
            point_labels=single_label,
            multimask_output=True,
        )
        masks_3 = np.array(masks_3)

        sorted_indices = np.argsort(scores_3)[::-1]
        added = False

        for rank, mask_idx in enumerate(sorted_indices):
            mask = masks_3[mask_idx]
            mask = mask & (roof_mask > 0)

            area = int(np.sum(mask))
            if area == 0:
                continue

            area_ratio = area / roof_area if roof_area > 0 else 0

            roof_overlap = np.logical_and(mask, roof_mask).sum() / (np.sum(roof_mask) + 1e-6)
            if roof_overlap > 0.85:
                obstacle_debug.append({
                    "point_index": pt_idx, "mask_rank": rank,
                    "reason": f"too similar to roof mask (roof_overlap={roof_overlap:.3f})",
                })
                continue

            if area_ratio > 0.5:
                obstacle_debug.append({
                    "point_index": pt_idx, "mask_rank": rank,
                    "reason": f"area_ratio too large ({area_ratio:.4f})",
                })
                continue
            if area_ratio < 0.0005:
                obstacle_debug.append({
                    "point_index": pt_idx, "mask_rank": rank,
                    "reason": f"area_ratio too small ({area_ratio:.4f})",
                })
                continue

            if np.sum(existing_obs_mask) > 0:
                dup_overlap = np.logical_and(mask, existing_obs_mask).sum() / (area + 1e-6)
                if dup_overlap > 0.5:
                    obstacle_debug.append({
                        "point_index": pt_idx, "mask_rank": rank,
                        "reason": f"duplicate with existing obstacle (overlap={dup_overlap:.3f})",
                    })
                    continue

            poly = extract_roof_polygon(mask)
            if not post_filter_polygon(poly, img_shape, aspect_thresh=0.001, border_margin=0):
                obstacle_debug.append({
                    "point_index": pt_idx, "mask_rank": rank,
                    "reason": "polygon post-filter failed",
                })
                continue

            obs_type = classify_obstacle(area_ratio)
            obstacles.append({
                "polygon": poly,
                "type": obs_type,
                "area_ratio": float(area_ratio),
            })
            existing_obs_mask = existing_obs_mask | mask.astype(np.uint8)
            obstacle_debug.append({
                "point_index": pt_idx, "mask_rank": rank,
                "reason": "added as obstacle",
                "score": float(scores_3[mask_idx]),
                "area_ratio": area_ratio,
            })
            added = True
            break

        if not added:
            obstacle_debug.append({
                "point_index": pt_idx,
                "reason": "no qualifying mask found for this point",
            })

    logger.info(f"Per-point obstacle detection: {len(obs_pts)} points -> {len(obstacles)} obstacles")
    return obstacles


# ────────────────────────────────────────────────────────────
# USABLE AREA COMPUTATION (multi-polygon)
# ────────────────────────────────────────────────────────────
def subtract_obstacles_mask_level(roof_mask: np.ndarray, obstacles: List[Dict], img_shape: tuple) -> List[List[List[int]]]:
    obs_mask = np.zeros(img_shape[:2], dtype=np.uint8)
    for obs in obstacles:
        poly = np.array(obs['polygon'], dtype=np.int32)
        cv2.fillPoly(obs_mask, [poly], 1)
    usable_mask = ((roof_mask > 0) & (obs_mask == 0)).astype(np.uint8)
    contours, _ = cv2.findContours(usable_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    min_area = 100
    all_polys = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(cnt) < min_area:
            continue
        peri = cv2.arcLength(cnt, True)
        poly = cv2.approxPolyDP(cnt, 0.01 * peri, True)
        all_polys.append(poly.reshape(-1, 2).tolist())
    return all_polys

# ────────────────────────────────────────────────────────────
# VISUALIZATION
# ────────────────────────────────────────────────────────────
def visualize_results(
    img: np.ndarray,
    roof_poly: List[List[int]],
    obstacles: List[Dict],
    usable_polys: List[List[List[int]]],
    alpha: float = 0.4
) -> np.ndarray:
    overlay = img.copy()
    for poly in usable_polys:
        if poly and len(poly) >= 3:
            cv2.fillPoly(overlay, [np.array(poly, dtype=np.int32)], (255, 0, 0))
            cv2.polylines(overlay, [np.array(poly, dtype=np.int32)], True, (0, 0, 0), 2)
    # Draw obstacles (red, with alpha blending)
    for obs in obstacles:
        poly = np.array(obs['polygon'], dtype=np.int32)
        obstacle_overlay = overlay.copy()
        cv2.fillPoly(obstacle_overlay, [poly], (0, 0, 200))  # red
        cv2.polylines(obstacle_overlay, [poly], True, (0, 0, 0), 5)
        x, y, w, h = cv2.boundingRect(poly)
        label = f"{obs['type']} ({obs['area_ratio']*100:.1f}%)"
        cv2.putText(obstacle_overlay, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2, cv2.LINE_AA)
        cv2.rectangle(obstacle_overlay, (x, y), (x+w, y+h), (255, 255, 0), 2)
        cv2.addWeighted(obstacle_overlay, 0.7, overlay, 0.3, 0, overlay)
    # Blend with the original image
    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    return img

def encode_image_to_base64(image: np.ndarray) -> str:
    try:
        _, buffer = cv2.imencode('.png', image)
        return base64.b64encode(buffer).decode('utf-8')
    except Exception as e:
        logger.error(f"Error encoding image: {str(e)}")
        raise HTTPException(status_code=500, detail="Error encoding image")

def encode_mask_to_base64(mask: np.ndarray) -> str:
    # mask: binary or bool, shape (H, W)
    mask_img = (mask.astype(np.uint8) * 255)
    mask_img = cv2.cvtColor(mask_img, cv2.COLOR_GRAY2BGR)
    _, buffer = cv2.imencode('.png', mask_img)
    return base64.b64encode(buffer).decode('utf-8')

# ────────────────────────────────────────────────────────────
# MAIN ENDPOINT
# ────────────────────────────────────────────────────────────
@app.post("/process-image")
async def process_image(
    image: UploadFile = File(..., description="Input image (satellite view, 200x200 or larger)"),
    region_coordinates: Optional[str] = Form(
        None, description="JSON list of [x, y] points for region/corners (optional)"
    ),
    mask_index: Optional[int] = Form(
        None, description="Manual mask index to use as roof (optional)"
    ),
    meters_per_pixel: Optional[float] = Form(
        None, description="Image scale: meters per pixel (optional, for area in m²)"
    ),
    relaxed_filtering: Optional[bool] = Form(
        False, description="Use relaxed geometric filtering for edge cases (optional)"
    ),
    manual_roof_polygon: Optional[str] = Form(
        None, description="JSON list of [x, y] for manual roof polygon (future use)"
    ),
    disable_preprocessing: Optional[bool] = Form(
        False, description="Disable all image preprocessing before SAM (for debugging)"
    ),
    roof_point_prompt: Optional[str] = Form(
        None, description="JSON list of [x, y] points for roof point prompts (optional)"
    ),
    roof_point_label: Optional[str] = Form(
        None, description="JSON list of 0/1 labels for roof point prompts (optional, default 1)"
    ),
    obstacle_point_prompt: Optional[str] = Form(
        None, description="JSON list of [x, y] points for obstacle point prompts (optional)"
    ),
    obstacle_point_label: Optional[str] = Form(
        None, description="JSON list of 0/1 labels for obstacle point prompts (optional, default 1)"
    ),
    roof_type: Optional[str] = Form(
        "flat", description="Roof type: 'flat' or 'tilted'. Facade filtering is skipped for tilted roofs"
    )
):
    try:
        # Advanced preprocessing
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        if disable_preprocessing:
            img_proc = img.copy()
        else:
            img_proc = preprocess_image(img)

        # Validate and parse optional parameters
        warning = None
        try:
            if meters_per_pixel is not None:
                meters_per_pixel = float(meters_per_pixel)
                if meters_per_pixel <= 0:
                    raise ValueError
        except Exception:
            raise HTTPException(status_code=422, detail="meters_per_pixel must be a positive float")
        try:
            if mask_index is not None:
                mask_index = int(mask_index)
                if mask_index < 0:
                    raise ValueError
        except Exception:
            raise HTTPException(status_code=422, detail="mask_index must be a non-negative integer")
        if manual_roof_polygon:
            try:
                manual_poly = json.loads(manual_roof_polygon)
                if not (isinstance(manual_poly, list) and all(isinstance(pt, list) and len(pt) == 2 for pt in manual_poly)):
                    raise ValueError
            except Exception:
                raise HTTPException(status_code=422, detail="manual_roof_polygon must be a JSON list of [x, y] pairs")
        else:
            manual_poly = None

        # Prompt engineering (roof)
        input_point, input_label = generate_sam_prompts(
            img_proc, region_coordinates, roof_point_prompt, roof_point_label
        )
        predictor.set_image(img_proc)
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True
        )
        masks = np.array(masks)
        
        # Debug: Save all SAM masks for inspection
        for debug_i, debug_mask in enumerate(masks):
            try:
                cv2.imwrite(f"debug_sam_mask_{debug_i}.png", (debug_mask * 255).astype('uint8'))
                logger.info(f"Saved debug_sam_mask_{debug_i}.png (area: {np.sum(debug_mask)} pixels)")
            except Exception as e:
                logger.info(f"Could not save debug SAM mask {debug_i}: {e}")

        # Roof mask selection (manual mask or automatic, manual polygon only if explicitly provided)
        roof_debug_scores = []
        if manual_poly and len(manual_poly) >= 3:
            # Only use manual polygon if explicitly provided and valid
            roof_poly = manual_poly
            roof_mask = np.zeros(img_proc.shape[:2], dtype=np.uint8)
            cv2.fillPoly(roof_mask, [np.array(roof_poly, dtype=np.int32)], 1)
            roof_idx = None
            warning = (warning or "") + " Manual roof polygon used. SAM mask index not set."
        else:
            if mask_index is not None and 0 <= mask_index < len(masks):
                roof_idx = mask_index
                warning = (warning or "") + f" Manual mask selection: using mask index {mask_index}."
                roof_debug_scores = [{"mask_index": i, "score": None, "reason": "manual selection"} for i in range(len(masks))]
            else:
                # Force use of mask_0 as it's typically the most accurate for building outlines
                roof_idx = 0
                warning = (warning or "") + " Using mask_0 (most accurate building outline)."
                roof_debug_scores = [{"mask_index": 0, "score": None, "reason": "forced mask_0 selection (most accurate)"}]
                logger.info("Using mask_0 as it typically provides the most accurate building outline")
            roof_mask = (masks[roof_idx] > 0).astype(np.uint8)
            
            # Check roof type and apply facade filtering accordingly
            if roof_type and roof_type.lower() == "tilted":
                # For tilted roofs, skip facade filtering as the roof surface is visible in satellite imagery
                logger.info("Tilted roof detected - skipping facade filtering (roof surface visible)")
                filtered_roof_mask = roof_mask.astype(bool)
                warning = (warning or "") + " Facade filtering skipped for tilted roof."
                facade_reduction_ratio = 0.0  # No reduction applied
            else:
                # For flat roofs, apply facade filtering to remove building facades
                logger.info("Flat roof detected - applying facade filtering to remove building facades...")
                filtered_roof_mask = simple_facade_filter(img_proc, roof_mask.astype(bool))
                
                # Check if facade filtering resulted in significant reduction
                original_area = np.sum(roof_mask)
                filtered_area = np.sum(filtered_roof_mask)
                area_reduction = (original_area - filtered_area) / original_area if original_area > 0 else 0
                
                logger.info(f"Facade filtering: {original_area} -> {filtered_area} pixels ({area_reduction:.1%} reduction)")
                
                if filtered_area < original_area * 0.1:  # If too much was filtered out (90%+ removed)
                    logger.warning("Facade filtering removed too much area, using original mask")
                    filtered_roof_mask = roof_mask.astype(bool)
                    warning = (warning or "") + " Facade filtering was disabled to preserve roof area."
                    facade_reduction_ratio = 0.0
                else:
                    facade_reduction_ratio = area_reduction
            
            # Use the filtered mask
            roof_mask = filtered_roof_mask.astype(np.uint8)
            
            roof_poly = extract_roof_polygon(roof_mask)
            # Filtering as before
            aspect_thresh = 0.05
            border_margin = 0
        if not post_filter_polygon(roof_poly, img_proc.shape, aspect_thresh=aspect_thresh, border_margin=border_margin):
            logger.warning("No valid roof polygon found with strict filtering. Returning best available polygon.")
            warning = (warning or "") + " No valid roof polygon found with strict filtering. Returning best available polygon."
        # Extra warning if the selected mask is nearly the full image
        img_h, img_w = img_proc.shape[:2]
        bbox = cv2.boundingRect(np.array(roof_poly, dtype=np.int32)) if len(roof_poly) >= 3 else (0,0,0,0)
        if bbox[2] * bbox[3] > 0.85 * img_h * img_w:
            warning = (warning or "") + " WARNING: Selected roof mask covers most of the image. This may indicate a segmentation error."
        roof_area = np.sum(roof_mask)
        # Obstacle detection (user-guided or automatic)
        obstacles = []
        obstacle_debug = []
        if not (manual_poly and len(manual_poly) >= 3):
            # If user provided obstacle point prompts, run SAM for obstacles
            if obstacle_point_prompt:
                obs_pts = parse_point_prompts(obstacle_point_prompt)
                if obs_pts is not None:
                    obs_labels = parse_label_prompts(obstacle_point_label, len(obs_pts))
                    if obs_labels is None:
                        obs_labels = np.ones(len(obs_pts), dtype=int)
                    predictor.set_image(img_proc)
                    obstacles = detect_obstacles_per_point(
                        predictor, obs_pts, obs_labels,
                        roof_mask, roof_area, img_proc.shape,
                        obstacle_debug,
                    )
                else:
                    obstacle_debug.append({"reason": "Invalid obstacle_point_prompt, ignored"})
            else:
                # Default: automatic obstacle detection from all masks
                for i, mask in enumerate(masks):
                    if roof_idx is not None and i == roof_idx:
                        obstacle_debug.append({"mask_index": i, "reason": "roof mask, skipped"})
                        continue
                    overlap = np.logical_and(mask, roof_mask).sum() / (np.sum(mask) + 1e-6)
                    area = np.sum(mask)
                    area_ratio = area / roof_area if roof_area > 0 else 0
                    poly = extract_roof_polygon(mask)
                    
                    # Debug logging for automatic obstacles
                    logger.info(f"Auto obstacle mask {i}: overlap={overlap:.3f}, area_ratio={area_ratio:.3f}")
                    
                    # Check if mask is nearly identical to roof mask (more lenient)
                    roof_overlap = np.logical_and(mask, roof_mask).sum() / (np.sum(roof_mask) + 1e-6)
                    if roof_overlap > 0.85:  # More lenient than 0.95
                        obstacle_debug.append({"mask_index": i, "reason": f"too similar to roof mask (roof_overlap={roof_overlap:.3f})"})
                        continue
                    
                    # More lenient thresholds for automatic detection
                    if overlap < 0.3:  # 30% overlap required
                        obstacle_debug.append({"mask_index": i, "reason": f"overlap too low ({overlap:.3f})"})
                        continue
                    if area_ratio > 0.5:  # Allow larger obstacles up to 50% of roof
                        obstacle_debug.append({"mask_index": i, "reason": f"area_ratio too large ({area_ratio:.4f})"})
                        continue
                    if area_ratio < 0.0005:  # Very small threshold for tiny obstacles
                        obstacle_debug.append({"mask_index": i, "reason": f"area_ratio too small ({area_ratio:.4f})"})
                        continue
                    if not post_filter_polygon(poly, img_proc.shape, aspect_thresh=0.001, border_margin=0):  # More lenient aspect ratio
                        obstacle_debug.append({"mask_index": i, "reason": "polygon post-filter failed"})
                        continue
                    obs_type = classify_obstacle(area_ratio)
                    obstacles.append({
                        "polygon": poly,
                        "type": obs_type,
                        "area_ratio": float(area_ratio)
                    })
                    obstacle_debug.append({"mask_index": i, "reason": "added as obstacle", "overlap": overlap, "area_ratio": area_ratio})
        usable_polys = subtract_obstacles_mask_level(roof_mask, obstacles, img_proc.shape)
        usable_area = 0
        usable_area_m2 = None
        for poly in usable_polys:
            if poly and len(poly) >= 3:
                usable_area += float(Polygon(poly).area)
        if usable_area > 0 and meters_per_pixel:
            usable_area_m2 = usable_area * (meters_per_pixel ** 2)
        # Calculate building azimuth angle from mask_0 (more accurate than polygon)
        azimuth_info = calculate_building_azimuth_from_mask(masks[roof_idx] if roof_idx is not None else roof_mask, image_orientation_deg=180.0)
        
        # Analyze solar panel placement suitability
        solar_analysis = analyze_solar_panel_placement(azimuth_info, roof_type, usable_area, obstacles, latitude=35.0)
        
        # Enhanced solar angle optimization
        angle_optimization = calculate_optimal_solar_angles(azimuth_info, roof_type, latitude=35.0, optimize_for="annual")
        
        # Solar panel grid calculation
        panel_grid_result = None
        panel_grid_visualization = None
        grid_timing = {}
        
        if usable_polys and azimuth_info.get('azimuth_angle') is not None:
            logger.info(f"Starting panel grid calculation with scale: {meters_per_pixel} m/px")
            grid_start_time = time.time()
            
            usable_mask = np.zeros(img_proc.shape[:2], dtype=np.uint8)
            for poly in usable_polys:
                if poly and len(poly) >= 3:
                    cv2.fillPoly(usable_mask, [np.array(poly, dtype=np.int32)], 1)
            
            # Create obstacles mask for panel avoidance
            obstacles_mask = np.zeros(img_proc.shape[:2], dtype=np.uint8)
            for obs in obstacles:
                obs_poly = np.array(obs['polygon'], dtype=np.int32)
                cv2.fillPoly(obstacles_mask, [obs_poly], 1)
            
            # Initialize solar panel grid system
            panel_grid = SolarPanelGrid()
            
            # Calculate panel dimensions in pixels
            panel_width_px, panel_height_px = panel_grid.calculate_panel_dimensions_px(meters_per_pixel)
            logger.info(f"Panel dimensions: {panel_width_px}x{panel_height_px} px ({panel_grid.panel_width_m}x{panel_grid.panel_height_m} m)")
            
            # Get optimal azimuth from angle optimization
            optimal_azimuth = angle_optimization.get('optimal_azimuth', 180.0)
            
            # Calculate best panel orientation with obstacle avoidance
            orientation_start = time.time()
            best_grid, portrait_grid, landscape_grid = panel_grid.compare_orientations(
                usable_mask, optimal_azimuth, meters_per_pixel, obstacles_mask
            )
            orientation_time = time.time() - orientation_start
            
            grid_end_time = time.time()
            total_grid_time = grid_end_time - grid_start_time
            
            grid_timing = {
                "total_time_seconds": round(total_grid_time, 3),
                "orientation_comparison_seconds": round(orientation_time, 3),
                "setup_time_seconds": round(orientation_start - grid_start_time, 3)
            }
            
            logger.info(f"Grid calculation completed in {total_grid_time:.3f}s - Best: {best_grid['mode']} with {best_grid['panel_count']} panels")
            
            panel_grid_result = {
                "best_configuration": best_grid,
                "portrait_configuration": portrait_grid,
                "landscape_configuration": landscape_grid,
                "performance_timing": grid_timing,
                "panel_specifications": {
                    "model": "Jinko Solar 550W",
                    "power": 550,
                    "dimensions_m": [2.094, 1.038],
                    "area_m2": 2.094 * 1.038,
                    "dimensions_px": [panel_width_px, panel_height_px]
                }
            }
            
            # Create grid visualization
            vis_start = time.time()
            panel_grid_visualization = create_panel_grid_visualization(
                img_proc.copy(), best_grid, usable_polys, show_grid_lines=False
            )
            vis_time = time.time() - vis_start
            grid_timing["visualization_seconds"] = round(vis_time, 3)
            logger.info(f"Grid visualization completed in {vis_time:.3f}s")
        
        # Encode roof mask as image (before obstacle processing)
        roof_mask_image = encode_mask_to_base64(roof_mask)
        
        # Visualization
        vis_img = visualize_results(img_proc.copy(), roof_poly, obstacles, usable_polys)
        encoded_image = encode_image_to_base64(vis_img)
        
        # Panel grid visualization (separate image)
        panel_grid_image = None
        if panel_grid_visualization is not None:
            panel_grid_image = encode_image_to_base64(panel_grid_visualization)
        # Encode all SAM masks
        sam_masks = [encode_mask_to_base64(mask) for mask in masks]
        # Build response, always include all fields
        response = {
            "roof_polygon": roof_poly,
            "obstacles": obstacles,
            "usable_polygon": usable_polys,
            "overlay_image": encoded_image,
            "roof_mask_image": roof_mask_image,
            "usable_area": usable_area,
            "sam_masks": sam_masks,
            "roof_mask_index": roof_idx if roof_idx is not None else None,
            "usable_area_m2": usable_area_m2,
            "facade_reduction_ratio": facade_reduction_ratio if 'facade_reduction_ratio' in locals() else 0.0,
            "roof_type": roof_type if roof_type else "flat",
            "facade_filtering_applied": roof_type.lower() != "tilted" if roof_type else True,
            "azimuth_info": azimuth_info,  # NEW: Building orientation information
            "solar_analysis": solar_analysis,  # NEW: Solar panel placement analysis
            "angle_optimization": angle_optimization,  # NEW: Enhanced angle optimization
            "panel_grid": panel_grid_result,  # NEW: Solar panel grid analysis
            "panel_grid_image": panel_grid_image,  # NEW: Panel grid visualization
            "warning": warning.strip() if warning else None,
            "obstacle_debug": obstacle_debug,
            "roof_mask_scores": roof_debug_scores,
            "obstacle_detection_mode": "per_point_sam",
            "usable_area_polygon_count": len(usable_polys),
        }
        return response
    except Exception as e:
        logger.error(f"Error processing image: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/analyze-facades")
async def analyze_facades(
    image: UploadFile = File(..., description="Input image (satellite/aerial view)"),
    pattern_threshold: Optional[float] = Form(0.6, description="Threshold for pattern detection (0-1)"),
    min_roof_area: Optional[int] = Form(300, description="Minimum area for valid roof segments"),
    texture_window_size: Optional[int] = Form(24, description="Window size for texture analysis"),
    return_visualization: Optional[bool] = Form(True, description="Return detailed visualization")
):
    """
    Analyze building facades and identify repetitive patterns like windows and balconies.
    This endpoint helps identify and filter out facade areas to focus on usable roof space.
    """
    try:
        # Read and decode image
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Initialize facade filter with custom parameters
        custom_facade_filter = FacadeFilter(
            pattern_threshold=pattern_threshold,
            min_roof_area=min_roof_area,
            texture_window_size=texture_window_size
        )
        
        # Apply facade filtering
        roof_mask, analysis_info = custom_facade_filter.filter_facades(img)
        
        # Prepare response data
        response_data = {
            "facade_analysis": {
                "total_image_area": int(img.shape[0] * img.shape[1]),
                "detected_roof_area": int(analysis_info['total_roof_area']),
                "roof_coverage_ratio": float(analysis_info['roof_coverage_ratio']),
                "roof_areas_count": int(analysis_info['roof_areas_count']),
                "facade_reduction_ratio": 1.0 - float(analysis_info['roof_coverage_ratio'])
            },
            "parameters_used": {
                "pattern_threshold": pattern_threshold,
                "min_roof_area": min_roof_area,
                "texture_window_size": texture_window_size
            }
        }
        
        # Add roof mask as base64 encoded image
        roof_mask_img = (roof_mask * 255).astype(np.uint8)
        _, roof_mask_encoded = cv2.imencode('.png', roof_mask_img)
        roof_mask_b64 = base64.b64encode(roof_mask_encoded.tobytes()).decode('utf-8')
        response_data["roof_mask"] = roof_mask_b64
        
        # Add overlay image
        overlay = img.copy()
        overlay[roof_mask] = [0, 255, 0]  # Green for detected roofs
        _, overlay_encoded = cv2.imencode('.png', overlay)
        overlay_b64 = base64.b64encode(overlay_encoded.tobytes()).decode('utf-8')
        response_data["overlay_image"] = overlay_b64
        
        # Add detailed visualization if requested
        if return_visualization:
            viz_image = custom_facade_filter.visualize_analysis(img, roof_mask, analysis_info)
            _, viz_encoded = cv2.imencode('.png', cv2.cvtColor(viz_image, cv2.COLOR_RGB2BGR))
            viz_b64 = base64.b64encode(viz_encoded.tobytes()).decode('utf-8')
            response_data["detailed_analysis"] = viz_b64
        
        # Extract roof polygons
        roof_polygons = []
        labeled_mask = cv2.connectedComponents(roof_mask.astype(np.uint8))[1]
        for region_id in range(1, np.max(labeled_mask) + 1):
            region_mask = (labeled_mask == region_id).astype(np.uint8)
            contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                if cv2.contourArea(largest_contour) >= min_roof_area:
                    # Simplify polygon
                    epsilon = 0.02 * cv2.arcLength(largest_contour, True)
                    approx = cv2.approxPolyDP(largest_contour, epsilon, True)
                    polygon = approx.reshape(-1, 2).tolist()
                    
                    roof_polygons.append({
                        "polygon": polygon,
                        "area": float(cv2.contourArea(largest_contour))
                    })
        
        response_data["roof_polygons"] = roof_polygons
        
        return JSONResponse(content=response_data)
        
    except Exception as e:
        logger.error(f"Error in facade analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ────────────────────────────────────────────────────────────
# USABLE AREA DETECTION ENDPOINT (Phase 1-7)
# ─────────────────────────────────────────────
# 



@app.post("/usable_area_detection")
async def usable_area_detection(
    image: UploadFile = File(..., description="Input image (satellite view, 200x200 or larger)"),
    region_coordinates: Optional[str] = Form(
        None, description="JSON list of [x, y] points for region/corners (optional)"
    ),
    mask_index: Optional[int] = Form(
        None, description="Manual mask index to use as roof (optional)"
    ),
    meters_per_pixel: Optional[float] = Form(
        None, description="Image scale: meters per pixel (optional, for area in m²)"
    ),
    relaxed_filtering: Optional[bool] = Form(
        False, description="Use relaxed geometric filtering for edge cases (optional)"
    ),
    manual_roof_polygon: Optional[str] = Form(
        None, description="JSON list of [x, y] for manual roof polygon (future use)"
    ),
    disable_preprocessing: Optional[bool] = Form(
        False, description="Disable all image preprocessing before SAM (for debugging)"
    ),
    roof_point_prompt: Optional[str] = Form(
        None, description="JSON list of [x, y] points for roof point prompts (optional)"
    ),
    roof_point_label: Optional[str] = Form(
        None, description="JSON list of 0/1 labels for roof point prompts (optional, default 1)"
    ),
    obstacle_point_prompt: Optional[str] = Form(
        None, description="JSON list of [x, y] points for obstacle point prompts (optional)"
    ),
    obstacle_point_label: Optional[str] = Form(
        None, description="JSON list of 0/1 labels for obstacle point prompts (optional, default 1)"
    ),
    roof_type: Optional[str] = Form(
        "flat", description="Roof type: 'flat' or 'tilted'. Facade filtering is skipped for tilted roofs"
    )
):
    """
    Phase 1-7: Detect usable roof area from satellite imagery.
    Returns roof polygon, obstacles, and usable area for solar panel placement.
    """
    try:
        # Phase 1: Image Preprocessing
        contents = await image.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        if disable_preprocessing:
            img_proc = img.copy()
        else:
            img_proc = preprocess_image(img)

        # Validate parameters
        warning = None
        if meters_per_pixel is not None and meters_per_pixel <= 0:
            raise HTTPException(status_code=422, detail="meters_per_pixel must be positive")
        if mask_index is not None and mask_index < 0:
            raise HTTPException(status_code=422, detail="mask_index must be non-negative")
        
        manual_poly = None
        if manual_roof_polygon:
            try:
                manual_poly = json.loads(manual_roof_polygon)
            except Exception:
                raise HTTPException(status_code=422, detail="Invalid manual_roof_polygon JSON")

        # Phase 2: SAM Prompt Generation
        input_point, input_label = generate_sam_prompts(
            img_proc, region_coordinates, roof_point_prompt, roof_point_label
        )
        
        # Phase 3: SAM Roof Detection
        predictor.set_image(img_proc)
        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True
        )
        masks = np.array(masks)

        # Phase 4: Roof Mask Selection
        if manual_poly and len(manual_poly) >= 3:
            roof_poly = manual_poly
            roof_mask = np.zeros(img_proc.shape[:2], dtype=np.uint8)
            cv2.fillPoly(roof_mask, [np.array(roof_poly, dtype=np.int32)], 1)
            roof_idx = None
        else:
            roof_idx = mask_index if mask_index is not None and 0 <= mask_index < len(masks) else 0
            roof_mask = (masks[roof_idx] > 0).astype(np.uint8)
            
            # Phase 5: Facade Filtering
            if roof_type and roof_type.lower() == "tilted":
                filtered_roof_mask = roof_mask.astype(bool)
                facade_reduction_ratio = 0.0
            else:
                filtered_roof_mask = simple_facade_filter(img_proc, roof_mask.astype(bool))
                original_area = np.sum(roof_mask)
                filtered_area = np.sum(filtered_roof_mask)
                facade_reduction_ratio = (original_area - filtered_area) / original_area if original_area > 0 else 0
                
                if filtered_area < original_area * 0.1:
                    filtered_roof_mask = roof_mask.astype(bool)
                    facade_reduction_ratio = 0.0
            
            roof_mask = filtered_roof_mask.astype(np.uint8)
            roof_poly = extract_roof_polygon(roof_mask)
        
        roof_area = np.sum(roof_mask)

        # Phase 6: Obstacle Detection (per-point SAM)
        obstacles = []
        obstacle_debug = []
        if obstacle_point_prompt:
            obs_pts = parse_point_prompts(obstacle_point_prompt)
            if obs_pts is not None:
                obs_labels = parse_label_prompts(obstacle_point_label, len(obs_pts))
                if obs_labels is None:
                    obs_labels = np.ones(len(obs_pts), dtype=int)
                obstacles = detect_obstacles_per_point(
                    predictor, obs_pts, obs_labels,
                    roof_mask, roof_area, img_proc.shape,
                    obstacle_debug,
                )

        # Phase 7: Usable Area Calculation (multi-polygon)
        usable_polys = subtract_obstacles_mask_level(roof_mask, obstacles, img_proc.shape)
        usable_area = 0
        usable_area_m2 = None
        for poly in usable_polys:
            if poly and len(poly) >= 3:
                usable_area += float(Polygon(poly).area)
        if usable_area > 0 and meters_per_pixel:
            usable_area_m2 = usable_area * (meters_per_pixel ** 2)

        # Generate outputs
        roof_mask_image = encode_mask_to_base64(roof_mask)
        vis_img = visualize_results(img_proc.copy(), roof_poly, obstacles, usable_polys)
        overlay_image = encode_image_to_base64(vis_img)
        sam_masks = [encode_mask_to_base64(mask) for mask in masks]

        return {
            "roof_polygon": roof_poly,
            "obstacles": obstacles,
            "usable_polygon": usable_polys,
            "usable_area": usable_area,
            "usable_area_m2": usable_area_m2,
            "roof_mask_image": roof_mask_image,
            "overlay_image": overlay_image,
            "sam_masks": sam_masks,
            "roof_mask_index": roof_idx,
            "facade_reduction_ratio": facade_reduction_ratio if 'facade_reduction_ratio' in locals() else 0.0,
            "roof_type": roof_type,
            "facade_filtering_applied": roof_type.lower() != "tilted" if roof_type else True,
            "meters_per_pixel": meters_per_pixel,
            "obstacle_debug": obstacle_debug,
        }
        
    except Exception as e:
        logger.error(f"Error in usable area detection: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ────────────────────────────────────────────────────────────
# HELPER FUNCTIONS
# ────────────────────────────────────────────────────────────
def get_cardinal_direction(azimuth: float) -> str:
    """Convert azimuth angle to cardinal direction."""
    directions = [
        (337.5, 22.5, "N"), (22.5, 67.5, "NE"), (67.5, 112.5, "E"), (112.5, 157.5, "SE"),
        (157.5, 202.5, "S"), (202.5, 247.5, "SW"), (247.5, 292.5, "W"), (292.5, 337.5, "NW")
    ]
    for start, end, direction in directions:
        if start > end:  # Handle wrap-around for North
            if azimuth >= start or azimuth < end:
                return direction
        elif start <= azimuth < end:
            return direction
    return "N"  # Default fallback

# ────────────────────────────────────────────────────────────
# HELPER FUNCTION FOR PANEL POSITION TRANSFORMATION
# ────────────────────────────────────────────────────────────

def transform_panel_positions_for_response(panels: List[Dict]) -> List[Dict]:
    """
    Transform panel positions to include both 'center' and separate 'center_x', 'center_y' keys
    for backward compatibility with different parts of the codebase.
    """
    transformed_panels = []
    
    for panel in panels:
        # Start with the original panel data
        transformed_panel = panel.copy()
        
        # If panel has 'center' as a list, also add separate center_x and center_y
        if 'center' in panel and isinstance(panel['center'], (list, tuple)) and len(panel['center']) >= 2:
            transformed_panel['center_x'] = panel['center'][0]
            transformed_panel['center_y'] = panel['center'][1]
        
        # Also add 'angle' if not present (for test script compatibility)
        if 'angle' not in transformed_panel:
            transformed_panel['angle'] = 0.0  # Default angle
            
        transformed_panels.append(transformed_panel)
    
    return transformed_panels

# ────────────────────────────────────────────────────────────
# SOLAR PANEL PLACEMENT ENDPOINT (Phase 8-12)
# ────────────────────────────────────────────────────────────  
@app.post("/solar_panel_placement")
async def solar_panel_placement(
    image: UploadFile = File(..., description="Original roof image to overlay panels on"),
    roof_polygon: str = Form(..., description="JSON list of [x, y] points for roof polygon"),
    obstacles: str = Form(..., description="JSON list of obstacle objects with polygon, type, area_ratio"),
    usable_polygon: str = Form(..., description="JSON list of polygons, each a list of [x, y] points (or legacy single polygon)"),
    usable_area: float = Form(..., description="Usable area in pixels"),
    roof_area: float = Form(..., description="Total roof area in pixels"),
    
    # Solar panel and system parameters
    panel_width: float = Form(2.0, description="Panel width in meters"),
    panel_height: float = Form(1.0, description="Panel height in meters"),
    panel_spacing: str = Form('{"portrait": 0.3, "landscape": 0.3}', description="JSON dict: {'portrait': val, 'landscape': val} spacing in meters"),
    panel_power: int = Form(400, description="Panel power in watts"),
    
    # Location parameters
    latitude: float = Form(33.5731, description="Latitude for solar calculations"),
    longitude: float = Form(-7.5898, description="Longitude for location"),
    roof_azimuth: float = Form(180, description="Roof azimuth angle in degrees"),
    roof_tilt: float = Form(30, description="Roof tilt angle in degrees"),
    annual_irradiance: float = Form(2000, description="Annual solar irradiance kWh/m²/year"),
    
    # Financial parameters
    electricity_rate: float = Form(1.2, description="Electricity rate in currency per kWh"),
    panel_efficiency: float = Form(0.2, description="Panel efficiency (0-1)"),
    system_efficiency: float = Form(0.85, description="System efficiency (0-1)"),
    panel_cost: float = Form(300, description="Cost per panel in currency"),
    installation_cost_per_panel: float = Form(100, description="Installation cost per panel"),
    annual_maintenance_cost: float = Form(50, description="Annual maintenance cost"),
    financing_years: int = Form(25, description="Financing period in years"),
    discount_rate: float = Form(0.05, description="Discount rate for NPV calculation"),
    electricity_price_increase: float = Form(0.03, description="Annual electricity price increase rate"),
    
    # Optional parameters
    meters_per_pixel: Optional[float] = Form(0.3, description="Image scale: meters per pixel"),
    roof_type: Optional[str] = Form("flat", description="Roof type: 'flat' or 'tilted'"),
    visualization: Optional[bool] = Form(True, description="Generate visualization image"),
    panel_count: Optional[int] = Form(None, description="Specific number of panels to place (optional, fills area if not provided)")
):
    """
    Phase 8-12: Analyze solar panel placement for detected usable roof area.
    Returns azimuth info, solar analysis, panel grid, and visualizations.
    """
    try:
        # Read and decode the uploaded image
        image_data = await image.read()
        image_array = np.frombuffer(image_data, np.uint8)
        original_img = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
        
        if original_img is None:
            raise HTTPException(status_code=422, detail="Invalid image format")
        
        img_height, img_width = original_img.shape[:2]
        
        # Parse input parameters
        roof_poly = json.loads(roof_polygon)
        obstacles_list = json.loads(obstacles)
        usable_polys_raw = json.loads(usable_polygon)
        if usable_polys_raw and isinstance(usable_polys_raw[0], list) and len(usable_polys_raw[0]) > 0 and not isinstance(usable_polys_raw[0][0], list):
            usable_polys = [usable_polys_raw]
        else:
            usable_polys = usable_polys_raw

        # Parse panel_spacing as dict
        try:
            spacing_dict = json.loads(panel_spacing) if isinstance(panel_spacing, str) else panel_spacing
            portrait_spacing = float(spacing_dict.get("portrait", 0.3))
            landscape_spacing = float(spacing_dict.get("landscape", 0.3))
        except Exception:
            portrait_spacing = 0.3
            landscape_spacing = 0.3
        
        usable_area_m2 = usable_area * (meters_per_pixel ** 2) if meters_per_pixel else usable_area * 0.09
        roof_area_m2 = roof_area * (meters_per_pixel ** 2) if meters_per_pixel else roof_area * 0.09

        azimuth_info = {
            "azimuth_angle": roof_azimuth,
            "building_orientation": get_cardinal_direction(roof_azimuth),
            "confidence": 0.8,
            "method": "manual_input"
        }
        
        solar_analysis = analyze_solar_panel_placement(
            azimuth_info, roof_type, usable_area, obstacles_list, latitude
        )
        
        angle_optimization = calculate_optimal_solar_angles(
            azimuth_info, roof_type, latitude, optimize_for="annual"
        )
        
        panel_grid_result = None
        panel_grid_visualization = None
        total_panels = 0
        total_power_kw = 0
        grid_timing = {}
        
        if usable_polys and azimuth_info.get('azimuth_angle') is not None:
            logger.info(f"Starting panel grid calculation with scale: {meters_per_pixel} m/px")
            grid_start_time = time.time()
            
            img_shape = (img_height, img_width)
            usable_mask = np.zeros(img_shape, dtype=np.uint8)
            for poly in usable_polys:
                if poly and len(poly) >= 3:
                    cv2.fillPoly(usable_mask, [np.array(poly, dtype=np.int32)], 1)
            
            obstacles_mask = np.zeros(img_shape, dtype=np.uint8)
            for obs in obstacles_list:
                if 'polygon' in obs:
                    obs_poly = np.array(obs['polygon'], dtype=np.int32)
                    cv2.fillPoly(obstacles_mask, [obs_poly], 1)
            
            panel_grid = SolarPanelGrid(panel_width_m=panel_width, panel_height_m=panel_height, panel_power=panel_power)
            panel_width_px, panel_height_px = panel_grid.calculate_panel_dimensions_px(meters_per_pixel)
            logger.info(f"Panel dimensions: {panel_width_px}x{panel_height_px} px ({panel_grid.panel_width_m}x{panel_grid.panel_height_m} m)")
            
            optimal_azimuth = angle_optimization.get('optimal_azimuth', roof_azimuth)
            
            orientation_start = time.time()
            best_grid, portrait_grid, landscape_grid = panel_grid.compare_orientations(
                usable_mask, optimal_azimuth, meters_per_pixel, obstacles_mask, panel_count,
                portrait_spacing=portrait_spacing, landscape_spacing=landscape_spacing
            )
            orientation_time = time.time() - orientation_start
            
            grid_end_time = time.time()
            total_grid_time = grid_end_time - grid_start_time
            
            grid_timing = {
                "total_time_seconds": round(total_grid_time, 3),
                "orientation_comparison_seconds": round(orientation_time, 3),
                "setup_time_seconds": round(orientation_start - grid_start_time, 3)
            }
            
            total_panels = best_grid.get("panel_count", 0)
            total_power_kw = best_grid.get("total_power", 0) / 1000.0
            
            if panel_count is not None:
                logger.info(f"Grid calculation completed in {total_grid_time:.3f}s - Best: {best_grid['mode']} with {total_panels} panels (requested: {panel_count})")
            else:
                logger.info(f"Grid calculation completed in {total_grid_time:.3f}s - Best: {best_grid['mode']} with {total_panels} panels (fill area mode)")
            
            panel_grid_result = {
                "best_configuration": best_grid,
                "portrait_configuration": portrait_grid,
                "landscape_configuration": landscape_grid,
                "performance_timing": grid_timing,
                "panel_specifications": {
                    "model": f"User-defined {panel_power}W",
                    "power": panel_power,
                    "dimensions_m": [panel_width, panel_height],
                    "area_m2": panel_width * panel_height,
                    "dimensions_px": [panel_width_px, panel_height_px]
                },
                "panel_count_constraint": panel_count,
                "placement_mode": "constrained" if panel_count is not None else "fill_area"
            }
            
            vis_start = time.time()
            panel_grid_visualization = create_panel_grid_visualization(
                original_img, best_grid, usable_polys, show_grid_lines=False
            )
            vis_time = time.time() - vis_start
            grid_timing["visualization_seconds"] = round(vis_time, 3)
            logger.info(f"Grid visualization completed in {vis_time:.3f}s")
        
        # Phase 12: Financial Analysis
        if total_panels > 0:
            # Annual energy production (kWh/year)
            annual_energy_production = (
                total_power_kw * annual_irradiance * panel_efficiency * system_efficiency
            )
            
            # Annual savings (currency/year)
            annual_savings = annual_energy_production * electricity_rate
            
            # Total system cost
            total_system_cost = (total_panels * panel_cost) + (total_panels * installation_cost_per_panel)
            
            # Payback period (years)
            net_annual_savings = annual_savings - annual_maintenance_cost
            payback_period = total_system_cost / net_annual_savings if net_annual_savings > 0 else 999
            
            # ROI calculation
            roi = (net_annual_savings * financing_years - total_system_cost) / total_system_cost * 100
            
            # NPV calculation (simplified)
            npv = 0
            for year in range(1, financing_years + 1):
                yearly_cash_flow = net_annual_savings * ((1 + electricity_price_increase) ** (year - 1))
                discounted_cash_flow = yearly_cash_flow / ((1 + discount_rate) ** year)
                npv += discounted_cash_flow
            npv -= total_system_cost
        else:
            annual_energy_production = 0
            annual_savings = 0
            total_system_cost = 0
            payback_period = 0
            roi = 0
            npv = 0

        # Generate proper visualization if requested
        visualization_image = None
        if visualization:
            try:
                if panel_grid_visualization is not None:
                    # Use the sophisticated panel grid visualization
                    visualization_image = encode_image_to_base64(panel_grid_visualization)
                else:
                    # Fallback: Create visualization showing roof area and estimated panels on original image
                    viz_img = create_solar_panel_placement_visualization(
                        original_img,
                        roof_polygon=roof_poly,
                        usable_polygon=usable_polys,
                        obstacles=obstacles_list,
                        panel_positions=best_grid.get("panels", []) if 'best_grid' in locals() else []
                    )
                    visualization_image = encode_image_to_base64(viz_img)
            except Exception as e:
                logger.warning(f"Failed to create visualization: {e}")
                # Fallback to placeholder
                visualization_image = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="

        return {
            "roof_azimuth_analysis": azimuth_info,
            "solar_analysis": solar_analysis,
            "angle_optimization": angle_optimization,
            "optimal_tilt_angle": angle_optimization.get('optimal_tilt', latitude),
            "panel_grid": panel_grid_result,
            "total_panels": total_panels,
            "annual_energy_production": round(annual_energy_production, 2),
            "annual_savings": round(annual_savings, 2),
            "total_system_cost": round(total_system_cost, 2),
            "payback_period": round(payback_period, 1),
            "roi": round(roi, 1),
            "npv": round(npv, 2),
            "panel_positions": transform_panel_positions_for_response(best_grid.get("panels", []) if 'best_grid' in locals() and best_grid else []),
            "visualization_image": visualization_image if visualization else None,
            "panel_grid_image": encode_image_to_base64(panel_grid_visualization) if panel_grid_visualization is not None else None
        }
        
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=422, detail=f"Invalid JSON in input parameters: {str(e)}")
    except Exception as e:
        logger.error(f"Error in solar panel placement: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# ────────────────────────────────────────────────────────────
# SOLAR PANEL OPTIMIZATION ANALYSIS
# ────────────────────────────────────────────────────────────
def analyze_solar_panel_placement(azimuth_info: Dict, roof_type: str, usable_area: float, obstacles: List[Dict], latitude: float = 35.0) -> Dict:
    """
    Analyze optimal solar panel placement considering roof conditions and solar efficiency.
    
    Args:
        azimuth_info: Building orientation information
        roof_type: Type of roof ('flat' or 'tilted')
        usable_area: Available roof area for panels
        obstacles: List of roof obstacles
        latitude: Geographic latitude for solar calculations (default 35° for Morocco)
    
    Returns:
        Dictionary containing solar placement recommendations
    """
    try:
        solar_analysis = {
            "optimal_for_solar": False,
            "efficiency_rating": "poor",
            "recommendations": [],
            "warnings": [],
            "solar_metrics": {}
        }
        
        if azimuth_info.get('azimuth_angle') is None:
            solar_analysis["warnings"].append("Cannot determine building orientation")
            return solar_analysis
        
        southern_azimuth = azimuth_info['azimuth_angle']
        confidence = azimuth_info.get('confidence', 0)
        
        # 1. AZIMUTH ANALYSIS (Orientation)
        # Optimal solar azimuth is 180° (due south)
        azimuth_deviation = abs(southern_azimuth - 180)
        if azimuth_deviation > 180:
            azimuth_deviation = 360 - azimuth_deviation
        
        # Solar efficiency based on azimuth deviation
        if azimuth_deviation <= 15:  # Within 15° of south
            azimuth_efficiency = 1.0
            azimuth_rating = "excellent"
        elif azimuth_deviation <= 30:  # 15-30° from south
            azimuth_efficiency = 0.95
            azimuth_rating = "very_good"
        elif azimuth_deviation <= 45:  # 30-45° from south
            azimuth_efficiency = 0.85
            azimuth_rating = "good"
        elif azimuth_deviation <= 60:  # 45-60° from south
            azimuth_efficiency = 0.75
            azimuth_rating = "fair"
        else:  # >60° from south
            azimuth_efficiency = 0.6
            azimuth_rating = "poor"
        
        # 2. ROOF TYPE ANALYSIS
        if roof_type.lower() == "flat":
            # Flat roofs: Can install tilted panels at optimal angle
            optimal_tilt = latitude  # Rule of thumb: tilt ≈ latitude
            tilt_efficiency = 1.0
            tilt_rating = "excellent"
            roof_recommendations = [
                f"Install panels with {optimal_tilt:.1f}° tilt (≈ latitude)",
                "Use ballasted mounting system for flat roof",
                "Ensure proper spacing between panel rows to avoid shading"
            ]
            if azimuth_deviation > 30:
                roof_recommendations.append("Consider panel orientation adjustment to face closer to south")
        else:
            # Tilted roofs: Must work with existing roof angle
            tilt_efficiency = 0.85  # Assume suboptimal fixed tilt
            tilt_rating = "good"
            roof_recommendations = [
                "Panel tilt fixed by roof structure",
                "Optimal if roof faces south with 30-40° slope",
                "Consider micro-inverters for panel-level optimization"
            ]
        
        # 3. USABLE AREA ANALYSIS
        min_viable_area = 100  # Minimum area in pixels for viable solar installation
        if usable_area < min_viable_area:
            area_rating = "insufficient"
            area_efficiency = 0.0
            solar_analysis["warnings"].append(f"Usable area too small: {usable_area:.0f} pixels (min: {min_viable_area})")
        elif usable_area < 300:
            area_rating = "small"
            area_efficiency = 0.7
        elif usable_area < 1000:
            area_rating = "medium"
            area_efficiency = 0.9
        else:
            area_rating = "large"
            area_efficiency = 1.0
        
        # 4. OBSTACLE IMPACT ANALYSIS
        obstacle_count = len(obstacles)
        total_obstacle_ratio = sum(obs.get('area_ratio', 0) for obs in obstacles)
        
        if obstacle_count == 0:
            obstacle_efficiency = 1.0
            obstacle_rating = "none"
        elif obstacle_count <= 2 and total_obstacle_ratio < 0.1:
            obstacle_efficiency = 0.9
            obstacle_rating = "minimal"
        elif obstacle_count <= 5 and total_obstacle_ratio < 0.3:
            obstacle_efficiency = 0.75
            obstacle_rating = "moderate"
        else:
            obstacle_efficiency = 0.5
            obstacle_rating = "significant"
            solar_analysis["warnings"].append(f"High obstacle density: {obstacle_count} obstacles covering {total_obstacle_ratio*100:.1f}% of roof")
        
        # 5. OVERALL SOLAR SUITABILITY
        overall_efficiency = azimuth_efficiency * tilt_efficiency * area_efficiency * obstacle_efficiency
        
        if overall_efficiency >= 0.85:
            efficiency_rating = "excellent"
            optimal_for_solar = True
        elif overall_efficiency >= 0.7:
            efficiency_rating = "good"
            optimal_for_solar = True
        elif overall_efficiency >= 0.5:
            efficiency_rating = "fair"
            optimal_for_solar = True
        else:
            efficiency_rating = "poor"
            optimal_for_solar = False
        
        # 6. GENERATE RECOMMENDATIONS
        recommendations = roof_recommendations.copy()
        
        if azimuth_deviation > 45:
            recommendations.append("Consider ground-mounted or carport solar installation for better orientation")
        
        if obstacle_count > 3:
            recommendations.append("Use power optimizers or micro-inverters to minimize shading impact")
            recommendations.append("Consider obstacle removal if feasible")
        
        if area_efficiency < 0.8:
            recommendations.append("Maximize panel density with high-efficiency modules")
        
        if confidence < 0.1:
            recommendations.append("Low orientation confidence - verify building alignment manually")
        
        # 7. BUILD RESPONSE
        solar_analysis.update({
            "optimal_for_solar": optimal_for_solar,
            "efficiency_rating": efficiency_rating,
            "overall_efficiency": round(overall_efficiency, 3),
            "recommendations": recommendations,
            "solar_metrics": {
                "azimuth_deviation_degrees": round(azimuth_deviation, 1),
                "azimuth_efficiency": round(azimuth_efficiency, 3),
                "azimuth_rating": azimuth_rating,
                "tilt_efficiency": round(tilt_efficiency, 3),
                "tilt_rating": tilt_rating,
                "area_efficiency": round(area_efficiency, 3),
                "area_rating": area_rating,
                "obstacle_efficiency": round(obstacle_efficiency, 3),
                "obstacle_rating": obstacle_rating,
                "obstacle_count": obstacle_count,
                "total_obstacle_ratio": round(total_obstacle_ratio, 3),
                "optimal_tilt_angle": round(latitude, 1) if roof_type.lower() == "flat" else "fixed_by_roof",
                "estimated_capacity_factor": round(overall_efficiency * 0.85, 3)  # Rough capacity factor estimate
            }
        })
        
        return solar_analysis
        
    except Exception as e:
        logger.error(f"Error in solar panel analysis: {str(e)}")
        return {
            "optimal_for_solar": False,
            "efficiency_rating": "error",
            "error": str(e),
            "recommendations": ["Unable to perform solar analysis"],
            "warnings": ["Solar analysis failed"],
            "solar_metrics": {}
        }

# ────────────────────────────────────────────────────────────
# ENHANCED SOLAR PANEL ANGLE OPTIMIZATION
# ────────────────────────────────────────────────────────────
def calculate_optimal_solar_angles(azimuth_info: Dict, roof_type: str, latitude: float = 35.0, optimize_for: str = "annual") -> Dict:
    """
    Calculate optimal solar panel angles considering multiple factors.
    
    Args:
        azimuth_info: Building orientation information
        roof_type: Type of roof ('flat' or 'tilted')
        latitude: Geographic latitude
        optimize_for: Optimization target ('annual', 'summer', 'winter')
    
    Returns:
        Dictionary with optimal angle recommendations
    """
    
    def solar_efficiency_by_angle(tilt_deg: float, azimuth_deg: float, lat: float) -> float:
        """Simplified solar efficiency calculation based on angles."""
        import math
        
        # Convert to radians
        tilt_rad = math.radians(tilt_deg)
        azimuth_rad = math.radians(azimuth_deg)
        lat_rad = math.radians(lat)
        
        # Simplified solar position model (summer solstice approximation)
        sun_elevation = math.radians(90 - lat + 23.5)  # Summer solstice
        
        # Calculate angle between panel normal and sun rays
        cos_incidence = (
            math.sin(sun_elevation) * math.cos(tilt_rad) +
            math.cos(sun_elevation) * math.sin(tilt_rad) * math.cos(azimuth_rad)
        )
        
        # Efficiency is proportional to cosine of incidence angle
        return max(0, cos_incidence)
    
    results = {
        "optimal_tilt": None,
        "optimal_azimuth": 180.0,  # Always south for Northern Hemisphere
        "efficiency_gain": 0.0,
        "recommendations": [],
        "angle_analysis": {}
    }
    
    try:
        # Get building azimuth
        building_azimuth = azimuth_info.get('azimuth_angle', 180.0)
        confidence = azimuth_info.get('confidence', 0.0)
        
        # Calculate optimal tilt angles for different scenarios
        if optimize_for == "annual":
            # Annual optimization: tilt ≈ latitude
            optimal_tilt = latitude
        elif optimize_for == "summer":
            # Summer optimization: lower tilt (latitude - 15°)
            optimal_tilt = max(0, latitude - 15)
        elif optimize_for == "winter":
            # Winter optimization: higher tilt (latitude + 15°)
            optimal_tilt = min(90, latitude + 15)
        else:
            optimal_tilt = latitude
        
        results["optimal_tilt"] = round(optimal_tilt, 1)
        
        # For flat roofs: Can achieve optimal angles
        if roof_type.lower() == "flat":
            # Calculate efficiency with optimal angles
            optimal_efficiency = solar_efficiency_by_angle(optimal_tilt, 180.0, latitude)
            
            # Calculate efficiency with building orientation (if forced to align)
            building_efficiency = solar_efficiency_by_angle(optimal_tilt, building_azimuth, latitude)
            
            # Calculate efficiency gain from optimal positioning
            if confidence > 0.1:  # Only if we trust the orientation
                efficiency_gain = (optimal_efficiency - building_efficiency) / building_efficiency * 100
                results["efficiency_gain"] = round(efficiency_gain, 1)
                
                if abs(building_azimuth - 180) > 30:  # If building is significantly off-south
                    results["recommendations"].append(
                        f"Install panels facing south (180°) instead of building orientation ({building_azimuth:.1f}°) "
                        f"for {efficiency_gain:.1f}% efficiency gain"
                    )
                else:
                    results["recommendations"].append(
                        f"Building orientation is acceptable for solar panels ({building_azimuth:.1f}°)"
                    )
            else:
                results["recommendations"].append(
                    "Low orientation confidence - orient panels due south (180°) for best results"
                )
            
            # Seasonal recommendations
            results["recommendations"].extend([
                f"Optimal year-round tilt: {optimal_tilt:.1f}° (≈ latitude)",
                f"Summer optimization: {max(0, latitude - 15):.1f}° tilt",
                f"Winter optimization: {min(90, latitude + 15):.1f}° tilt",
                "Consider adjustable mounting systems for seasonal optimization"
            ])
            
        else:  # Tilted roof
            # Must work with existing roof angle - analyze roof slope
            results["recommendations"].extend([
                "Panel angle fixed by roof structure",
                f"If roof tilt is close to {optimal_tilt:.1f}°, efficiency will be optimal",
                "Consider panel-level power optimization (micro-inverters)",
                "Verify roof slope matches local solar requirements"
            ])
        
        # Detailed angle analysis
        test_tilts = [0, 15, 30, 45, 60, 90]
        test_azimuths = [135, 150, 165, 180, 195, 210, 225]  # SE to SW range
        
        angle_analysis = {}
        for tilt in test_tilts:
            angle_analysis[f"tilt_{tilt}"] = {}
            for azimuth in test_azimuths:
                efficiency = solar_efficiency_by_angle(tilt, azimuth, latitude)
                angle_analysis[f"tilt_{tilt}"][f"azimuth_{azimuth}"] = round(efficiency, 3)
        
        results["angle_analysis"] = angle_analysis
        
        # Best angle combination
        best_efficiency = 0
        best_combo = None
        for tilt in test_tilts:
            for azimuth in test_azimuths:
                eff = solar_efficiency_by_angle(tilt, azimuth, latitude)
                if eff > best_efficiency:
                    best_efficiency = eff
                    best_combo = (tilt, azimuth)
        
        if best_combo:
            results["theoretical_best"] = {
                "tilt": best_combo[0],
                "azimuth": best_combo[1],
                "efficiency": round(best_efficiency, 3)
            }
        
        return results
        
    except Exception as e:
        logger.error(f"Error in optimal angle calculation: {str(e)}")
        return {
            "optimal_tilt": latitude,
            "optimal_azimuth": 180.0,
            "error": str(e),
            "recommendations": ["Use standard angles: south-facing with tilt = latitude"],
            "angle_analysis": {}
        }

# ────────────────────────────────────────────────────────────
# SOLAR PANEL GRID MECHANISM
# ────────────────────────────────────────────────────────────
class SolarPanelGrid:
    def __init__(self, panel_width_m=2.094, panel_height_m=1.038, panel_power=550):
        self.panel_width_m = panel_width_m
        self.panel_height_m = panel_height_m
        self.panel_power = panel_power
        self.shading_distance_factor = 2.5

    def calculate_panel_dimensions_px(self, meters_per_pixel: float):
        if meters_per_pixel is None or meters_per_pixel <= 0:
            meters_per_pixel = 0.1
        panel_width_px = int(self.panel_width_m / meters_per_pixel)
        panel_height_px = int(self.panel_height_m / meters_per_pixel)
        return panel_width_px, panel_height_px

    def generate_grid_portrait(self, usable_mask, azimuth, meters_per_pixel, obstacles_mask=None, max_panels=None, spacing=0.3):
        panel_width_px, panel_height_px = self.calculate_panel_dimensions_px(meters_per_pixel)
        grid_width = panel_height_px
        grid_height = panel_width_px
        return self._generate_grid_internal(usable_mask, azimuth, grid_width, grid_height, "portrait", obstacles_mask, max_panels, spacing)

    def generate_grid_landscape(self, usable_mask, azimuth, meters_per_pixel, obstacles_mask=None, max_panels=None, spacing=0.3):
        panel_width_px, panel_height_px = self.calculate_panel_dimensions_px(meters_per_pixel)
        grid_width = panel_width_px
        grid_height = panel_height_px
        return self._generate_grid_internal(usable_mask, azimuth, grid_width, grid_height, "landscape", obstacles_mask, max_panels, spacing)
    def _generate_grid_internal(self, usable_mask, azimuth, grid_width, grid_height, mode, obstacles_mask=None, max_panels=None, spacing=0.3):
        import cv2
        import numpy as np
        if usable_mask is None or np.sum(usable_mask) == 0:
            return {
                "mode": mode,
                "panel_count": 0,
                "panels": [],
                "panel_strings": [],
                "grid_lines": [],
                "total_power": 0,
                "error": "No usable area"
            }
        azimuth_deviation = abs(azimuth - 180.0)
        if azimuth_deviation > 180:
            azimuth_deviation = 360 - azimuth_deviation

        # Convert spacing from meters to pixels
        meters_per_pixel = getattr(self, 'meters_per_pixel', None) or 0.1
        if 'meters_per_pixel' in locals() and locals()['meters_per_pixel']:
            meters_per_pixel = locals()['meters_per_pixel']
        panel_spacing_px = int(spacing / meters_per_pixel) if meters_per_pixel else 0

        row_spacing = grid_height + panel_spacing_px  # Only apply spacing between rows (vertical), not columns

        # Robust edge spacing: erode usable_mask by edge_spacing_px
        edge_spacing_m = 0.5
        edge_spacing_px = int(edge_spacing_m / meters_per_pixel) if meters_per_pixel else 0
        if edge_spacing_px > 0:
            kernel = np.ones((edge_spacing_px * 2 + 1, edge_spacing_px * 2 + 1), np.uint8)
            eroded_mask = cv2.erode(usable_mask.astype(np.uint8), kernel, iterations=1)
        else:
            eroded_mask = usable_mask.copy()

        # Use eroded mask for placement
        rows, cols = np.where(eroded_mask > 0)
        if len(rows) == 0:
            return {
                "mode": mode,
                "panel_count": 0,
                "panels": [],
                "panel_strings": [],
                "grid_lines": [],
                "total_power": 0,
                "error": "No usable pixels after edge spacing"
            }
        min_row, max_row = int(np.min(rows)), int(np.max(rows))
        min_col, max_col = int(np.min(cols)), int(np.max(cols))

        panel_strings = []
        grid_lines = []
        total_panels_placed = 0
        current_row = min_row
        string_id = 0

        while current_row + grid_height <= max_row:
            if max_panels is not None and total_panels_placed >= max_panels:
                break
            current_col = min_col
            current_string = []
            col_index = 0
            while current_col + grid_width <= max_col:
                if max_panels is not None and total_panels_placed >= max_panels:
                    break
                panel_corners = [
                    [current_col, current_row],
                    [current_col + grid_width, current_row],
                    [current_col + grid_width, current_row + grid_height],
                    [current_col, current_row + grid_height]
                ]
                center_x = current_col + grid_width // 2
                center_y = current_row + grid_height // 2
                test_points = [
                    (center_x, center_y),
                    (current_col + 2, current_row + 2),
                    (current_col + grid_width - 2, current_row + grid_height - 2)
                ]
                valid_panel = True
                for px, py in test_points:
                    if px < 0 or py < 0 or px >= eroded_mask.shape[1] or py >= eroded_mask.shape[0]:
                        valid_panel = False
                        break
                    if eroded_mask[py, px] == 0:
                        valid_panel = False
                        break
                    if obstacles_mask is not None and obstacles_mask[py, px] > 0:
                        valid_panel = False
                        break
                if valid_panel:
                    panel_data = {
                        "corners": panel_corners,
                        "center": [center_x, center_y],
                        "string_id": string_id,
                        "position_in_string": col_index,
                        "power": self.panel_power
                    }
                    current_string.append(panel_data)
                    total_panels_placed += 1
                current_col += grid_width  # no extra spacing between columns
                col_index += 1
            if current_string:
                panel_strings.append({
                    "string_id": string_id,
                    "panel_count": len(current_string),
                    "panels": current_string,
                    "total_power": len(current_string) * self.panel_power,
                    "row_position": current_row
                })
            current_row += row_spacing  # no extra spacing between rows
            string_id += 1

        all_panels = []
        for string in panel_strings:
            all_panels.extend(string["panels"])

        return {
            "mode": mode,
            "panel_count": len(all_panels),
            "panels": all_panels,
            "panel_strings": panel_strings,
            "string_count": len(panel_strings),
            "grid_lines": [],
            "total_power": len(all_panels) * self.panel_power,
            "grid_spacing": row_spacing,
            "panel_dimensions_px": [grid_width, grid_height],
            "panel_dimensions_m": [self.panel_width_m, self.panel_height_m] if mode == "landscape" else [self.panel_height_m, self.panel_width_m],
            "azimuth_deviation": azimuth_deviation,
            "shading_optimized": True
        }

    def compare_orientations(self, usable_mask, azimuth, meters_per_pixel, obstacles_mask=None, max_panels=None, portrait_spacing=0.3, landscape_spacing=0.3):
        portrait_result = self.generate_grid_portrait(usable_mask, azimuth, meters_per_pixel, obstacles_mask, max_panels, spacing=portrait_spacing)
        landscape_result = self.generate_grid_landscape(usable_mask, azimuth, meters_per_pixel, obstacles_mask, max_panels, spacing=landscape_spacing)
        if max_panels is not None:
            portrait_count = portrait_result["panel_count"]
            landscape_count = landscape_result["panel_count"]
            if portrait_count <= max_panels and landscape_count <= max_panels:
                best_result = portrait_result if portrait_count >= landscape_count else landscape_result
            elif portrait_count <= max_panels:
                best_result = portrait_result
            elif landscape_count <= max_panels:
                best_result = landscape_result
            else:
                portrait_diff = abs(portrait_count - max_panels)
                landscape_diff = abs(landscape_count - max_panels)
                best_result = portrait_result if portrait_diff <= landscape_diff else landscape_result
        else:
            if portrait_result["panel_count"] >= landscape_result["panel_count"]:
                best_result = portrait_result
            else:
                best_result = landscape_result
        best_result["comparison"] = {
            "portrait_panels": portrait_result["panel_count"],
            "landscape_panels": landscape_result["panel_count"],
            "chosen": best_result["mode"],
            "max_panels_requested": max_panels
        }
        return best_result, portrait_result, landscape_result

def create_panel_grid_visualization(img: np.ndarray, grid_result: Dict, usable_polys: List[List[List[int]]], show_grid_lines: bool = True) -> np.ndarray:
    """Create clean visualization of solar panels with dark blue rectangles and visible spacing."""
    
    if not grid_result or grid_result.get("panel_count", 0) == 0:
        return img.copy()
    
    vis_img = img.copy()
    
    # Dark blue color for solar panels (realistic solar panel color)
    panel_color = (80, 30, 0)  # Dark blue in BGR format (B=80, G=30, R=0)
    
    # Draw solar panel strings as simple dark blue rectangles
    panel_strings = grid_result.get("panel_strings", [])
    if panel_strings:
        for string_idx, string_data in enumerate(panel_strings):
            panels_in_string = string_data.get("panels", [])
            
            for panel_idx, panel in enumerate(panels_in_string):
                corners = np.array(panel["corners"], dtype=np.int32)
                
                # Fill panel area with dark blue color
                cv2.fillPoly(vis_img, [corners], panel_color)
                
                # Add subtle border to define panel edges
                cv2.polylines(vis_img, [corners], True, (40, 15, 0), 1)
    
    else:
        # Fallback: draw individual panels if string data not available
        individual_panels = grid_result.get("panels", [])
        
        for i, panel in enumerate(individual_panels):
            corners = np.array(panel["corners"], dtype=np.int32)
            
            # Fill panel area with dark blue color
            cv2.fillPoly(vis_img, [corners], panel_color)
            
            # Add subtle border to define panel edges
            cv2.polylines(vis_img, [corners], True, (40, 15, 0), 1)
    
    return vis_img
    
    return vis_img

def load_panel_image():
    """Load the reference solar panel image."""
    try:
        # Get the directory of this script
        current_dir = os.path.dirname(os.path.abspath(__file__))
        panel_path = os.path.join(current_dir, '..', 'image', 'panel.png')
        
        panel_img = cv2.imread(panel_path)
        if panel_img is None:
            logger.warning(f"Could not load panel image from {panel_path}")
            return None
        
        return panel_img
    except Exception as e:
        logger.warning(f"Error loading panel image: {e}")
        return None

def overlay_panel_image(vis_img: np.ndarray, corners: np.ndarray, panel_img: np.ndarray):
    """Overlay the actual panel image onto the visualization at the specified corners."""
    try:
        if panel_img is None:
            # Fallback to realistic color if panel image not available
            fallback_color = (75, 45, 25)  # Dark blue-gray
            cv2.fillPoly(vis_img, [corners], fallback_color)
            cv2.polylines(vis_img, [corners], True, (60, 60, 60), 2)
            return
        
        # Get panel dimensions and target dimensions
        panel_h, panel_w = panel_img.shape[:2]
        
        # Get bounding rectangle of the target panel area
        x, y, w, h = cv2.boundingRect(corners)
        
        if w <= 0 or h <= 0:
            return
        
        # Resize panel image to fit the target area
        resized_panel = cv2.resize(panel_img, (w, h), interpolation=cv2.INTER_AREA)
        
        # Create a mask for the panel shape
        mask = np.zeros((vis_img.shape[:2]), dtype=np.uint8)
        cv2.fillPoly(mask, [corners], 255)
        
        # Get the region of interest
        roi = vis_img[y:y+h, x:x+w]
        
        # Create mask for the resized area
        roi_mask = mask[y:y+h, x:x+w]
        
        # Blend the panel image with the original image using the mask
        if roi.shape == resized_panel.shape and roi_mask.shape == resized_panel.shape[:2]:
            # Apply the panel image where the mask is white
            roi_mask_3ch = cv2.cvtColor(roi_mask, cv2.COLOR_GRAY2BGR)
            roi_mask_norm = roi_mask_3ch.astype(np.float32) / 255.0
            
            # Blend: panel image where mask is 1, original image where mask is 0
            blended = (resized_panel.astype(np.float32) * roi_mask_norm + 
                      roi.astype(np.float32) * (1.0 - roi_mask_norm))
            
            vis_img[y:y+h, x:x+w] = blended.astype(np.uint8)
        
        # Add a subtle border to define the panel edges
        cv2.polylines(vis_img, [corners], True, (40, 40, 40), 1)
        
    except Exception as e:
        logger.warning(f"Error overlaying panel image: {e}")
        # Fallback to simple colored rectangle
        fallback_color = (75, 45, 25)  # Dark blue-gray
        cv2.fillPoly(vis_img, [corners], fallback_color)
        cv2.polylines(vis_img, [corners], True, (60, 60, 60), 2)

def add_realistic_solar_cell_pattern(img: np.ndarray, corners: np.ndarray, cell_color: tuple):
    """Add realistic solar cell grid pattern to panel."""
    try:
        # Get panel bounding box
        x, y, w, h = cv2.boundingRect(corners)
        
        # Create solar cell grid (typically 6x10 or 6x12 cells for residential panels)
        cells_x = 6
        cells_y = 10
        
        if w > 0 and h > 0:
            cell_width = w // cells_x
            cell_height = h // cells_y
            
            # Draw cell grid lines (subtle but visible)
            for i in range(1, cells_x):
                x_pos = x + i * cell_width
                cv2.line(img, (x_pos, y), (x_pos, y + h), cell_color, 1)
            
            for j in range(1, cells_y):
                y_pos = y + j * cell_height
                cv2.line(img, (x, y_pos), (x + w, y_pos), cell_color, 1)
                
    except Exception:
        pass  # Skip pattern if any errors

def add_realistic_panel_highlight(img: np.ndarray, corners: np.ndarray, highlight_color: tuple):
    """Add subtle 3D highlight to panel for realistic appearance."""
    try:
        # Get panel bounding box
        x, y, w, h = cv2.boundingRect(corners)
        
        # Add top and left edge highlights (simulating sunlight reflection)
        cv2.line(img, (x, y), (x + w, y), highlight_color, 1)      # Top edge
        cv2.line(img, (x, y), (x, y + h), highlight_color, 1)      # Left edge
        
        # Add subtle bottom-right shadow (darker)
        shadow_color = (40, 20, 10)  # Very dark blue
        cv2.line(img, (x + w - 1, y), (x + w - 1, y + h), shadow_color, 1)  # Right edge
        cv2.line(img, (x, y + h - 1), (x + w, y + h - 1), shadow_color, 1)  # Bottom edge
        
    except Exception:
        pass  # Skip highlight if any errors

def add_solar_cell_pattern(img: np.ndarray, corners: np.ndarray):
    """Legacy function - replaced by add_realistic_solar_cell_pattern."""
    pass

def add_panel_highlight(img: np.ndarray, corners: np.ndarray):
    """Legacy function - replaced by add_realistic_panel_highlight."""
    pass

def add_orientation_arrow(vis_img: np.ndarray, corners: np.ndarray, arrow_color: tuple):
    """Add a small arrow showing south-facing direction of the panel."""
    try:
        # Get panel center
        center_x = int(np.mean(corners[:, 0]))
        center_y = int(np.mean(corners[:, 1]))
        
        # Get panel dimensions to size the arrow appropriately
        x, y, w, h = cv2.boundingRect(corners)
        
        # Arrow points south (downward in image coordinates)
        # Make arrow size proportional to panel size but visible
        arrow_length = min(w, h) // 3
        if arrow_length < 3:
            arrow_length = 3
            
        # Arrow points downward (south)
        arrow_start = (center_x, center_y - arrow_length // 2)
        arrow_end = (center_x, center_y + arrow_length // 2)
        
        # Draw main arrow line
        cv2.line(vis_img, arrow_start, arrow_end, arrow_color, 2)
        
        # Draw arrowhead
        arrowhead_size = max(2, arrow_length // 3)
        cv2.line(vis_img, arrow_end, (center_x - arrowhead_size, center_y + arrow_length // 2 - arrowhead_size), arrow_color, 2)
        cv2.line(vis_img, arrow_end, (center_x + arrowhead_size, center_y + arrow_length // 2 - arrowhead_size), arrow_color, 2)
        
    except Exception:
        pass  # Skip arrow if any errors


def create_solar_panel_placement_visualization(
    base_img: np.ndarray,
    roof_polygon: List[List[int]], 
    usable_polygon: List[List[List[int]]], 
    obstacles: List[Dict], 
    panel_positions: List[Dict]
) -> np.ndarray:
    """Create a visualization showing the roof area with placed solar panels on the original image."""
    
    img = base_img.copy()
    height, width = img.shape[:2]
    
    def transform_point(point):
        x = max(0, min(width - 1, int(point[0])))
        y = max(0, min(height - 1, int(point[1])))
        return (x, y)
    
    if roof_polygon:
        roof_pts = np.array([transform_point(p) for p in roof_polygon], dtype=np.int32)
        cv2.fillPoly(img, [roof_pts], (220, 220, 220))
        cv2.polylines(img, [roof_pts], True, (100, 100, 100), 2)
    
    for poly in (usable_polygon or []):
        if poly and len(poly) >= 3:
            usable_pts = np.array([transform_point(p) for p in poly], dtype=np.int32)
            cv2.fillPoly(img, [usable_pts], (200, 255, 200))
            cv2.polylines(img, [usable_pts], True, (0, 150, 0), 2)
    
    # Draw obstacles (red)
    for obstacle in obstacles:
        if 'polygon' in obstacle:
            obs_pts = np.array([transform_point(p) for p in obstacle['polygon']], dtype=np.int32)
            cv2.fillPoly(img, [obs_pts], (200, 200, 255))  # Light red
            cv2.polylines(img, [obs_pts], True, (0, 0, 200), 2)  # Red border
    
    # Draw solar panels (dark blue)
    panel_color = (139, 69, 19)  # Dark blue in BGR format
    panel_border_color = (80, 40, 10)  # Darker blue border
    
    for panel in panel_positions:
        center_x = panel.get('center_x', 0)
        center_y = panel.get('center_y', 0)
        
        # Transform center point
        transformed_center = transform_point([center_x, center_y])
        
        # Create a small rectangle representing the panel
        panel_width = int(6 * scale) if scale > 0.1 else 6
        panel_height = int(3 * scale) if scale > 0.1 else 3
        
        # Ensure minimum visibility
        panel_width = max(panel_width, 4)
        panel_height = max(panel_height, 2)
        
        # Calculate rectangle corners
        x1 = transformed_center[0] - panel_width // 2
        y1 = transformed_center[1] - panel_height // 2
        x2 = transformed_center[0] + panel_width // 2
        y2 = transformed_center[1] + panel_height // 2
        
        # Draw panel as filled rectangle
        cv2.rectangle(img, (x1, y1), (x2, y2), panel_color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), panel_border_color, 1)
    
    # Add legend/text info
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    font_thickness = 1
    
    # Legend
    y_offset = 15
    cv2.putText(img, f"Solar Panels: {len(panel_positions)}", (10, y_offset), font, font_scale, (0, 0, 0), font_thickness)
    y_offset += 15
    cv2.putText(img, f"Obstacles: {len(obstacles)}", (10, y_offset), font, font_scale, (0, 0, 0), font_thickness)
    
    # Color legend (small squares with labels)
    legend_y = height - 60
    # Usable area legend
    cv2.rectangle(img, (10, legend_y), (20, legend_y + 10), (200, 255, 200), -1)
    cv2.putText(img, "Usable Area", (25, legend_y + 8), font, font_scale, (0, 0, 0), font_thickness)
    
    # Obstacle legend
    legend_y += 15
    cv2.rectangle(img, (10, legend_y), (20, legend_y + 10), (200, 200, 255), -1)
    cv2.putText(img, "Obstacles", (25, legend_y + 8), font, font_scale, (0, 0, 0), font_thickness)
    
    # Panel legend
    legend_y += 15
    cv2.rectangle(img, (10, legend_y), (20, legend_y + 10), panel_color, -1)
    cv2.putText(img, "Solar Panels", (25, legend_y + 8), font, font_scale, (0, 0, 0), font_thickness)
    
    return img
