"""
Facade Filter Module for Building Roof Detection

This module provides functionality to filter out building facades with repeated patterns
(windows, balconies) from satellite imagery to focus on usable roof areas.
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional, Dict
import logging
from sklearn.cluster import DBSCAN
from skimage import feature, filters, morphology, measure
from scipy import ndimage, signal
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)


class FacadeFilter:
    """
    A class to filter out building facades and identify usable roof areas
    """
    
    def __init__(self, 
                 pattern_threshold: float = 0.4,  # More sensitive to patterns
                 min_roof_area: int = 500,
                 texture_window_size: int = 16):  # Smaller window for finer detail
        """
        Initialize the facade filter
        
        Args:
            pattern_threshold: Threshold for pattern detection (0-1)
            min_roof_area: Minimum area for a valid roof segment
            texture_window_size: Window size for texture analysis
        """
        self.pattern_threshold = pattern_threshold
        self.min_roof_area = min_roof_area
        self.texture_window_size = texture_window_size
    
    def detect_repetitive_patterns(self, image: np.ndarray) -> np.ndarray:
        """
        Detect repetitive patterns in the image (windows, balconies)
        
        Args:
            image: Input grayscale image
            
        Returns:
            Binary mask where True indicates repetitive patterns
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)  # Less blur to preserve patterns
        
        # Detect edges using Canny with more sensitive parameters
        edges = cv2.Canny(blurred, 30, 120)  # Lower thresholds for more edge detection
        
        # Create templates for common window/balcony patterns
        patterns = self._create_pattern_templates()
        
        pattern_mask = np.zeros_like(gray, dtype=np.uint8)
        
        for pattern in patterns:
            # Template matching
            result = cv2.matchTemplate(edges, pattern, cv2.TM_CCOEFF_NORMED)
            locations = np.where(result >= self.pattern_threshold)
            
            # Mark detected patterns
            for pt in zip(*locations[::-1]):
                h, w = pattern.shape
                cv2.rectangle(pattern_mask, pt, (pt[0] + w, pt[1] + h), 255, -1)
        
        # Detect grid-like patterns using autocorrelation
        grid_mask = self._detect_grid_patterns(edges)
        
        # Detect vertical facade patterns (windows arranged vertically)
        vertical_facade_mask = self._detect_vertical_facades(gray)
        
        # Detect high edge density areas (facades with lots of windows/details)
        edge_density_mask = self._detect_high_edge_density_areas(image)
        
        # Combine pattern detections
        combined_mask = cv2.bitwise_or(pattern_mask, grid_mask)
        combined_mask = cv2.bitwise_or(combined_mask, vertical_facade_mask)
        combined_mask = cv2.bitwise_or(combined_mask, edge_density_mask)
        
        # Morphological operations to clean up the mask
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
        
        return combined_mask > 0
    
    def _create_pattern_templates(self) -> List[np.ndarray]:
        """Create template patterns for windows and balconies"""
        patterns = []
        
        # Rectangular window template
        window_template = np.zeros((20, 15), dtype=np.uint8)
        cv2.rectangle(window_template, (2, 2), (13, 18), 255, 2)
        patterns.append(window_template)
        
        # Square window template
        square_template = np.zeros((15, 15), dtype=np.uint8)
        cv2.rectangle(square_template, (2, 2), (13, 13), 255, 2)
        patterns.append(square_template)
        
        # Balcony pattern (horizontal line with vertical supports)
        balcony_template = np.zeros((10, 25), dtype=np.uint8)
        cv2.line(balcony_template, (2, 8), (23, 8), 255, 2)
        cv2.line(balcony_template, (2, 2), (2, 8), 255, 1)
        cv2.line(balcony_template, (23, 2), (23, 8), 255, 1)
        patterns.append(balcony_template)
        
        return patterns
    
    def _detect_grid_patterns(self, edges: np.ndarray) -> np.ndarray:
        """
        Detect grid-like patterns using autocorrelation
        
        Args:
            edges: Edge-detected image
            
        Returns:
            Binary mask of grid patterns
        """
        # Compute horizontal and vertical projections
        h_projection = np.sum(edges, axis=1)
        v_projection = np.sum(edges, axis=0)
        
        # Find peaks in projections (indicating regular patterns)
        h_peaks = self._find_regular_peaks(h_projection)
        v_peaks = self._find_regular_peaks(v_projection)
        
        # Create grid mask
        grid_mask = np.zeros_like(edges)
        
        # Mark areas with regular horizontal patterns
        if len(h_peaks) > 2:
            for peak in h_peaks:
                grid_mask[peak-2:peak+2, :] = 255
        
        # Mark areas with regular vertical patterns
        if len(v_peaks) > 2:
            for peak in v_peaks:
                grid_mask[:, peak-2:peak+2] = 255
        
        return grid_mask
    
    def _find_regular_peaks(self, projection: np.ndarray, min_distance: int = 10) -> List[int]:
        """Find regularly spaced peaks in a 1D projection"""
        # Smooth the projection
        smoothed = ndimage.gaussian_filter1d(projection, sigma=2)
        
        # Find peaks
        peaks = []
        for i in range(min_distance, len(smoothed) - min_distance):
            if (smoothed[i] > smoothed[i-min_distance//2] and 
                smoothed[i] > smoothed[i+min_distance//2] and
                smoothed[i] > np.mean(smoothed) * 1.5):
                peaks.append(i)
        
        # Filter for regular spacing
        if len(peaks) < 3:
            return peaks
        
        # Check for regular intervals
        intervals = np.diff(peaks)
        mean_interval = np.mean(intervals)
        std_interval = np.std(intervals)
        
        # Keep peaks with consistent spacing
        if std_interval < mean_interval * 0.3:  # Regular pattern
            return peaks
        else:
            return []
    
    def _detect_vertical_facades(self, gray: np.ndarray) -> np.ndarray:
        """
        Detect vertical facade patterns (buildings with windows arranged vertically)
        
        Args:
            gray: Grayscale image
            
        Returns:
            Binary mask of vertical facade patterns
        """
        h, w = gray.shape
        facade_mask = np.zeros_like(gray, dtype=np.uint8)
        
        # Use smaller windows to scan for repetitive vertical patterns
        window_h, window_w = 60, 40
        
        for y in range(0, h - window_h, 20):
            for x in range(0, w - window_w, 20):
                window = gray[y:y+window_h, x:x+window_w]
                
                # Check for vertical repetitive patterns
                if self._has_vertical_repetition(window):
                    facade_mask[y:y+window_h, x:x+window_w] = 255
        
        return facade_mask
    
    def _has_vertical_repetition(self, window: np.ndarray) -> bool:
        """
        Check if a window has vertical repetitive patterns (like rows of windows)
        """
        # Calculate both horizontal and vertical projections
        h_projection = np.sum(window, axis=1)  # Horizontal lines (window rows)
        v_projection = np.sum(window, axis=0)  # Vertical lines (window columns)
        
        # Smooth the projections
        h_smoothed = ndimage.gaussian_filter1d(h_projection, sigma=1)
        v_smoothed = ndimage.gaussian_filter1d(v_projection, sigma=1)
        
        # Find peaks in both directions
        h_peaks = self._find_projection_peaks(h_smoothed, min_distance=8)
        v_peaks = self._find_projection_peaks(v_smoothed, min_distance=6)
        
        # Check for grid-like pattern (both horizontal and vertical repetition)
        has_h_pattern = len(h_peaks) >= 2
        has_v_pattern = len(v_peaks) >= 2
        
        # If we have both horizontal and vertical patterns, it's likely a facade
        if has_h_pattern and has_v_pattern:
            return True
            
        # Also check for strong horizontal repetition alone (balcony rows)
        if len(h_peaks) >= 3:
            intervals = np.diff(h_peaks)
            if len(intervals) > 1:
                mean_interval = np.mean(intervals)
                std_interval = np.std(intervals)
                if std_interval < mean_interval * 0.3 and 6 <= mean_interval <= 20:
                    return True
        
        return False
    
    def _find_projection_peaks(self, projection: np.ndarray, min_distance: int = 8) -> List[int]:
        """Find peaks in a projection with minimum distance constraint"""
        peaks = []
        mean_val = np.mean(projection)
        threshold = mean_val * 1.15  # Lower threshold for more sensitivity
        
        for i in range(min_distance, len(projection) - min_distance):
            if (projection[i] > projection[i-2] and projection[i] > projection[i+2] and 
                projection[i] > threshold):
                # Check if it's far enough from existing peaks
                if not peaks or min(abs(i - p) for p in peaks) >= min_distance:
                    peaks.append(i)
        
        return peaks
    
    def analyze_texture_uniformity(self, image: np.ndarray) -> np.ndarray:
        """
        Analyze texture uniformity to distinguish roofs from facades
        
        Args:
            image: Input image
            
        Returns:
            Texture uniformity map (higher values = more uniform = likely roof)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        h, w = gray.shape
        uniformity_map = np.zeros_like(gray, dtype=np.float32)
        
        window_size = self.texture_window_size
        half_window = window_size // 2
        
        for y in range(half_window, h - half_window):
            for x in range(half_window, w - half_window):
                # Extract local window
                window = gray[y-half_window:y+half_window, 
                            x-half_window:x+half_window]
                
                # Compute texture features
                # 1. Local variance (lower = more uniform)
                local_var = np.var(window)
                
                # 2. Local binary pattern uniformity
                lbp = feature.local_binary_pattern(window, 8, 1, method='uniform')
                lbp_uniformity = np.sum(lbp <= 8) / (window_size * window_size)
                
                # 3. Gradient magnitude variance
                grad_x = cv2.Sobel(window, cv2.CV_64F, 1, 0, ksize=3)
                grad_y = cv2.Sobel(window, cv2.CV_64F, 0, 1, ksize=3)
                grad_mag = np.sqrt(grad_x**2 + grad_y**2)
                grad_var = np.var(grad_mag)
                
                # Combine features (normalize and invert variance measures)
                uniformity_score = (
                    (1.0 / (1.0 + local_var/1000.0)) * 0.4 +
                    lbp_uniformity * 0.3 +
                    (1.0 / (1.0 + grad_var/1000.0)) * 0.3
                )
                
                uniformity_map[y, x] = uniformity_score
        
        return uniformity_map
    
    def detect_roof_orientation(self, image: np.ndarray) -> np.ndarray:
        """
        Detect surface orientation to distinguish horizontal roofs from vertical facades
        
        Args:
            image: Input image
            
        Returns:
            Orientation map (higher values = more horizontal = likely roof)
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Compute gradients
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        # Compute gradient direction
        grad_direction = np.arctan2(grad_y, grad_x)
        
        # Compute local dominant orientation
        h, w = gray.shape
        orientation_map = np.zeros_like(gray, dtype=np.float32)
        window_size = 16
        half_window = window_size // 2
        
        for y in range(half_window, h - half_window):
            for x in range(half_window, w - half_window):
                local_directions = grad_direction[y-half_window:y+half_window,
                                                x-half_window:x+half_window]
                
                # Compute histogram of orientations
                hist, _ = np.histogram(local_directions, bins=8, range=(-np.pi, np.pi))
                
                # Find dominant orientation
                dominant_bin = np.argmax(hist)
                dominant_angle = -np.pi + (dominant_bin + 0.5) * (2*np.pi/8)
                
                # Score based on how horizontal the dominant orientation is
                # Horizontal surfaces (roofs) should have more horizontal gradients
                horizontalness = 1.0 - abs(np.sin(dominant_angle))
                orientation_map[y, x] = horizontalness
        
        return orientation_map
    
    def filter_facades(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Main method to filter out facades and identify usable roof areas
        
        Args:
            image: Input image
            
        Returns:
            Tuple of (roof_mask, analysis_info)
        """
        logger.info("Starting facade filtering...")
        
        # 1. Detect repetitive patterns
        logger.info("Detecting repetitive patterns...")
        pattern_mask = self.detect_repetitive_patterns(image)
        
        # 2. Analyze texture uniformity
        logger.info("Analyzing texture uniformity...")
        uniformity_map = self.analyze_texture_uniformity(image)
        
        # 3. Detect roof orientation
        logger.info("Detecting surface orientation...")
        orientation_map = self.detect_roof_orientation(image)
        
        # 4. Combine all features
        logger.info("Combining features...")
        
        # Create roof probability map - balanced approach
        roof_probability = (
            (1.0 - pattern_mask.astype(np.float32)) * 0.4 +  # Moderate penalty for patterns
            uniformity_map * 0.3 +                           # Prefer uniform textures  
            orientation_map * 0.3                            # Prefer horizontal surfaces
        )
        
        # Moderate threshold - not too aggressive
        roof_threshold = 0.5
        roof_mask = roof_probability > roof_threshold
        
        # Clean up the mask
        roof_mask = self._cleanup_roof_mask(roof_mask)
        
        # Prepare analysis info
        analysis_info = {
            'pattern_mask': pattern_mask,
            'uniformity_map': uniformity_map,
            'orientation_map': orientation_map,
            'roof_probability': roof_probability,
            'roof_areas_count': len(np.unique(measure.label(roof_mask))) - 1,
            'total_roof_area': np.sum(roof_mask),
            'roof_coverage_ratio': np.sum(roof_mask) / (image.shape[0] * image.shape[1])
        }
        
        logger.info(f"Facade filtering complete. Found {analysis_info['roof_areas_count']} roof areas")
        
        return roof_mask, analysis_info
    
    def _cleanup_roof_mask(self, roof_mask: np.ndarray) -> np.ndarray:
        """Clean up the roof mask by removing small areas and filling holes"""
        
        # Remove small connected components
        labeled_mask = measure.label(roof_mask)
        regions = measure.regionprops(labeled_mask)
        
        cleaned_mask = np.zeros_like(roof_mask)
        for region in regions:
            if region.area >= self.min_roof_area:
                coords = region.coords
                cleaned_mask[coords[:, 0], coords[:, 1]] = True
        
        # Fill small holes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned_mask = cv2.morphologyEx(cleaned_mask.astype(np.uint8), 
                                      cv2.MORPH_CLOSE, kernel)
        
        return cleaned_mask > 0
    
    def visualize_analysis(self, image: np.ndarray, roof_mask: np.ndarray, 
                          analysis_info: Dict) -> np.ndarray:
        """
        Create a visualization of the facade filtering analysis
        
        Args:
            image: Original image
            roof_mask: Detected roof mask
            analysis_info: Analysis information dictionary
            
        Returns:
            Visualization image
        """
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # Original image
        axes[0, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        # Pattern mask
        axes[0, 1].imshow(analysis_info['pattern_mask'], cmap='hot')
        axes[0, 1].set_title('Repetitive Patterns')
        axes[0, 1].axis('off')
        
        # Uniformity map
        axes[0, 2].imshow(analysis_info['uniformity_map'], cmap='viridis')
        axes[0, 2].set_title('Texture Uniformity')
        axes[0, 2].axis('off')
        
        # Orientation map
        axes[1, 0].imshow(analysis_info['orientation_map'], cmap='plasma')
        axes[1, 0].set_title('Surface Orientation')
        axes[1, 0].axis('off')
        
        # Roof probability
        axes[1, 1].imshow(analysis_info['roof_probability'], cmap='RdYlGn')
        axes[1, 1].set_title('Roof Probability')
        axes[1, 1].axis('off')
        
        # Final roof mask overlay
        overlay = image.copy()
        if len(overlay.shape) == 3:
            overlay[roof_mask] = [0, 255, 0]  # Green for roofs
        else:
            overlay = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
            overlay[roof_mask] = [0, 255, 0]
        
        axes[1, 2].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title(f'Detected Roofs ({analysis_info["roof_areas_count"]} areas)')
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        
        # Convert plot to image
        fig.canvas.draw()
        plot_image = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        plot_image = plot_image.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        plt.close(fig)
        
        return plot_image
    
    def _detect_high_edge_density_areas(self, image: np.ndarray) -> np.ndarray:
        """
        Detect areas with high edge density (characteristic of facades with windows)
        
        Args:
            image: Input image
            
        Returns:
            Binary mask where True indicates high edge density areas
        """
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply edge detection
        edges = cv2.Canny(gray, 20, 100)
        
        # Calculate edge density in local windows
        h, w = gray.shape
        edge_density_mask = np.zeros_like(gray, dtype=np.uint8)
        window_size = 30
        
        for y in range(0, h - window_size, 15):
            for x in range(0, w - window_size, 15):
                window_edges = edges[y:y+window_size, x:x+window_size]
                edge_density = np.sum(window_edges > 0) / (window_size * window_size)
                
                # If edge density is high, it's likely a facade
                if edge_density > 0.15:  # 15% of pixels are edges
                    edge_density_mask[y:y+window_size, x:x+window_size] = 255
        
        return edge_density_mask

def apply_facade_filter_to_sam_mask(sam_mask: np.ndarray, image: np.ndarray, 
                                   facade_filter: FacadeFilter) -> np.ndarray:
    """
    Apply facade filtering to a SAM-generated mask
    
    Args:
        sam_mask: Binary mask from SAM
        image: Original image
        facade_filter: Configured FacadeFilter instance
        
    Returns:
        Filtered mask with facades removed
    """
    # Only process areas within the SAM mask
    masked_image = image.copy()
    if len(masked_image.shape) == 3:
        masked_image[~sam_mask] = 0
    else:
        masked_image[~sam_mask] = 0
    
    # Apply facade filtering
    roof_mask, _ = facade_filter.filter_facades(masked_image)
    
    # Combine with original SAM mask
    filtered_mask = sam_mask & roof_mask
    
    return filtered_mask
