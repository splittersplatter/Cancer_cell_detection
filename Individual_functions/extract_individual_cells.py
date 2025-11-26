from scipy import ndimage
import numpy as np
from skimage.feature import canny

def extract_cell_boundary(labeled_cells, cell_id, upscale_factor):
    """
    Extracts the clean boundary (perimeter) for a specific cell 
    using Canny edge detection on the upscaled filled cell.
    """
    # 1. Extract and upscale the filled cell
    cell_mask_original = (labeled_cells == cell_id)
    filled_cell_upscaled = ndimage.zoom(
        cell_mask_original.astype(np.float64), 
        upscale_factor, 
        order=0 # Nearest neighbor
    ).astype(bool)
    
    # 2. Use Canny edge detection to find the high-resolution perimeter
    # sigma=1 is a good default for smooth edges.
    # The output is a boolean mask of the perimeter.
    cell_boundary_upscaled = canny(filled_cell_upscaled, sigma=1, low_threshold=0.1, high_threshold=0.5)
    
    return cell_boundary_upscaled

def extract_filled_cell(labeled_cells, cell_id, upscale_factor):
    """Extract filled cell region and upscale it."""
    cell_mask_original = (labeled_cells == cell_id)
    
    # UPSCALING
    filled_cell_upscaled = ndimage.zoom(
        cell_mask_original.astype(np.float64), 
        upscale_factor, 
        order=0 # Nearest neighbor
    ).astype(bool)
    
    return filled_cell_upscaled