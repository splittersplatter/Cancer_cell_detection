from scipy import ndimage
import numpy as np
from skimage.feature import canny
import cv2

def extract_cell_boundary(mask):
    """
    Extracts the clean boundary (perimeter) for a specific cell 
    using Canny edge detection on the upscaled filled cell.
    """
    # 1. Extract and upscale the filled cell
    
    # 2. Use Canny edge detection to find the high-resolution perimeter
    # sigma=1 is a good default for smooth edges.
    # The output is a boolean mask of the perimeter.
    cell_boundary = canny(mask, sigma=1, low_threshold=0.1, high_threshold=0.5)

    return cell_boundary

def extract_filled_cells(labeled_cells, cell_ids, size=128, margin=10):
    """Extract filled cell region and upscale it safely, but ignore regions touching borders."""
    
    all_regions    = []
    for i, cell_id in enumerate(cell_ids):

        mask = (labeled_cells == cell_id).astype(np.uint8)

        ys, xs = np.where(mask)
        if len(ys) == 0:
            return None  # nothing to crop

        h, w = mask.shape

        y_min, y_max = ys.min(), ys.max()
        x_min, x_max = xs.min(), xs.max()

        # ---- NEW: Reject if region touches any border ----
        if (y_min == 0 or
            x_min == 0 or
            y_max == h - 1 or
            x_max == w - 1):
            continue   # or return an empty image, or skip

        # Pad before expanding box
        padded = np.pad(mask, pad_width=margin, mode='constant')
        ys = ys + margin
        xs = xs + margin

        # Expand bounding box
        y1 = ys.min() - margin
        y2 = ys.max() + margin
        x1 = xs.min() - margin
        x2 = xs.max() + margin

        cropped = padded[y1:y2+1, x1:x2+1]
        resized = cv2.resize(cropped.astype(np.uint8), (size, size),
                            interpolation=cv2.INTER_NEAREST)
        resized  = (resized > 0).astype(np.uint8)    

        all_regions.append(resized)

    return all_regions