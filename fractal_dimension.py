import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from skimage import measure
from skimage.segmentation import watershed
from skimage.feature import peak_local_max
from skimage.feature import canny
import warnings
# warnings.filterwarnings('ignore')

# --- CONFIGURATION ---
UPSCALING_FACTOR = 8
# Higher factor (e.g., 8) is now viable due to optimization.
# ---------------------

def box_count_optimized(binary_img, box_sizes):
    """
    Optimized box-counting implementation using vectorized slicing and aggregation.
    Significantly faster than the original nested-loop implementation.
    """
    counts = []
    h, w = binary_img.shape
    
    for size in box_sizes:
        # Calculate the number of full boxes needed to cover the image
        n_h = h // size
        n_w = w // size
        
        # 1. Slice the image into non-overlapping box-sized segments
        # This creates a 4D array: (n_h, n_w, size, size)
        slices = binary_img[:n_h*size, :n_w*size].reshape(n_h, size, n_w, size)
        
        # 2. Transpose and reshape to group the pixels within each box
        # Result: (n_h, n_w, size*size) - Each row (size*size) is one box's contents
        grouped_boxes = slices.transpose(0, 2, 1, 3).reshape(-1, size * size)
        
        # 3. Use np.any(axis=1) to check if any pixel is True in each box
        # Then np.sum() to count the number of occupied boxes
        count = np.sum(np.any(grouped_boxes, axis=1))
        
        # --- Handle incomplete edge boxes (optional but more accurate) ---
        # The edge boxes calculation is usually a minor part of the image, 
        # but ensures coverage of the entire image.
        
        # Check remaining area outside of full boxes
        
        # Count boxes in the right strip (width < size)
        if w % size > 0:
            right_strip = binary_img[:n_h*size, n_w*size:]
            for i in range(n_h):
                if np.any(right_strip[i*size:(i+1)*size, :]):
                    count += 1
        
        # Count boxes in the bottom strip (height < size)
        if h % size > 0:
            bottom_strip = binary_img[n_h*size:, :]
            for j in range(n_w):
                if np.any(bottom_strip[:, j*size:(j+1)*size]):
                    count += 1
            
            # Count the bottom-right corner box
            if w % size > 0 and np.any(bottom_strip[:, n_w*size:]):
                count += 1
        # ----------------------------------------------------------------
        
        counts.append(count)
        
    return np.array(counts)

def calculate_fractal_dimension(binary_img):
    """Calculate fractal dimension using the Box-Counting Method."""
    # ... (Rest of the calculation logic remains the same, using the optimized box_count)
    min_size = 2
    max_size = min(binary_img.shape) // 10
    
    box_sizes = np.unique(np.logspace(np.log2(min_size), np.log2(max_size), 
                                      num=15, base=2).astype(int))
    
    if len(box_sizes) < 4:
        # Check if the calculated max_size was too small after filtering unique values
        if min(binary_img.shape) > 100: # Sufficient image size
             # Recalculate with a fixed, smaller set of geometrically spaced boxes if needed
             box_sizes = np.unique(np.array([2, 4, 8, 16, 32, 64, 128]))
             box_sizes = box_sizes[box_sizes < max_size]
        else:
             return None
    
    # Use the optimized box counting function
    counts = box_count_optimized(binary_img, box_sizes)
    
    valid_indices = np.where(counts > 0)[0]
    if len(valid_indices) < 4:
        return None
        
    box_sizes = box_sizes[valid_indices]
    counts = counts[valid_indices]
    
    log_one_over_epsilon = -np.log(box_sizes) 
    log_counts = np.log(counts)
    
    coeffs = np.polyfit(log_one_over_epsilon, log_counts, 1)
    fractal_dim = coeffs[0]
    
    return fractal_dim


def segment_cells_watershed(img):
    """
    Segments individual cells from tightly packed tissues using the Watershed algorithm.
    This replaces the simple connected components approach.
    """
    # 1. Convert/Normalize image
    if img.max() > 1:
        img = img / 255.0
    
    # 2. Create Cell Interior Mask (assuming dark interior)
    # Binary mask of the boundaries (white lines)
    boundary_mask = img > 0.5
    # Cell regions are the inverse (dark interiors)
    cell_regions = ~boundary_mask
    
    # 3. Distance Transform
    # Measures the distance from every pixel to the nearest cell boundary
    distance = ndimage.distance_transform_edt(cell_regions)
    
    # 4. Find Local Maxima (Markers)
    # These points are likely the centers of individual cells
    # 'min_distance' prevents over-segmentation
    coordinates = peak_local_max(
        distance, 
        footprint=np.ones((5, 5)), 
        labels=cell_regions,
        exclude_border=False  # Typically default, but ensures full area is checked
    )

    # 2. Create the binary mask from the coordinates
    # This is the step that replaces the functionality of the non-existent 'indices=False'
    local_maxi = np.zeros(distance.shape, dtype=bool)
    local_maxi[tuple(coordinates.T)] = True

    # 3. Proceed with labeling for Watershed markers
    markers = ndimage.label(local_maxi)[0]

    # 5. Watershed Segmentation
    # The boundaries act as "dams" to separate the markers' regions
    labeled_cells = watershed(-distance, markers, mask=cell_regions)
    
    return labeled_cells, boundary_mask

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

def analyze_cells(image_path, upscale_factor):
    """Main analysis function"""
    # Load image
    img = plt.imread(image_path)
    
    # Convert to grayscale if needed
    if len(img.shape) == 3:
        img = np.mean(img, axis=2)
    
    print("Segmenting cells using Watershed...")
    # Use the new, robust segmentation function
    labeled_cells, boundary_mask = segment_cells_watershed(img)
    
    # Get unique cell IDs (excluding background=0)
    cell_ids = np.unique(labeled_cells)[1:]
    print(f"Found {len(cell_ids)} cells")
    
    boundary_fractal_dims = []
    filled_fractal_dims = []
    
    for i, cell_id in enumerate(cell_ids):
        if i % 50 == 0:
            print(f"Processing cell {i+1}/{len(cell_ids)}...")
        
        cell_boundary = extract_cell_boundary(labeled_cells, cell_id, upscale_factor)
        filled_cell = extract_filled_cell(labeled_cells, cell_id, upscale_factor)
        
        # Filter: check size after upscaling
        if np.sum(cell_boundary) < 100 or np.sum(filled_cell) < 100 * upscale_factor: # Check area/perimeter size
             continue
        
        try:
            fd_boundary = calculate_fractal_dimension(cell_boundary)
            fd_filled = calculate_fractal_dimension(filled_cell)
            
            # --- Additional Filtering for plausible FD values (to handle noisy data) ---
            if fd_boundary is not None and 0.8 <= fd_boundary <= 2.0:
                boundary_fractal_dims.append(fd_boundary)
            
            if fd_filled is not None and 1.0 <= fd_filled <= 2.5:
                filled_fractal_dims.append(fd_filled)
                
        except Exception:
            continue
    
    return np.array(boundary_fractal_dims), np.array(filled_fractal_dims), img, labeled_cells

# Example usage
image_path = 'image3_cropped_cropped.png'

# Analyze cells and get fractal dimensions with upscaling
boundary_fds, filled_fds, original_img, labeled_cells = analyze_cells(image_path, UPSCALING_FACTOR)
print(labeled_cells[0])
# --- Plotting and Statistics (Unchanged, using robust labels/data) ---
fig = plt.figure(figsize=(18, 10))

# 1. Original image
ax1 = plt.subplot(2, 3, 1)
ax1.imshow(original_img, cmap='gray')
ax1.set_title('Original Image', fontsize=14)
ax1.axis('off')

# 2. Segmented cells with colored labels
ax2 = plt.subplot(2, 3, 2)
colored_cells = plt.cm.nipy_spectral(labeled_cells / labeled_cells.max())
ax2.imshow(colored_cells)
ax2.set_title(f'Segmented Cells (n={len(np.unique(labeled_cells))-1})', fontsize=14)
ax2.axis('off')

# 3. Both histograms overlaid
ax3 = plt.subplot(2, 3, 3)
ax3.hist(boundary_fds, bins=25, alpha=0.6, edgecolor='black', color='coral', label='Boundary FD')
ax3.hist(filled_fds, bins=25, alpha=0.6, edgecolor='black', color='steelblue', label='Filled Cell FD')
ax3.set_xlabel('Fractal Dimension', fontsize=12)
ax3.set_ylabel('Number of Cells', fontsize=12)
ax3.set_title('Boundary vs Filled Cell FD', fontsize=14)
ax3.legend()
ax3.grid(axis='y', alpha=0.3)

# 4. Boundary FD histogram
ax4 = plt.subplot(2, 3, 4)
ax4.hist(boundary_fds, bins=30, edgecolor='black', alpha=0.7, color='coral')
ax4.set_xlabel('Fractal Dimension', fontsize=12)
ax4.set_ylabel('Number of Cells', fontsize=12)
mean_boundary = np.mean(boundary_fds) if len(boundary_fds) > 0 else 0
ax4.axvline(mean_boundary, color='red', linestyle='--', linewidth=2, 
            label=f'Mean = {mean_boundary:.3f}')
ax4.set_title(f'Boundary FD (n={len(boundary_fds)} cells)\n(~1.0 = smooth, ~1.5 = irregular)', fontsize=12)
ax4.legend()
ax4.grid(axis='y', alpha=0.3)

# 5. Filled cell FD histogram
ax5 = plt.subplot(2, 3, 5)
ax5.hist(filled_fds, bins=30, edgecolor='black', alpha=0.7, color='steelblue')
ax5.set_xlabel('Fractal Dimension', fontsize=12)
ax5.set_ylabel('Number of Cells', fontsize=12)
mean_filled = np.mean(filled_fds) if len(filled_fds) > 0 else 0
ax5.axvline(mean_filled, color='red', linestyle='--', linewidth=2, 
            label=f'Mean = {mean_filled:.3f}')
ax5.set_title(f'Filled Cell FD (n={len(filled_fds)} cells)\n(~2.0 = space-filling)', fontsize=12)
ax5.legend()
ax5.grid(axis='y', alpha=0.3)

# 6. Scatter plot: Boundary FD vs Filled FD
ax6 = plt.subplot(2, 3, 6)
min_len = min(len(boundary_fds), len(filled_fds))
if min_len > 0:
    ax6.scatter(boundary_fds[:min_len], filled_fds[:min_len], alpha=0.6, s=50, c='purple')
ax6.set_xlabel('Boundary FD', fontsize=12)
ax6.set_ylabel('Filled Cell FD', fontsize=12)
ax6.set_title('Boundary vs Filled FD Correlation', fontsize=12)
ax6.grid(alpha=0.3)
ax6.plot([0.8, 2.5], [0.8, 2.5], 'k--', alpha=0.3, linewidth=1)

plt.tight_layout()

# Print statistics
print(f"\n{'='*60}")
print(f"BOUNDARY FRACTAL DIMENSION (Cell Perimeter):")
print(f"Calculated using {UPSCALING_FACTOR}x Upscaling & Watershed")
print(f"{'='*60}")
if len(boundary_fds) > 0:
    print(f"Mean: {np.mean(boundary_fds):.3f}")
    print(f"Std Dev: {np.std(boundary_fds):.3f}")
    print(f"Min: {np.min(boundary_fds):.3f}")
    print(f"Max: {np.max(boundary_fds):.3f}")
    print(f"Median: {np.median(boundary_fds):.3f}")
else:
    print("No valid boundary FD measurements.")

print(f"\n{'='*60}")
print(f"FILLED CELL FRACTAL DIMENSION (Cell Area):")
print(f"Calculated using {UPSCALING_FACTOR}x Upscaling & Watershed")
print(f"{'='*60}")
if len(filled_fds) > 0:
    print(f"Mean: {np.mean(filled_fds):.3f}")
    print(f"Std Dev: {np.std(filled_fds):.3f}")
    print(f"Min: {np.min(filled_fds):.3f}")
    print(f"Max: {np.max(filled_fds):.3f}")
    print(f"Median: {np.median(filled_fds):.3f}")
else:
    print("No valid filled cell FD measurements.")

plt.show()