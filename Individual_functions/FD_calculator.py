import numpy as np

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

def calculate_fd(binary_img):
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