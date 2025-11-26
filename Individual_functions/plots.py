import matplotlib.pyplot as plt
import numpy as np

def plot(boundary_fds, filled_fds, original_img, labeled_cells, UPSCALING_FACTOR):
    
    # Analyze cells and get fractal dimensions with upscaling
    #print(labeled_cells[0])
    # --- Plotting and Statistics (Unchanged, using robust labels/data) ---
    fig = plt.figure(figsize=(12, 10))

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