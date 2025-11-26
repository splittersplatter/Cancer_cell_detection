import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

def CCL(img):

    # --- Threshold to binary ---
    # white borders = 255, cell interior = 0
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # --- Invert so cells become white ---
    inv = cv2.bitwise_not(binary)

    # --- Connected Component Labeling ---
    num_labels, labels = cv2.connectedComponents(inv)

    print("Number of cells found:", num_labels - 1)
    
    return labels, num_labels

def Watershed(img):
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