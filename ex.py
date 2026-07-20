import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy.ndimage import gaussian_filter

def generate_bathymetry():
    # 1. Define coordinate grid (10 km resolution per pixel)
    x = np.linspace(-2500, 5000, 750)
    y = np.linspace(-1500, 1500, 300)
    X, Y = np.meshgrid(x, y)
    
    # 2. Initialize domain with deep ocean depth (4000 m)
    D = np.full_like(X, 4000.0)
    
    # 3. Build unsmoothed base geometry (Set Land = 0 m)
    # South-West Land Block
    D[(X <= 0) & (Y <= 0)] = 0.0
    
    # South Coastline with smooth S-curves for the pinch-out basin
    yc = np.zeros_like(X)
    # Western drop-off curve (x=0 to x=1000)
    m1 = (X > 0) & (X <= 1000)
    yc[m1] = -500 + 500 * np.cos(np.pi * X[m1] / 1000)
    # Flat southern continental boundary
    m2 = (X > 1000) & (X <= 4000)
    yc[m2] = -1000
    # Eastern rise curve (x=4000 to x=5000)
    m3 = (X > 4000) & (X <= 5000)
    yc[m3] = -500 - 500 * np.cos(np.pi * (X[m3] - 4000) / 1000)
    D[(X > 0) & (Y <= yc)] = 0.0
    
    # Horizontal Submarine Peninsula (y=0)
    D[(X > 0) & (X <= 3000) & (Y >= -50) & (Y <= 50)] = 0.0
    
    # Vertical Submarine Ridge separating the northern basins
    D[(X >= -30) & (X <= 30) & (Y > 0) & (Y < 1200)] = 1500.0
    
    # 4. Apply Gaussian filter to smooth the topography
    # sigma=5 corresponds to a 50 km smoothing radius
    D_smooth = gaussian_filter(D, sigma=5)
    
    # 5. Enforce strict, un-smoothed sharp boundary for the top-left land box
    D_smooth[(X <= 0) & (Y >= 1200)] = 0.0
    
    return X, Y, D_smooth

# Generate the 2D array
X, Y, bathy_array = generate_bathymetry()

# ==========================================
# Recreating the exact visual from the image
# ==========================================
fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=120)
ax.set_facecolor('black') # Masked land will show through as black

# Mask out values close to 0 so the black background acts as our solid land
plot_data = np.where(bathy_array < 50, np.nan, bathy_array)

# Plot filled contours using YlGnBu (matches the yellow-green-blue map)
cf = ax.contourf(X, Y, plot_data, levels=np.linspace(0, 4500, 50), 
                 cmap='YlGnBu', extend='max')

# Add thin black topographic contour lines
ax.contour(X, Y, plot_data, levels=[500, 1000, 1500, 2000, 2500, 3000, 3500], 
           colors='black', linewidths=0.5, alpha=0.6)

# Add the "Tracer and momentum sponge" semi-transparent overlay
sponge = patches.Rectangle((0, 1200), 5000, 300, linewidth=0, facecolor='black', alpha=0.35)
ax.add_patch(sponge)

# Add exact text annotations
ax.text(-2300, 1250, 'a.', color='white', fontsize=14)
ax.text(-2300, -1250, 'Smooth', color='white', fontsize=14)
ax.text(2500, 1350, 'Tracer and momentum sponge', color='black', fontsize=10, ha='center', va='center')

# Format axes
ax.set_title("Bathymetry", fontsize=16)
ax.set_xlabel("x (km)", fontsize=12)
ax.set_ylabel("y (km)", fontsize=12)
ax.set_xlim(-2500, 5000)
ax.set_ylim(-1500, 1500)
ax.set_xticks([-2000, 0, 2000, 4000])
ax.set_yticks([-1000, 0, 1000])

# Configure the horizontal colorbar
cbar = fig.colorbar(cf, ax=ax, orientation='horizontal', pad=0.15, aspect=25)
cbar.set_label("Depth (m)", fontsize=12, weight='bold')
cbar.set_ticks([1000, 2000, 3000, 4000])

plt.tight_layout()
plt.show()
