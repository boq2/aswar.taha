import numpy as np
import cv2
from scipy import ndimage, signal
from scipy.ndimage import convolve
import matplotlib.pyplot as plt
from skimage import filters
from skimage.morphology import disk, binary_closing
import warnings
warnings.filterwarnings('ignore')

class FingerprintEnhancer:
    """
    Implementation of the Hong-Wan-Jain Fingerprint Enhancement Algorithm (1998)
    
    This algorithm performs fingerprint image enhancement through:
    1. Normalization
    2. Orientation field estimation  
    3. Frequency estimation
    4. Region mask generation
    5. Gabor filtering
    """
    
    def __init__(self, block_size=16, gabor_sigma_x=4, gabor_sigma_y=4):
        self.block_size = block_size
        self.gabor_sigma_x = gabor_sigma_x
        self.gabor_sigma_y = gabor_sigma_y
        
    def normalize_image(self, image, target_mean=100, target_var=100):
        """
        Normalize the input fingerprint image to have specified mean and variance
        """
        image = image.astype(np.float32)
        mean_img = np.mean(image)
        var_img = np.var(image)
        
        if var_img == 0:
            return image
            
        normalized = np.where(image > mean_img,
                            target_mean + np.sqrt((target_var * (image - mean_img)**2) / var_img),
                            target_mean - np.sqrt((target_var * (image - mean_img)**2) / var_img))
        
        return normalized.astype(np.uint8)
    
    def compute_gradients(self, image):
        """
        Compute gradients using Sobel operators
        """
        # Sobel kernels
        kernel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        kernel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
        
        grad_x = cv2.filter2D(image.astype(np.float32), -1, kernel_x)
        grad_y = cv2.filter2D(image.astype(np.float32), -1, kernel_y)
        
        return grad_x, grad_y
    
    def estimate_orientation(self, image, block_size=16, smooth_sigma=1.0):
        """
        Estimate local ridge orientation using gradient-based method
        """
        h, w = image.shape
        orientation = np.zeros((h // block_size, w // block_size))
        
        # Compute gradients
        grad_x, grad_y = self.compute_gradients(image)
        
        # Process each block
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block_grad_x = grad_x[i:i+block_size, j:j+block_size]
                block_grad_y = grad_y[i:i+block_size, j:j+block_size]
                
                # Compute orientation tensor components
                Gxx = np.sum(block_grad_x * block_grad_x)
                Gyy = np.sum(block_grad_y * block_grad_y) 
                Gxy = np.sum(block_grad_x * block_grad_y)
                
                # Compute orientation
                if Gxx != Gyy:
                    theta = 0.5 * np.arctan2(2 * Gxy, Gxx - Gyy)
                else:
                    theta = np.pi / 4
                    
                orientation[i // block_size, j // block_size] = theta
        
        # Smooth orientation field
        if smooth_sigma > 0:
            orientation = ndimage.gaussian_filter(orientation, sigma=smooth_sigma, mode='constant')
            
        return orientation
    
    def estimate_frequency(self, image, orientation, block_size=16, window_size=5):
        """
        Estimate local ridge frequency
        """
        h, w = image.shape
        frequency = np.zeros((h // block_size, w // block_size))
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = image[i:i+block_size, j:j+block_size]
                block_orientation = orientation[i // block_size, j // block_size]
                
                # Create a rotated window perpendicular to ridge orientation
                cos_theta = np.cos(block_orientation)
                sin_theta = np.sin(block_orientation)
                
                # Project the block onto the direction perpendicular to ridge orientation
                projection = []
                for u in range(block_size):
                    for v in range(block_size):
                        # Rotate coordinates
                        x = int(u * cos_theta + v * sin_theta)
                        y = int(-u * sin_theta + v * cos_theta)
                        
                        if 0 <= x < block_size and 0 <= y < block_size:
                            projection.append(block[x, y])
                
                if len(projection) > 1:
                    # Find peaks and valleys to estimate frequency
                    projection = np.array(projection)
                    projection = projection - np.mean(projection)
                    
                    # Use autocorrelation to find dominant frequency
                    autocorr = np.correlate(projection, projection, mode='full')
                    autocorr = autocorr[autocorr.size // 2:]
                    
                    # Find first peak after the center
                    peaks = []
                    for k in range(1, min(len(autocorr) - 1, 20)):
                        if autocorr[k] > autocorr[k-1] and autocorr[k] > autocorr[k+1]:
                            peaks.append(k)
                    
                    if peaks:
                        freq = 1.0 / peaks[0] if peaks[0] > 0 else 0.1
                    else:
                        freq = 0.1  # Default frequency
                else:
                    freq = 0.1
                
                frequency[i // block_size, j // block_size] = freq
        
        return frequency
    
    def create_region_mask(self, image, orientation, frequency, threshold=0.1):
        """
        Create a mask to identify recoverable regions
        """
        h, w = image.shape
        mask = np.ones((h // self.block_size, w // self.block_size), dtype=bool)
        
        # Mark regions with very low frequency or high variance as unrecoverable
        freq_mean = np.mean(frequency)
        freq_std = np.std(frequency)
        
        mask = mask & (frequency > threshold)
        mask = mask & (np.abs(frequency - freq_mean) < 2 * freq_std)
        
        # Apply morphological operations to clean up the mask
        mask = binary_closing(mask, disk(1))
        
        return mask
    
    def create_gabor_kernel(self, theta, freq, sigma_x=4, sigma_y=4, size=32):
        """
        Create a Gabor filter kernel
        """
        cos_theta = np.cos(theta)
        sin_theta = np.sin(theta)
        
        # Create coordinate grids
        x, y = np.meshgrid(np.arange(-size//2, size//2), np.arange(-size//2, size//2))
        
        # Rotate coordinates
        x_rot = x * cos_theta + y * sin_theta
        y_rot = -x * sin_theta + y * cos_theta
        
        # Create Gabor kernel
        gaussian = np.exp(-(x_rot**2 / (2 * sigma_x**2) + y_rot**2 / (2 * sigma_y**2)))
        sinusoidal = np.cos(2 * np.pi * freq * x_rot)
        
        gabor = gaussian * sinusoidal
        gabor = gabor - np.mean(gabor)  # Zero mean
        gabor = gabor / np.sum(np.abs(gabor))  # Normalize
        
        return gabor
    
    def apply_gabor_filter(self, image, orientation, frequency, mask):
        """
        Apply Gabor filters based on local orientation and frequency
        """
        h, w = image.shape
        enhanced = np.copy(image).astype(np.float32)
        
        kernel_size = 32
        half_size = kernel_size // 2
        
        # Pad image
        padded = np.pad(image, half_size, mode='symmetric')
        
        for i in range(0, h, self.block_size):
            for j in range(0, w, self.block_size):
                block_i = i // self.block_size
                block_j = j // self.block_size
                
                if (block_i < mask.shape[0] and block_j < mask.shape[1] and 
                    mask[block_i, block_j]):
                    
                    theta = orientation[block_i, block_j]
                    freq = frequency[block_i, block_j]
                    
                    # Create Gabor kernel
                    gabor_kernel = self.create_gabor_kernel(
                        theta, freq, self.gabor_sigma_x, self.gabor_sigma_y, kernel_size
                    )
                    
                    # Apply filter to the block
                    block_end_i = min(i + self.block_size, h)
                    block_end_j = min(j + self.block_size, w)
                    
                    for bi in range(i, block_end_i):
                        for bj in range(j, block_end_j):
                            # Extract region around pixel
                            region = padded[bi:bi+kernel_size, bj:bj+kernel_size]
                            
                            if region.shape == gabor_kernel.shape:
                                # Apply Gabor filter
                                response = np.sum(region * gabor_kernel)
                                enhanced[bi, bj] = response
        
        return enhanced
    
    def post_process(self, enhanced_image):
        """
        Post-process the enhanced image
        """
        # Clip values to valid range
        enhanced_image = np.clip(enhanced_image, 0, 255)
        
        # Apply histogram equalization for better contrast
        enhanced_image = cv2.equalizeHist(enhanced_image.astype(np.uint8))
        
        return enhanced_image
    
    def enhance(self, image, visualize=False):
        """
        Main enhancement function that applies the complete algorithm
        """
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        print("Step 1: Normalizing image...")
        normalized = self.normalize_image(image)
        
        print("Step 2: Estimating orientation field...")
        orientation = self.estimate_orientation(normalized, self.block_size)
        
        print("Step 3: Estimating frequency field...")
        frequency = self.estimate_frequency(normalized, orientation, self.block_size)
        
        print("Step 4: Creating region mask...")
        mask = self.create_region_mask(normalized, orientation, frequency)
        
        print("Step 5: Applying Gabor filters...")
        enhanced = self.apply_gabor_filter(normalized, orientation, frequency, mask)
        
        print("Step 6: Post-processing...")
        final_enhanced = self.post_process(enhanced)
        
        if visualize:
            self.visualize_results(image, normalized, orientation, frequency, 
                                 mask, enhanced, final_enhanced)
        
        return final_enhanced, {
            'normalized': normalized,
            'orientation': orientation,
            'frequency': frequency,
            'mask': mask,
            'enhanced_raw': enhanced
        }
    
    def visualize_results(self, original, normalized, orientation, frequency, 
                         mask, enhanced_raw, final_enhanced):
        """
        Visualize the enhancement process
        """
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        
        axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(normalized, cmap='gray')
        axes[0, 1].set_title('Normalized Image')
        axes[0, 1].axis('off')
        
        # Visualize orientation field
        h, w = orientation.shape
        y, x = np.mgrid[0:h, 0:w]
        dx = np.cos(orientation) * 0.5
        dy = np.sin(orientation) * 0.5
        axes[0, 2].imshow(normalized[::16, ::16], cmap='gray', alpha=0.3)
        axes[0, 2].quiver(x, y, dx, dy, angles='xy', scale_units='xy', scale=1, color='red')
        axes[0, 2].set_title('Orientation Field')
        axes[0, 2].axis('off')
        
        axes[0, 3].imshow(frequency, cmap='jet')
        axes[0, 3].set_title('Frequency Field')
        axes[0, 3].axis('off')
        
        axes[1, 0].imshow(mask, cmap='gray')
        axes[1, 0].set_title('Region Mask')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(enhanced_raw, cmap='gray')
        axes[1, 1].set_title('Enhanced (Raw)')
        axes[1, 1].axis('off')
        
        axes[1, 2].imshow(final_enhanced, cmap='gray')
        axes[1, 2].set_title('Final Enhanced')
        axes[1, 2].axis('off')
        
        # Show difference
        diff = np.abs(original.astype(np.float32) - final_enhanced.astype(np.float32))
        axes[1, 3].imshow(diff, cmap='hot')
        axes[1, 3].set_title('Enhancement Difference')
        axes[1, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig('fingerprint_enhancement_results.png', dpi=150, bbox_inches='tight')
        plt.show()

# Example usage and testing
def test_enhancement():
    """
    Test the fingerprint enhancement algorithm with synthetic data
    """
    # Create a synthetic fingerprint-like image for testing
    def create_synthetic_fingerprint(size=(256, 256)):
        x, y = np.meshgrid(np.linspace(0, 4*np.pi, size[1]), 
                          np.linspace(0, 4*np.pi, size[0]))
        
        # Create curved ridge pattern
        ridges = np.sin(x + 0.3*np.sin(y)) + 0.5*np.sin(2*x + 0.1*y)
        ridges = (ridges + 1) * 127.5  # Normalize to 0-255
        
        # Add some noise
        noise = np.random.normal(0, 20, size)
        ridges = np.clip(ridges + noise, 0, 255)
        
        return ridges.astype(np.uint8)
    
    # Create test image
    print("Creating synthetic fingerprint for testing...")
    test_image = create_synthetic_fingerprint()
    
    # Initialize enhancer
    enhancer = FingerprintEnhancer(block_size=16, gabor_sigma_x=4, gabor_sigma_y=4)
    
    # Enhance the image
    print("Starting enhancement process...")
    enhanced_image, intermediate_results = enhancer.enhance(test_image, visualize=True)
    
    print(f"Enhancement complete!")
    print(f"Original image shape: {test_image.shape}")
    print(f"Enhanced image shape: {enhanced_image.shape}")
    print(f"Original image range: [{test_image.min()}, {test_image.max()}]")
    print(f"Enhanced image range: [{enhanced_image.min()}, {enhanced_image.max()}]")
    
    return enhanced_image, intermediate_results

if __name__ == "__main__":
    # Run the test
    enhanced, results = test_enhancement()
    
    # You can also load a real fingerprint image like this:
    # image = cv2.imread('fingerprint.jpg', cv2.IMREAD_GRAYSCALE)
    # enhancer = FingerprintEnhancer()
    # enhanced, results = enhancer.enhance(image, visualize=True)
