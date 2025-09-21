#!/usr/bin/env python3
"""
Fingerprint Enhancement Demo
Demonstrates the usage of different enhancement methods
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from fixed_fingerprint_enhancer import FixedFingerprintEnhancer
from hong_wan_jain_enhancer import FingerprintEnhancer
from batch_enhancer import AdvancedBatchFingerprintEnhancer

def demo_single_image_enhancement():
    """Demonstrate single image enhancement with all methods"""
    print("🔬 Single Image Enhancement Demo")
    print("=" * 50)
    
    # Load sample image
    sample_path = "../data/sample_images/fingerprint_capture_-1_20250912_130957.bmp"
    if not os.path.exists(sample_path):
        print("❌ Sample image not found. Please ensure sample images are in data/sample_images/")
        return
    
    image = cv2.imread(sample_path)
    if image is None:
        print("❌ Could not load image")
        return
    
    # Initialize enhancer
    enhancer = FixedFingerprintEnhancer()
    
    print(f"📸 Processing: {os.path.basename(sample_path)}")
    print(f"📏 Image size: {image.shape[1]}x{image.shape[0]} pixels")
    
    # Convert to grayscale for display
    if len(image.shape) == 3:
        original_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        original_gray = image
    
    # Apply all enhancement methods
    methods = {
        'Fixed Gabor (Best)': 'enhanced_gabor',
        'CLAHE + Adaptive': 'clahe_adaptive',
        'Ridge Enhancement': 'ridge_enhancement',
        'Contrast Stretching': 'contrast_stretch',
        'Unsharp Masking': 'unsharp_mask',
        'Multi-Scale': 'multi_scale'
    }
    
    results = {}
    for name, method in methods.items():
        print(f"\n🚀 Applying {name}...")
        enhanced = enhancer.enhance_image(image, method)
        results[name] = enhanced
    
    # Display results
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    fig.suptitle('Fingerprint Enhancement Results Comparison', fontsize=16, fontweight='bold')
    
    # Original
    axes[0, 0].imshow(original_gray, cmap='gray')
    axes[0, 0].set_title('Original Image', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    
    # Enhanced versions
    positions = [(0, 1), (0, 2), (0, 3), (1, 0), (1, 1), (1, 2)]
    method_names = list(results.keys())
    
    for i, (name, enhanced) in enumerate(results.items()):
        if i < len(positions):
            row, col = positions[i]
            axes[row, col].imshow(enhanced, cmap='gray')
            axes[row, col].set_title(name, fontsize=10, fontweight='bold')
            axes[row, col].axis('off')
    
    # Hide unused subplot
    axes[1, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig('../results/enhancement_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()
    
    print("\n✅ Single image enhancement demo completed!")
    print("📁 Results saved to: results/enhancement_comparison.png")

def demo_hong_wan_jain():
    """Demonstrate Hong-Wan-Jain algorithm"""
    print("\n🔬 Hong-Wan-Jain Algorithm Demo")
    print("=" * 50)
    
    # Load sample image
    sample_path = "../data/sample_images/fingerprint_capture_-1_20250912_130957.bmp"
    if not os.path.exists(sample_path):
        print("❌ Sample image not found")
        return
    
    image = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        print("❌ Could not load image")
        return
    
    # Initialize Hong-Wan-Jain enhancer
    enhancer = FingerprintEnhancer(block_size=16, gabor_sigma_x=4, gabor_sigma_y=4)
    
    print("🚀 Applying Hong-Wan-Jain algorithm...")
    enhanced, intermediate = enhancer.enhance(image, visualize=True)
    
    print("✅ Hong-Wan-Jain enhancement completed!")
    print(f"📊 Original range: [{image.min()}, {image.max()}]")
    print(f"📊 Enhanced range: [{enhanced.min()}, {enhanced.max()}]")

def demo_batch_processing():
    """Demonstrate batch processing capabilities"""
    print("\n🔬 Batch Processing Demo")
    print("=" * 50)
    
    input_dir = "../data/sample_images"
    output_dir = "../results/batch_enhanced"
    
    if not os.path.exists(input_dir):
        print("❌ Input directory not found")
        return
    
    # Initialize batch processor
    batch_processor = AdvancedBatchFingerprintEnhancer()
    
    print(f"📁 Input directory: {input_dir}")
    print(f"📁 Output directory: {output_dir}")
    
    # Process images
    results = batch_processor.process_batch(
        input_dir=input_dir,
        output_dir=output_dir,
        max_workers=2  # Reduced for demo
    )
    
    print(f"\n✅ Batch processing completed!")
    print(f"📊 Processed {len(results)} images")
    print(f"📁 Enhanced images saved to: {output_dir}")

def main():
    """Main demo function"""
    print("🎯 Fingerprint Enhancement System Demo")
    print("=" * 60)
    print("This demo showcases the capabilities of the fingerprint enhancement system")
    print("=" * 60)
    
    # Create results directory
    os.makedirs("../results", exist_ok=True)
    
    try:
        # Run demos
        demo_single_image_enhancement()
        demo_hong_wan_jain()
        demo_batch_processing()
        
        print("\n🎉 All demos completed successfully!")
        print("📁 Check the results/ directory for enhanced images")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {str(e)}")
        print("Please ensure all dependencies are installed and sample images are available")

if __name__ == "__main__":
    main()
