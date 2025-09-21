#!/usr/bin/env python3
"""
🔬 Advanced Batch Fingerprint Enhancement System
Processes multiple distorted fingerprint images with sophisticated enhancement algorithms
"""

import cv2
import numpy as np
import os
import glob
from pathlib import Path
import time
from typing import Tuple, List
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed
from skimage import exposure, filters, restoration, morphology
from skimage.metrics import structural_similarity as ssim
from scipy import ndimage

class AdvancedBatchFingerprintEnhancer:
    def __init__(self):
        """Initialize the advanced batch fingerprint enhancer"""
        self.processed_count = 0
        self.total_count = 0
        self.enhancement_stats = []
        
    def enhance_contrast_adaptive(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive contrast enhancement using CLAHE with optimized parameters"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Adaptive CLAHE with dynamic clip limit based on image statistics
        image_std = np.std(image)
        clip_limit = max(2.0, min(8.0, image_std / 10.0))
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        enhanced = clahe.apply(image)
        
        return enhanced
    
    def apply_bilateral_filter_advanced(self, image: np.ndarray) -> np.ndarray:
        """Apply advanced bilateral filtering for noise reduction while preserving edges"""
        # Multi-scale bilateral filtering
        filtered = image.copy()
        
        # First pass - fine details
        filtered = cv2.bilateralFilter(filtered, 9, 80, 80)
        
        # Second pass - medium scale features
        filtered = cv2.bilateralFilter(filtered, 15, 120, 120)
        
        return filtered
    
    def enhance_ridges_advanced(self, image: np.ndarray) -> np.ndarray:
        """Advanced ridge enhancement using multiple morphological operations"""
        # Create structuring elements for different orientations
        kernel_horizontal = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1))
        kernel_vertical = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 9))
        kernel_diagonal1 = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.uint8)
        kernel_diagonal2 = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.uint8)
        
        # Apply morphological operations in different orientations
        enhanced_h = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel_horizontal)
        enhanced_v = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel_vertical)
        enhanced_d1 = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel_diagonal1)
        enhanced_d2 = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel_diagonal2)
        
        # Combine all orientations
        enhanced = np.maximum.reduce([enhanced_h, enhanced_v, enhanced_d1, enhanced_d2])
        
        return enhanced
    
    def apply_unsharp_masking_adaptive(self, image: np.ndarray) -> np.ndarray:
        """Apply adaptive unsharp masking for enhanced sharpness"""
        # Create Gaussian blur
        blurred = cv2.GaussianBlur(image, (9, 9), 2.0)
        
        # Create mask
        mask = image.astype(np.float32) - blurred.astype(np.float32)
        
        # Apply sharpening
        strength = 1.5
        sharpened = image.astype(np.float32) + mask * strength
        
        # Clip to valid range
        sharpened = np.clip(sharpened, 0, 255).astype(np.uint8)
        
        return sharpened
    
    def frequency_enhancement(self, image: np.ndarray) -> np.ndarray:
        """Apply frequency domain enhancement for ridge pattern clarity"""
        # Convert to frequency domain
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        
        # Create frequency filter that enhances ridge frequencies
        rows, cols = image.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create bandpass filter
        mask = np.zeros((rows, cols), dtype=np.float32)
        for i in range(rows):
            for j in range(cols):
                d = np.sqrt((i - crow) ** 2 + (j - ccol) ** 2)
                if 10 <= d <= 50:  # Enhance frequencies typical of fingerprint ridges
                    mask[i, j] = 1.5
                else:
                    mask[i, j] = 1.0
        
        # Apply filter
        f_shift_filtered = f_shift * mask
        
        # Convert back to spatial domain
        f_ishift = np.fft.ifftshift(f_shift_filtered)
        enhanced = np.fft.ifft2(f_ishift)
        enhanced = np.abs(enhanced)
        
        # Normalize to 0-255 range
        enhanced = ((enhanced - enhanced.min()) * 255 / (enhanced.max() - enhanced.min())).astype(np.uint8)
        
        return enhanced
    
    def calculate_enhancement_metrics(self, original: np.ndarray, enhanced: np.ndarray) -> dict:
        """Calculate various quality metrics for the enhancement"""
        # Convert to grayscale if needed
        if len(original.shape) == 3:
            original = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        if len(enhanced.shape) == 3:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        
        # Contrast improvement
        original_std = np.std(original)
        enhanced_std = np.std(enhanced)
        contrast_improvement = enhanced_std / original_std if original_std > 0 else 1.0
        
        # Structural similarity
        similarity = ssim(original, enhanced)
        
        # Edge enhancement metric
        original_edges = cv2.Canny(original, 50, 150)
        enhanced_edges = cv2.Canny(enhanced, 50, 150)
        edge_improvement = np.sum(enhanced_edges) / np.sum(original_edges) if np.sum(original_edges) > 0 else 1.0
        
        # Signal-to-noise ratio improvement (approximated)
        original_snr = np.mean(original) / np.std(original) if np.std(original) > 0 else 1.0
        enhanced_snr = np.mean(enhanced) / np.std(enhanced) if np.std(enhanced) > 0 else 1.0
        snr_improvement = enhanced_snr / original_snr
        
        return {
            'contrast_improvement': contrast_improvement,
            'structural_similarity': similarity,
            'edge_improvement': edge_improvement,
            'snr_improvement': snr_improvement
        }
    
    def enhance_single_image(self, input_path: str, output_dir: str) -> dict:
        """Enhanced processing pipeline for a single image"""
        try:
            # Load image
            original = cv2.imread(input_path)
            if original is None:
                raise ValueError(f"Could not load image: {input_path}")
            
            # Convert to grayscale for processing
            if len(original.shape) == 3:
                gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            else:
                gray = original.copy()
            
            # Store original for metrics
            original_gray = gray.copy()
            
            print(f"   📸 Processing: {Path(input_path).name}")
            
            # Enhancement pipeline
            enhanced = gray.copy()
            
            # Step 1: Adaptive contrast enhancement
            enhanced = self.enhance_contrast_adaptive(enhanced)
            
            # Step 2: Advanced bilateral filtering
            enhanced = self.apply_bilateral_filter_advanced(enhanced)
            
            # Step 3: Frequency domain enhancement
            enhanced = self.frequency_enhancement(enhanced)
            
            # Step 4: Ridge enhancement
            enhanced = self.enhance_ridges_advanced(enhanced)
            
            # Step 5: Adaptive unsharp masking
            enhanced = self.apply_unsharp_masking_adaptive(enhanced)
            
            # Final normalization
            enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
            
            # Save enhanced image
            filename = Path(input_path).stem
            output_path = os.path.join(output_dir, f"{filename}_enhanced.png")
            cv2.imwrite(output_path, enhanced)
            
            # Calculate metrics
            metrics = self.calculate_enhancement_metrics(original_gray, enhanced)
            
            # Update progress
            self.processed_count += 1
            progress = (self.processed_count / self.total_count) * 100
            
            result = {
                'input_path': input_path,
                'output_path': output_path,
                'metrics': metrics,
                'progress': progress,
                'filename': filename
            }
            
            print(f"   ✅ Enhanced: {filename} | Contrast: {metrics['contrast_improvement']:.2f}x | Progress: {progress:.1f}%")
            
            return result
            
        except Exception as e:
            print(f"   ❌ Error processing {input_path}: {str(e)}")
            return {
                'input_path': input_path,
                'output_path': None,
                'metrics': None,
                'progress': (self.processed_count / self.total_count) * 100,
                'error': str(e)
            }
    
    def process_batch(self, input_dir: str, output_dir: str, max_workers: int = 4) -> List[dict]:
        """Process all fingerprint images in the input directory"""
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Find all PNG files
        image_files = glob.glob(os.path.join(input_dir, "*.png"))
        self.total_count = len(image_files)
        self.processed_count = 0
        
        print(f"🔬 Advanced Batch Fingerprint Enhancement")
        print(f"📁 Input Directory: {input_dir}")
        print(f"📁 Output Directory: {output_dir}")
        print(f"📊 Total Images: {self.total_count}")
        print(f"🧠 Processing with {max_workers} workers")
        print("=" * 80)
        
        start_time = time.time()
        results = []
        
        # Process images using thread pool for I/O bound operations
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_path = {
                executor.submit(self.enhance_single_image, img_path, output_dir): img_path 
                for img_path in image_files
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_path):
                result = future.result()
                results.append(result)
                
                # Store successful metrics
                if result.get('metrics'):
                    self.enhancement_stats.append(result['metrics'])
        
        # Calculate and display summary statistics
        end_time = time.time()
        processing_time = end_time - start_time
        
        self.display_summary_statistics(results, processing_time)
        
        return results
    
    def display_summary_statistics(self, results: List[dict], processing_time: float):
        """Display comprehensive summary statistics"""
        successful_results = [r for r in results if r.get('metrics')]
        failed_results = [r for r in results if 'error' in r]
        
        print("\n" + "=" * 80)
        print("📊 BATCH PROCESSING SUMMARY")
        print("=" * 80)
        print(f"⏱️  Total Processing Time: {processing_time:.2f} seconds")
        print(f"📈 Images/Second: {len(results) / processing_time:.2f}")
        print(f"✅ Successfully Enhanced: {len(successful_results)}")
        print(f"❌ Failed: {len(failed_results)}")
        
        if successful_results:
            # Calculate average metrics
            metrics = [r['metrics'] for r in successful_results]
            avg_contrast = np.mean([m['contrast_improvement'] for m in metrics])
            avg_similarity = np.mean([m['structural_similarity'] for m in metrics])
            avg_edge = np.mean([m['edge_improvement'] for m in metrics])
            avg_snr = np.mean([m['snr_improvement'] for m in metrics])
            
            print(f"\n🎯 ENHANCEMENT METRICS:")
            print(f"   📊 Average Contrast Improvement: {avg_contrast:.2f}x")
            print(f"   �� Average Structural Similarity: {avg_similarity:.3f}")
            print(f"   🔲 Average Edge Enhancement: {avg_edge:.2f}x")
            print(f"   �� Average SNR Improvement: {avg_snr:.2f}x")
            
            # Best and worst performers
            best_contrast = max(metrics, key=lambda x: x['contrast_improvement'])
            worst_contrast = min(metrics, key=lambda x: x['contrast_improvement'])
            
            print(f"\n🏆 PERFORMANCE HIGHLIGHTS:")
            print(f"   �� Best Contrast Enhancement: {best_contrast['contrast_improvement']:.2f}x")
            print(f"   �� Lowest Contrast Enhancement: {worst_contrast['contrast_improvement']:.2f}x")
        
        if failed_results:
            print(f"\n❌ FAILED IMAGES:")
            for failed in failed_results:
                print(f"   🔴 {Path(failed['input_path']).name}: {failed['error']}")
        
        print("=" * 80)

def main():
    """Main function to run the batch enhancement"""
    # Configuration
    input_directory = "/Users/othmanaljumaily/Downloads/distorted_images_dfinger"
    output_directory = "/Users/othmanaljumaily/Downloads/enhanced_fingerprints"
    max_workers = 4  # Adjust based on your system capabilities
    
    # Create enhancer
    enhancer = AdvancedBatchFingerprintEnhancer()
    
    # Process all images
    results = enhancer.process_batch(input_directory, output_directory, max_workers)
    
    print(f"\n🎉 Batch enhancement complete!")
    print(f"📁 Enhanced images saved to: {output_directory}")
    
    return results

if __name__ == "__main__":
    main()
