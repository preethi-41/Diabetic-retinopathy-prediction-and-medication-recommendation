import torch
import pandas as pd
import numpy as np
from PIL import Image
import os
import argparse
from tqdm import tqdm
import matplotlib.pyplot as plt

from model import SeverityClassifier
from data_loader import preprocess_image, load_image_from_directory
from medication_system import MedicationRecommendationSystem

class DiabeticRetinopathyPredictor:
    def __init__(self, model_path='best_model.pth'):
        self.classifier = SeverityClassifier(model_path)
        self.medication_system = MedicationRecommendationSystem()
        
    def predict_single_image(self, image_path):
        """Predict severity for a single image and return recommendations"""
        # Preprocess image
        image_tensor = preprocess_image(image_path)
        if image_tensor is None:
            return None, "Error: Could not process image"
        
        # Make prediction
        predicted_class, confidence, probabilities = self.classifier.predict(image_tensor)
        
        # Get medication recommendations
        recommendation = self.medication_system.format_recommendation(
            predicted_class, confidence
        )
        
        # Check if emergency referral needed
        emergency_needed, referral_msg = self.medication_system.get_emergency_referral(
            predicted_class
        )
        
        results = {
            'image_path': image_path,
            'predicted_severity': predicted_class,
            'severity_label': self.classifier.severity_labels[predicted_class],
            'confidence': confidence,
            'probabilities': {
                self.classifier.severity_labels[i]: prob 
                for i, prob in enumerate(probabilities)
            },
            'recommendation': recommendation,
            'emergency_referral': emergency_needed,
            'referral_message': referral_msg
        }
        
        return results, None
    
    def predict_batch(self, csv_file, img_dir, output_file='predictions.csv'):
        """Predict severity for all images in the test dataset"""
        # Read CSV file
        df = pd.read_csv(csv_file)
        results = []
        
        print(f"Processing {len(df)} images...")
        
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            image_id = row['id_code']
            image_path = load_image_from_directory(img_dir, image_id)
            
            if image_path is None:
                print(f"Warning: Image {image_id} not found")
                results.append({
                    'id_code': image_id,
                    'predicted_severity': -1,
                    'severity_label': 'Image Not Found',
                    'confidence': 0.0,
                    'emergency_referral': False
                })
                continue
            
            # Predict
            result, error = self.predict_single_image(image_path)
            
            if error:
                print(f"Error processing {image_id}: {error}")
                results.append({
                    'id_code': image_id,
                    'predicted_severity': -1,
                    'severity_label': 'Processing Error',
                    'confidence': 0.0,
                    'emergency_referral': False
                })
            else:
                results.append({
                    'id_code': image_id,
                    'predicted_severity': result['predicted_severity'],
                    'severity_label': result['severity_label'],
                    'confidence': result['confidence'],
                    'emergency_referral': result['emergency_referral']
                })
        
        # Save results to CSV
        results_df = pd.DataFrame(results)
        results_df.to_csv(output_file, index=False)
        print(f"Results saved to {output_file}")
        
        # Print summary statistics
        self._print_summary_statistics(results_df)
        
        return results_df
    
    def _print_summary_statistics(self, results_df):
        """Print summary statistics of predictions"""
        print("\n" + "="*60)
        print("PREDICTION SUMMARY STATISTICS")
        print("="*60)
        
        # Filter out error cases
        valid_results = results_df[results_df['predicted_severity'] >= 0]
        
        if len(valid_results) == 0:
            print("No valid predictions found!")
            return
        
        # Severity distribution
        severity_dist = valid_results['severity_label'].value_counts()
        print("\nSeverity Distribution:")
        for severity, count in severity_dist.items():
            percentage = (count / len(valid_results)) * 100
            print(f"  {severity}: {count} ({percentage:.1f}%)")
        
        # Emergency referrals
        emergency_count = valid_results['emergency_referral'].sum()
        emergency_percentage = (emergency_count / len(valid_results)) * 100
        print(f"\nEmergency Referrals Required: {emergency_count} ({emergency_percentage:.1f}%)")
        
        # Average confidence
        avg_confidence = valid_results['confidence'].mean()
        print(f"Average Confidence: {avg_confidence:.2%}")
        
        # High confidence predictions (>80%)
        high_confidence = valid_results[valid_results['confidence'] > 0.8]
        high_conf_percentage = (len(high_confidence) / len(valid_results)) * 100
        print(f"High Confidence Predictions (>80%): {len(high_confidence)} ({high_conf_percentage:.1f}%)")
        
        print("="*60)
    
    def visualize_prediction(self, image_path, save_path=None):
        """Visualize prediction with probabilities"""
        result, error = self.predict_single_image(image_path)
        
        if error:
            print(f"Error: {error}")
            return
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Display image
        image = Image.open(image_path).convert('RGB')
        ax1.imshow(image)
        ax1.set_title(f"Predicted: {result['severity_label']}\nConfidence: {result['confidence']:.2%}")
        ax1.axis('off')
        
        # Display probabilities
        severities = list(result['probabilities'].keys())
        probs = list(result['probabilities'].values())
        
        bars = ax2.barh(severities, probs)
        ax2.set_xlabel('Probability')
        ax2.set_title('Severity Probabilities')
        ax2.set_xlim(0, 1)
        
        # Color code the bars
        colors = ['green', 'yellow', 'orange', 'red', 'darkred']
        for bar, color in zip(bars, colors):
            bar.set_color(color)
        
        # Add probability values
        for i, (severity, prob) in enumerate(result['probabilities'].items()):
            ax2.text(prob + 0.01, i, f'{prob:.2%}', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to {save_path}")
        
        plt.show()
        
        # Print recommendation
        print(result['recommendation'])

def main():
    parser = argparse.ArgumentParser(description='Diabetic Retinopathy Prediction System')
    parser.add_argument('--mode', choices=['single', 'batch'], required=True,
                       help='Prediction mode: single image or batch processing')
    parser.add_argument('--image', type=str, help='Path to single image (for single mode)')
    parser.add_argument('--csv', type=str, help='Path to CSV file (for batch mode)')
    parser.add_argument('--img_dir', type=str, help='Directory containing images (for batch mode)')
    parser.add_argument('--model', type=str, default='best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--output', type=str, default='predictions.csv',
                       help='Output file for batch predictions')
    parser.add_argument('--visualize', action='store_true',
                       help='Show visualization for single image prediction')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = DiabeticRetinopathyPredictor(args.model)
    
    if args.mode == 'single':
        if not args.image:
            print("Error: --image path required for single mode")
            return
        
        print(f"Predicting for image: {args.image}")
        
        if args.visualize:
            predictor.visualize_prediction(args.image)
        else:
            result, error = predictor.predict_single_image(args.image)
            if error:
                print(f"Error: {error}")
            else:
                print("\n" + "="*60)
                print("DIABETIC RETINOPATHY PREDICTION RESULT")
                print("="*60)
                print(f"Image: {result['image_path']}")
                print(f"Predicted Severity: {result['predicted_severity']} - {result['severity_label']}")
                print(f"Confidence: {result['confidence']:.2%}")
                print(f"\n{result['referral_message']}")
                print("\n" + result['recommendation'])
    
    elif args.mode == 'batch':
        if not args.csv or not args.img_dir:
            print("Error: --csv and --img_dir required for batch mode")
            return
        
        print(f"Batch processing: {args.csv}")
        print(f"Image directory: {args.img_dir}")
        
        results_df = predictor.predict_batch(args.csv, args.img_dir, args.output)

if __name__ == "__main__":
    main()
