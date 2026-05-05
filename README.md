# Diabetic Retinopathy Prediction and Medication Recommendation System

A comprehensive deep learning system for detecting diabetic retinopathy severity levels from retinal images and providing personalized medication recommendations based on the predicted severity.

## Features

- **CNN-based Severity Classification**: Uses ResNet50 architecture for accurate diabetic retinopathy severity detection (5 levels)
- **Medication Recommendation System**: Provides personalized treatment recommendations based on severity levels
- **Batch Processing**: Can process entire test datasets efficiently
- **Visualization**: Generates prediction visualizations with probability distributions
- **Emergency Referral Detection**: Identifies cases requiring immediate medical attention

## Severity Levels

- **Level 0**: No Diabetic Retinopathy
- **Level 1**: Mild Non-Proliferative DR
- **Level 2**: Moderate Non-Proliferative DR
- **Level 3**: Severe Non-Proliferative DR
- **Level 4**: Proliferative DR

## Project Structure

```
drp-major/
├── model.py                    # CNN model architecture and classifier
├── data_loader.py              # Data preprocessing and loading utilities
├── medication_system.py        # Medication recommendation system
├── train.py                    # Training script
├── predict.py                  # Prediction/inference script
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## Installation

1. **Clone or download the project files to your local directory**

2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure your dataset is properly structured**:
   ```
   C:/major project/drpdataset/
   ├── train_1.csv              # Training data with image IDs and labels
   ├── test.csv                 # Test data with image IDs
   ├── train_images/            # Training images folder
   └── test_images/             # Test images folder
   ```

## Usage

### 1. Training the Model

Train the CNN model on your dataset:

```bash
python train.py
```

This will:
- Load and preprocess the training data
- Train the ResNet50-based model for 25 epochs
- Save the best model as `best_model.pth`
- Generate training history plots and confusion matrix
- Display classification metrics

### 2. Making Predictions

#### Single Image Prediction

```bash
# Basic prediction
python predict.py --mode single --image "path/to/image.png"

# With visualization
python predict.py --mode single --image "path/to/image.png" --visualize

# Using custom model
python predict.py --mode single --image "path/to/image.png" --model "custom_model.pth"
```

#### Batch Prediction

```bash
# Process entire test dataset
python predict.py --mode batch --csv "C:/major project/drpdataset/test.csv" --img_dir "C:/major project/drpdataset/test_images"

# Custom output file
python predict.py --mode batch --csv "test.csv" --img_dir "test_images" --output "my_predictions.csv"
```

### 3. Output Examples

#### Single Image Output
```
============================================================
DIABETIC RETINOPATHY PREDICTION RESULT
============================================================
Image: path/to/image.png
Predicted Severity: 2 - Moderate Non-Proliferative DR
Confidence: 87.5%

URGENT OPHTHALMOLOGY REFERRAL RECOMMENDED

========================================
DIABETIC RETINOPATHY TREATMENT RECOMMENDATION
========================================

Severity Level: 2 - Moderate Non-Proliferative DR
Urgency: Moderate
Next Eye Examination: 3-6 months

RECOMMENDED MEDICATIONS:
  1. Intensive blood sugar management
  2. ACE inhibitors/ARBs mandatory
  3. High-dose statins
  4. Anti-VEGF injections for macular edema
  5. Consider laser photocoagulation

LIFESTYLE MODIFICATIONS:
  1. Very strict diabetes control
  2. Dietitian consultation
  3. Supervised exercise program
  4. Comprehensive cardiac risk reduction

MONITORING REQUIREMENTS:
  1. Eye exam every 3-6 months
  2. Bi-monthly glucose monitoring
  3. Bi-monthly HbA1c
  4. Monthly blood pressure monitoring
  5. Lipid panel every 3 months
```

#### Batch Processing Output
The system generates a CSV file with:
- `id_code`: Image identifier
- `predicted_severity`: Numerical severity level (0-4)
- `severity_label`: Text description of severity
- `confidence`: Prediction confidence score
- `emergency_referral`: Boolean indicating if emergency referral is needed

## Model Architecture

The system uses a **ResNet50** backbone with custom classification layers:
- Pre-trained on ImageNet for transfer learning
- Modified final fully connected layers for 5-class classification
- Dropout layers for regularization
- AdamW optimizer with learning rate scheduling

## Training Configuration

- **Batch Size**: 32
- **Learning Rate**: 1e-4
- **Epochs**: 25
- **Optimizer**: AdamW
- **Scheduler**: ReduceLROnPlateau
- **Loss Function**: CrossEntropyLoss

## Data Augmentation

Training data augmentation includes:
- Random horizontal flips
- Random rotations (±10 degrees)
- Color jittering
- Random cropping
- Normalization using ImageNet statistics

## Performance Metrics

The system provides:
- Overall accuracy
- Per-class precision, recall, and F1-score
- Confusion matrix visualization
- Training/validation loss and accuracy curves

## Medical Disclaimer

⚠️ **IMPORTANT**: This system is for educational and research purposes only. 
The medication recommendations are generated based on standard clinical guidelines 
but should not replace professional medical advice. Always consult with qualified 
healthcare providers for diagnosis and treatment decisions.

## Emergency Referral Guidelines

The system automatically flags cases requiring urgent medical attention:
- **Level 3+**: Immediate/urgent ophthalmology referral
- **Level 2**: Urgent referral recommended
- **Level 0-1**: Routine follow-up

## System Requirements

- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- Minimum 8GB RAM
- Storage space for dataset and model files

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size in `train.py`
2. **Image not found**: Check file paths and extensions (.png, .jpg, .jpeg)
3. **Model loading errors**: Ensure model file exists and is compatible

### Performance Tips

- Use GPU for training (automatic CUDA detection)
- Ensure sufficient RAM for batch processing
- Use SSD storage for faster image loading

## File Formats Supported

- **Images**: PNG, JPG, JPEG
- **CSV**: Standard comma-separated values with id_code and diagnosis columns

## Citation

If you use this system in your research, please cite:
```
Diabetic Retinopathy Prediction and Medication Recommendation System
CNN-based classification with treatment recommendations
```

## License

This project is for educational and research purposes. Use responsibly and in accordance with medical data privacy regulations.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Verify dataset structure and file paths
3. Ensure all dependencies are properly installed
