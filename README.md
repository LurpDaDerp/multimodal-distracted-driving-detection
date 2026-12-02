# Distracted Driving Detection

This repo holds some of my [precursory experiments](custom_notebooks/) conducted for classifying distracted driving before switching to a non-class-based approach. 
Detection of driver distraction using feature extraction + self-attention achieves 84% accuracy on held-out subjects on the 100-Driver dataset. 

## Overview

This project detects distracted driving behaviors by analyzing driver face, hand, and body pose. A transformer-based architecture combines body landmarks from MediaPipe with CNN visual features to classify driver distraction.

## Architecture

The model leverages three complementary input streams:

- **MediaPipe Landmarks**: Face, hand, and pose keypoints extracted per-frame
- **CNN Features**: EfficientNet/MobileNet encoders extract visual representations from video frames
- **Transformer**: Temporal fusion layer that integrates spatial landmarks and CNN features for inference

## Training

The training pipeline uses **subject-level** splits to ensure that the model does not overfit, and it allow us to see how well the model actually generalizes for subjects not in training data.

## Dataset

Trained on the 100-Driver Dataset
