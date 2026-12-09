## **README: ASL Letter Recognition from Hand-Skeleton Geometry**

## **Overview**

Classifies ASL letters from the 21 red skeleton nodes drawn on each hand image, using a softmax (multiclass logistic) regression trained from scratch with mini-batch gradient descent. This dataset contains images of the American Sign Language (ASL) alphabet. It's designed for training and testing machine learning models to recognize and classify ASL signs from images.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p outputs cache           # figure and cache folders
```

## How to Run

| Step                                                            | Command                    |
| --------------------------------------------------------------- | -------------------------- |
| Train, evaluate, save model + figures                           | `python ASL_Classifier.py` |
| Live webcam prediction (needs `asl_model.joblib` from training) | `python Camera_Reader.py`  |
| Project report                                                  | `ASL_Project.ipynb`        |

Set `QUICK = True` at the top of `ASL_Classifier.py` for a fast debug run.

## Files

- `ASL_Classifier.py` - node extraction, feature engineering, training, evaluation
- `softmax_gd.py` - softmax classifier, autograd gradients, cross-validation
- `Camera_Reader.py` - real-time webcam demo using MediaPipe hand landmarks
- `requirements.txt` - dependencies

### **Dataset Structure**

The dataset is organized into two main directories:

- **train:** This directory contains the training images, organized into subdirectories for each letter of the ASL alphabet. Each subdirectory has 4000 images of the corresponding letter.
- **test:** This directory contains the testing images, similarly organized into subdirectories for each letter of the ASL alphabet. Each subdirectory has 800 images of the corresponding letter.

### **Image Specifications**

- **Dimensions:** 300x300 pixels
- **Format:** JPEG

### **Notice**

This fork contains the original unaltered data, but also includes machine learning architecture and a real-time webcam demo. If you have any questions, feel free to reach out at tristan[dot]sand[at]northwestern.edu.
