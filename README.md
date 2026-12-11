\# NEUROVISION AI

\### Brain MRI Tumor Classification Using Deep Learning



NEUROVISION AI is a deep-learning-based web application that analyzes brain MRI images and classifies them into four categories using a fine-tuned MobileNetV2 model.



\## Features

\- Upload brain MRI images.

\- Predict one of four image classes.

\- Display class-wise prediction scores.

\- Interactive Streamlit dashboard.

\- Confusion matrix visualization.

\- Class-wise performance analytics.

\- Downloadable classification report.



\## Technologies Used

\- Python

\- TensorFlow / Keras

\- MobileNetV2

\- Streamlit

\- NumPy

\- Pandas

\- Matplotlib

\- Scikit-learn

\- Pillow



\## Model Information

\- Architecture: MobileNetV2 (Transfer Learning)

\- Input image size: 224 × 224

\- Output classes: 4

\- Training images: 5,600

\- Testing images: 1,600



\### Classification Categories

1\. Glioma

2\. Meningioma

3\. No Tumor

4\. Pituitary



\## Model Evaluation



| Metric | Result |

|---|---:|

| Test Accuracy | 82.31% |

| Macro Precision | 83.26% |

| Macro Recall | 82.31% |

| Macro F1-Score | 81.68% |



\## Run Locally



\### 1. Clone the repository

```bash

git clone YOUR\_GITHUB\_REPOSITORY\_URL

cd Brain\_MRI\_Classification

```



\### 2. Create a virtual environment

```bash

python -m venv venv

```



\### 3. Activate it

Windows:

```bash

venv\\Scripts\\activate

```



\### 4. Install dependencies

```bash

pip install -r requirements.txt

```



\### 5. Launch the application

```bash

streamlit run app.py

```



\## Project Structure

```text

Brain\_MRI\_Classification/

│

├── app.py

├── README.md

├── requirements.txt

│

├── models/

│   └── brain\_mri\_model\_v3.keras

│

├── src/

│   ├── train.py

│   ├── evaluate.py

│   ├── predict.py

│   └── preprocess.py

│

├── results/

│   ├── confusion\_matrix.png

│   ├── class\_performance.png

│   └── classification\_report.csv

│

└── dataset/

&#x20;   ├── train/

&#x20;   └── test/

```



\## Limitations

\- This project is an educational and research prototype.

\- Model performance may vary on MRI images from different sources.

\- The model has not been clinically validated.

\- Predictions must not be used for medical diagnosis or treatment decisions.



\## Author

Developed as an AI/ML portfolio project.

