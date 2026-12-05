# Image Classification with CNNs on CIFAR-10

Lab project by **Maximilian Dunschede**, December 2026.

A convolutional neural network (CNN) was trained to recognise the 10 classes of the CIFAR-10 dataset (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). Test accuracy improved from **54.0%** with the baseline model to **91.3%** with the final model.

## Results

| Model | Description | Epochs | Test accuracy |
|---|---|---|---|
| 1. Baseline CNN | 1 convolution layer (32 filters), SGD, batch size 512 | 50 | 54.0% |
| 2. Deeper CNN | 2 convolution layers (32 filters), SGD, batch size 512 | 50 | ≈57% |
| 3. Complete VGG | 6 convolution layers (64/128/256 filters), 64 × 64 input, SGD | 10 | 36.5% |
| 4. Improved CNN | 6 convolution layers (32/64/128 filters), data augmentation, batch normalization, dropout, Adam, batch size 64, learning-rate schedule, early stopping | 30 | 86.7% |
| 5. Wide CNN (final) | Model 4 with twice as many filters (64/128/256), dense layer 256 | 60 | **91.3%** |

## Files

| File | Content |
|---|---|
| `Dunschede_Presentation_CIFAR10.pdf` | Presentation (15 slides) |
| `Dunschede_Report_CIFAR10.pdf` | Lab report |
| `cifar10_cnn_lab.py` | All lab code in order: data preparation and models 1 to 5 |
| `streamlit_app/app.py` | Streamlit web app: upload a photo and get the model's prediction |
| `streamlit_app/requirements.txt` | Python packages needed for the app |

## How to run

**Lab code:** open `cifar10_cnn_lab.py` in Google Colab or Jupyter with a GPU and run it from top to bottom. It downloads CIFAR-10 automatically and saves the final model as `cifar10_model.keras`.

**Streamlit app:** put `cifar10_model.keras` next to `app.py`, then run:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tools

Python, TensorFlow / Keras, NumPy, Matplotlib, scikit-learn, Streamlit, Google Colab (T4 GPU).
