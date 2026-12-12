# Rotating Machine State Classifier — Feature Extraction & ML Analysis

Python pipeline that turns raw tri-axial vibration signals from a rotating-machine test bench into
time- and frequency-domain features, and trains machine-learning models to classify the operating state:
**normal**, **unbalance** or **misalignment**. Variable names and comments are in Portuguese.

## Repository structure

```
src/rotating_machinery_classification.py   full pipeline (exported from a Google Colab notebook)
data/df_rotating_machinery_state.csv       feature dataset produced by the pipeline (780 rows)
requirements.txt                           Python dependencies
```

## Pipeline

1. **Load raw signals** – one text file per test (columns `Tempo[s]`, `Eixo_x`, `Eixo_y`, `Eixo_z`). The file name
   gives the speed (RPM), the state (`normal`, `desba…` = unbalance, `desal…` = misalignment) and the fault
   intensity. Files marked `asc` or `desc` are skipped.
2. **Filter** – FFT of each axis (sampled at 1 kHz), keeping only positive-frequency components above 10 % of
   the peak amplitude, then inverse FFT.
3. **Extract features** per signal window and axis: maximum amplitude, mean, kurtosis, crest factor,
   mean of the FFT, FFT peak frequency and a distortion index (*Distorção*), plus RPM and fault intensity.
   Other indicators (RMS, standard deviation, impulse and margin factors…) are also computed.
4. **Clean** – drop features correlated above |0.8| and remove outliers with a percentile-based peak criterion.
5. **Classify** the state (one-hot encoded) with **k-NN**, **Random Forest**, **Decision Tree** and an
   **LSTM** (Keras), using an 80/20 train/test split.
6. **Estimate fault intensity** for unbalance and misalignment with Random Forest regressors.

## Dataset

`data/df_rotating_machinery_state.csv` has one row per signal window: the extracted features for the
`x`, `y` and `z` axes, `RPM`, `intensity` and the one-hot labels `faults_misalignment`, `faults_normal`,
`faults_unbalance`. It can be used directly to train or compare classifiers without the raw signals.

The raw signals are **not** in this repository; the script reads them from a Google Drive folder
(`path = "/content/drive/MyDrive/Experimentos ML /"`).

## Running

The script was written for **Google Colab**: open it in Colab, mount Drive and point `path` to the raw data folder.

To run locally, install the dependencies and remove the `google.colab` / `drive.mount` lines:

```bash
pip install -r requirements.txt
python src/rotating_machinery_classification.py
```

The code uses `DataFrame.append`, removed in pandas 2.0, so `requirements.txt` pins `pandas<2`.
