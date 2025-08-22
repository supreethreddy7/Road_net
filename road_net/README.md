# Road Net

A complete, training-to-inference deep learning project for **road traffic condition classification** using a Convolutional Neural Network (CNN).It supports four classes by default (e.g., `dense`, `sparse`, `accident`, `fire`) but will adapt to any folder names you use.

## Project Goals
- Train a Keras CNN on images organized as folders.
- Monitor metrics, save checkpoints, and export a ready-to-serve model.
- Predict from the command line or via a simple Streamlit app.

## Folder Layout
```
road_net/
├─ README.md
├─ requirements.txt
├─ setup.cfg
├─ .gitignore
├─ src/
│  └─ road_net/
│     ├─ __init__.py
│     ├─ config.py
│     ├─ data.py
│     ├─ model.py
│     ├─ utils.py
│     ├─ train.py
│     ├─ predict.py
│     └─ export.py
├─ app/
│  └─ streamlit_app.py
├─ tests/
│  └─ test_import.py
└─ scripts/
   ├─ train.sh
   └─ train.bat
```

## Quickstart

> Python 3.9+ recommended.

1) Create a virtual environment and install deps:
```bash
python -m venv .venv
source .venv/bin/activate   # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2) Prepare your dataset (example structure):
```
data/
└─ train/
   ├─ dense/
   ├─ sparse/
   ├─ accident/
   └─ fire/
└─ val/
   ├─ dense/
   ├─ sparse/
   ├─ accident/
   └─ fire/
```
You can also use a single `data/` root and the loader will auto-split with `--val-split`.

3) Train:
```bash
python -m road_net.train --data-dir data --img-size 64 64 --batch-size 32 --epochs 20 --val-split 0.2 --out-dir outputs
```

4) Predict a single image:
```bash
python -m road_net.predict --model-path outputs/best_model.keras --image path/to/image.jpg
```

5) Launch the Streamlit demo:
```bash
streamlit run app/streamlit_app.py -- --model outputs/best_model.keras
```

## Notes
- The default CNN mirrors a compact architecture suitable for fast training on CPU/GPU and matches the classic spec: [Conv(32,3x3)] → [MaxPool(3x3)] → [Conv(32,3x3)] → [MaxPool(3x3)] → [Flatten] → [Dense(256)] → [Dense(num_classes, softmax)].
- For best results, provide balanced classes and enough images per class.
