# 1. Create a clean virtual environment
py -3.10 -m venv slr_env

# 2. Activate it
slr_env\Scripts\activate

# 3. Install ONLY what the project needs (no tensorflow)
pip install opencv-python mediapipe==0.10.9 numpy==1.26.4

# 4. Run the project
py -3.10 main.py
