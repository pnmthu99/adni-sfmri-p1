# Môi trường Python cho phần model (Aim 1–2). Cách dùng: source config/model_env.sh && $MODEL_PY <script>
# Tạo (2026-12-13): mamba create -p ~/.conda/envs/adni-model --override-channels -c conda-forge python=3.12 \
#   numpy pandas scipy scikit-learn statsmodels matplotlib seaborn nibabel pip
#   && pip install neuroHarmonize "contourpy<1.4"   (neuroHarmonize kéo numpy về 1.26)
#   && pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install xgboost "numpy<2"   (GPU RTX 5070)
export MODEL_ENV=/home/thupnm/.conda/envs/adni-model
export MODEL_PY=$MODEL_ENV/bin/python
# Máy dùng chung, fMRIPrep đang chiếm phần lớn CPU → giới hạn luồng BLAS
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
export WORK=${WORK:-/home/thupnm/thupnm-wp/adni_work}
