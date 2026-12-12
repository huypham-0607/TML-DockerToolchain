# ProtoPNet, "This Looks Like That" (NeurIPS 2019): https://github.com/cfchen-duke/ProtoPNet (commit 81bf2b7)
# The README lists the prerequisites PyTorch, NumPy, cv2 and Augmentor, without versions, and
# no requirements file. Base: pytorch/pytorch 2.3.1 with CUDA 12.1 (Python 3.10, torchvision 0.18.1),
# so the CUDA build is in the image and there is no TORCH_INDEX_URL argument. Every script calls
# .cuda(), so real runs need an NVIDIA GPU. torch 2.3.1 has kernels up to sm_90: it does not run on
# RTX 50-series GPUs (sm_120).
# torch must stay below 2.6: the scripts save whole models (torch.save(model)) and load them with
# torch.load(path), which torch 2.6 and later refuse by default (weights_only=True).
# opencv-python-headless: push.py and the analysis scripts use cv2, without a display.
# img_aug.py: the sed makes the dataset path absolute. Augmentor resolves a relative output
# directory against each class's source folder, so the unchanged script writes into
# train_cropped/<class>/... and then stops with "IndexError: There are no images in the pipeline".
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
WORKDIR /app
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 && \
    rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir \
    numpy==1.26.4 Pillow==10.4.0 \
    opencv-python-headless==4.10.0.84 \
    matplotlib==3.9.2 Augmentor==0.2.12 tqdm==4.67.1
COPY . .
RUN sed -i "s|^datasets_root_dir = './datasets/cub200_cropped/'|datasets_root_dir = os.path.abspath('./datasets/cub200_cropped') + '/'|" img_aug.py
CMD ["bash"]
