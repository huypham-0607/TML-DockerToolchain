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
