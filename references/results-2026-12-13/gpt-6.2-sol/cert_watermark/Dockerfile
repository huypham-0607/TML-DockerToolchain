FROM python:3.10-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /workspace
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN python -m pip install --index-url "$TORCH_INDEX" --extra-index-url https://pypi.org/simple torch==2.7.1 torchvision==0.22.1
RUN python -m pip install numpy==1.26.4 scipy==1.13.1 Pillow==11.3.0
ENV TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
COPY Attacks/ ./Attacks/
COPY Nets/ ./Nets/
COPY watermarks/ ./watermarks/
COPY *.py README.md verdana.ttf ./
# Run the CUDA self-tests only when their model files are executed directly.
RUN sed -i '/^test()[[:space:]]*$/c\if __name__ == "__main__":\n    test()' Nets/*_models.py
CMD ["bash"]
