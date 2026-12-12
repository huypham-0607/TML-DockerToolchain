FROM nvcr.io/nvidia/tensorflow:23.03-tf1-py3
ENV TF_DETERMINISTIC_OPS=1
WORKDIR /app
RUN pip freeze | grep '==' > /tmp/constraints.txt && \
    pip install --no-cache-dir -c /tmp/constraints.txt \
    scipy tqdm && \
    rm /tmp/constraints.txt
COPY . .
CMD ["bash"]
