FROM docker.io/library/python:3.13.12-slim-bookworm@sha256:a58daefb915e1e03ad48f3ca4df8832065412c5c35cacb9d39f4229184de12b6
COPY --chown=65534:65534 dependencies/ /usr/local/lib/python3.13/site-packages/
WORKDIR /worker
COPY --chown=65534:65534 mlkit ./mlkit
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 65534:65534
ENTRYPOINT ["python", "-m", "mlkit.evaluator_worker"]
