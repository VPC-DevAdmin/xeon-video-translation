# This is an offline evaluator; production services never import its dependencies.
ARG BASE_IMAGE=polyglot-quality/lipsync-tbdub:oct9
FROM ${BASE_IMAGE}
ENV PYTHONPATH=/benchmark:/opt/facexformer PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ARG THEVAL_REVISION=cfe23fe1804c29bbc1b84fe6eeb2cd94c24098f5
ARG FACEXFORMER_REVISION=10fe8291f8a64e2ca1daf938e3e0007bd860303b
RUN git clone https://github.com/Newbyl/THEval.git /opt/THEval && cd /opt/THEval && git checkout --detach ${THEVAL_REVISION} && test "$(git rev-parse HEAD)" = "${THEVAL_REVISION}"
RUN git clone https://github.com/Kartik-3004/facexformer.git /opt/facexformer && cd /opt/facexformer && git checkout --detach ${FACEXFORMER_REVISION} && test "$(git rev-parse HEAD)" = "${FACEXFORMER_REVISION}"
COPY requirements.txt /tmp/benchmark-requirements.txt
RUN printf 'torch==2.7.1\ntorchvision==0.22.1\ntorchaudio==2.7.1\n' > /tmp/torch-constraints.txt && pip install -c /tmp/torch-constraints.txt -r /tmp/benchmark-requirements.txt
WORKDIR /benchmark
CMD ["python", "/benchmark/run.py", "--help"]
