FROM polyglot-quality/indic-speech:oct10@sha256:e759bce1a4bed471c3d01ec5f8a1b511b603cf4aef099708731d796f2230d6cc
COPY wheelhouse /wheelhouse
RUN python -m pip install --no-index --no-deps /wheelhouse/*.whl && rm -rf /wheelhouse
ENV HF_HUB_OFFLINE=1 HF_HUB_DISABLE_XET=1 TRANSFORMERS_OFFLINE=1
