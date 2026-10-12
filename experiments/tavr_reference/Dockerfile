FROM polyglot-quality/longcat-studio:oct12
COPY wheelhouse /wheelhouse
RUN pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python && pip install --no-index --no-deps /wheelhouse/*.whl && rm -rf /wheelhouse
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg
