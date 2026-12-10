FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime
ENV PYTHONUNBUFFERED=1
WORKDIR /app
# Inworld Voice Isolator v1: code and weights Apache-2.0 (github.com/inworld-ai/voice-isolator).
RUN pip install --no-cache-dir inworld-voice-isolation==1.0.0 fastapi==0.115.6 uvicorn==0.34.0 && pip check
COPY app.py /app/app.py
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
