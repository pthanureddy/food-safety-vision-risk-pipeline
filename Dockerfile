FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY food_safety_vision ./food_safety_vision
COPY review_ui ./review_ui
RUN python -m pip install --no-cache-dir torch==2.13.0+cpu --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir .

COPY artifacts ./artifacts
EXPOSE 8000
CMD ["uvicorn", "food_safety_vision.api:app", "--host", "0.0.0.0", "--port", "8000"]

