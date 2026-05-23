FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY . .

# Create config directory if it doesn't exist
RUN mkdir -p config

# Expose port
EXPOSE 8022

# Healthcheck
HEALTHCHECK CMD curl --fail http://localhost:8022/_stcore/health

# Run the application
ENTRYPOINT ["streamlit", "run", "main.py", "--server.port=8022", "--server.address=0.0.0.0"]
