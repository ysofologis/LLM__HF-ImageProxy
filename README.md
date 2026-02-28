# HuggingFace Inference Client Proxy

An OpenAI-compatible API server for image generation using HuggingFace Inference API. This project provides a Docker container that exposes OpenAI-style endpoints while using HuggingFace's InferenceClient internally.

## Features

- **OpenAI-compatible API**: Provides `/v1/image/generations` endpoint
- **Docker support**: Ready-to-use Docker container
- **Hot-reload**: Mounted code can be edited outside the running container
- **Configurable**: Uses environment variables for configuration

## Quick Start

### Prerequisites

- Docker and Docker Compose
- HuggingFace API Token ([get one here](https://huggingface.co/settings/tokens))

### Configuration

1. Copy the example environment file:
```bash
cp .env.example .env
```

2. Edit `.env` and add your HuggingFace token:
```env
HF_TOKEN=your_hf_token_here
HF_MODEL=Tongyi-MAI/Z-Image-Turbo:fastest
```

### Running with Docker Compose

```bash
# Build and start the container
docker-compose up --build

# Run in detached mode
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the container
docker-compose down
```

### Running Locally (Without Docker)

```bash
# Install dependencies
pip install -r requirements.txt

# Set environment variables
export HF_TOKEN=your_hf_token_here
export HF_MODEL=Tongyi-MAI/Z-Image-Turbo:fastest

# Run the server
python main.py
# or
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## API Endpoints

### Health Check
```
GET /health
```
Returns service status and loaded model.

### List Models
```
GET /v1/models
```
Returns available models (OpenAI-compatible format).

### Generate Images
```
POST /v1/image/generations
```

**Request Body:**
```json
{
  "model": "Tongyi-MAI/Z-Image-Turbo:fastest",
  "prompt": "Astronaut riding a horse",
  "n": 1,
  "size": "1024x1024",
  "response_format": "url"
}
```

**Response:**
```json
{
  "created": 1699000000,
  "data": [
    {
      "url": "data:image/png;base64,...",
      "revised_prompt": "Astronaut riding a horse"
    }
  ],
  "model": "Tongyi-MAI/Z-Image-Turbo:fastest"
}
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `HF_TOKEN` | Yes | - | HuggingFace API token |
| `HF_MODEL` | No | `Tongyi-MAI/Z-Image-Turbo:fastest` | Model for image generation |
| `HOST` | No | `0.0.0.0` | Server host |
| `PORT` | No | `8000` | Server port |
| `RELOAD` | No | `false` | Enable hot reload |

## Project Structure

```
HuggingInferenceProxy/
├── main.py                    # FastAPI application entry point
├── image_generations.py       # Image generation endpoint (mountable)
├── Dockerfile                 # Docker image definition
├── docker-compose.yml         # Docker Compose configuration
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variables template
└── README.md                  # This file
```

## Developing

The `image_generations.py` file is mounted from the host, allowing live editing:

```bash
# Start with docker-compose (mounts are configured)
docker-compose up -d

# Edit image_generations.py on your host
# Changes apply immediately (with reload enabled)
```

## Testing

```bash
# Health check
curl http://localhost:8000/health

# Generate an image
curl -X POST http://localhost:8000/v1/image/generations \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "A beautiful sunset over mountains",
    "n": 1,
    "size": "1024x1024"
  }'
```

## License

MIT License