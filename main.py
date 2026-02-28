"""
HuggingFace Inference Client Proxy - FastAPI Application

Provides OpenAI-compatible endpoints for image generation using HuggingFace Inference API.
"""

import base64
import io
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional

import aiofiles
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from huggingface_hub import InferenceClient
from PIL import Image
from pydantic import BaseModel

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Load environment variables from .env file if present
load_dotenv()

HF_TOKEN = os.environ["HF_TOKEN"]
HF_MODEL = os.environ["HF_MODEL"]
HF_PROVIDER = os.environ["HF_PROVIDER"]

logger.info(f"HF_TOKEN={HF_TOKEN}")
logger.info(f"HF_MODEL={HF_MODEL}")

# Global InferenceClient instance
_client: Optional[InferenceClient] = None


def get_client() -> InferenceClient:
    """Get or create the InferenceClient instance."""
    global _client
    if _client is None:
        hf_token = HF_TOKEN
        if not hf_token:
            raise RuntimeError("HF_TOKEN environment variable is required")

        logger.info("Initializing HuggingFace InferenceClient")
        _client = InferenceClient(
            provider=HF_PROVIDER,
            api_key=hf_token,
        )
        logger.info("InferenceClient initialized successfully")
    return _client


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup: initialize client
    logger.info("Starting HuggingFace Inference Proxy...")
    try:
        client = get_client()
        logger.info("InferenceClient is ready")
    except RuntimeError as e:
        logger.warning(f"Could not initialize InferenceClient: {e}")
    yield
    # Shutdown: cleanup if needed
    logger.info("Shutting down HuggingFace Inference Proxy")


# Initialize FastAPI app
app = FastAPI(
    title="HuggingFace Inference Proxy",
    description="OpenAI-compatible API for HuggingFace Inference",
    version="1.0.0",
    lifespan=lifespan,
)


# Pydantic models for OpenAI-compatible API
class ImageGenerationRequest(BaseModel):
    """Request model for image generation endpoint."""

    model: str
    prompt: str
    n: int = 1
    size: Optional[str] = None
    response_format: Optional[str] = "url"
    user: Optional[str] = None


class ImageGenerationResponse(BaseModel):
    """Response model for image generation endpoint."""

    object: str = "list"
    data: list
    model: str
    object_type: str = "image"


class ImageObject(BaseModel):
    """Model representing a generated image."""

    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageData(BaseModel):
    """Individual image data in response."""

    b64_json: Optional[str] = None
    url: Optional[str] = None
    revised_prompt: Optional[str] = None


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    logger.debug("Health check requested")
    return {"status": "healthy"}


@app.get("/v1/models")
async def list_models():
    """List available models (placeholder for OpenAI compatibility)."""
    hf_model = HF_MODEL
    logger.info(f"Listing models, default: {hf_model}")
    return {
        "object": "list",
        "data": [
            {
                "id": hf_model,
                "object": "model",
                "created": 0,
                "owned_by": "huggingface",
            }
        ],
    }


@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
def create_image_generation(request: ImageGenerationRequest):
    """
    Generate images from a text prompt.

    Compatible with OpenAI's /v1/image/generations endpoint.
    """
    try:
        client = get_client()

        # Use specified model or default from environment
        # model = request.model or HF_MODEL
        model = HF_MODEL

        # Validate and process parameters
        n = min(max(request.n, 1), 10)  # Clamp between 1 and 10

        # Parse size (format: WxH)
        size = request.size or "512x512"
        try:
            width, height = map(int, size.split("x"))
        except (ValueError, AttributeError):
            width, height = 512, 512

        # Generate images
        images = []

        for i in range(n):
            try:
                # Call HuggingFace InferenceClient
                image = client.text_to_image(
                    request.prompt,
                    model=model,
                    width=width,
                    height=height,
                )

                # Process based on response format
                if request.response_format == "b64_json":
                    # Convert to base64
                    buffered = io.BytesIO()
                    image.save(buffered, format="PNG")
                    b64_data = base64.b64encode(buffered.getvalue()).decode("utf-8")

                    images.append(
                        ImageObject(
                            b64_json=b64_data,
                            revised_prompt=request.prompt,
                        )
                    )
                else:
                    # For URL format, we'd typically save to cloud storage
                    # For now, return base64 as data URL
                    buffered = io.BytesIO()
                    image.save(buffered, format="PNG")
                    b64_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
                    data_url = f"data:image/png;base64,{b64_data}"

                    images.append(
                        ImageObject(
                            url=data_url,
                            revised_prompt=request.prompt,
                        )
                    )

            except Exception as img_error:
                raise HTTPException(
                    status_code=500,
                    detail={
                        "message": f"Failed to generate image {i + 1}: {str(img_error)}"
                    },
                )

        return ImageGenerationResponse(
            created=int(datetime.utcnow().timestamp()),
            data=images,
            model=model,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500, detail={"message": f"Internal server error: {str(e)}"}
        )


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))

    logger.info(f"Starting server on {host}:{port}")

    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
    )
