"""
HuggingFace Inference Client Proxy - Image Generation API

This module provides an OpenAI-compatible API for image generation using
the HuggingFace InferenceClient. It runs with FastAPI and can be containerized.
"""

import base64
import io
import os
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# Import HuggingFace InferenceClient
from huggingface_hub import InferenceClient
from PIL import Image
from pydantic import BaseModel, Field

# ============== Configuration ==============
HF_TOKEN: Optional[str] = os.environ.get("HF_TOKEN")
HF_MODEL: Optional[str] = os.environ.get("HF_MODEL", "Tongyi-MAI/Z-Image-Turbo:fastest")

if not HF_TOKEN:
    raise ValueError("HF_TOKEN environment variable is not set")


# ============== Pydantic Models ==============


class ImageGenerationRequest(BaseModel):
    """
    Request model for image generation endpoint.
    Compatible with OpenAI's image generation API format.
    """

    model: Optional[str] = None
    prompt: str = Field(..., description="Text prompt for image generation")
    n: int = Field(default=1, ge=1, le=10, description="Number of images to generate")
    size: Optional[str] = Field(default="1024x1024", description="Image size")
    quality: Optional[str] = None
    style: Optional[str] = None
    user: Optional[str] = None
    response_format: Optional[str] = Field(
        default="url", description="Response format: 'url' or 'b64_json'"
    )
    seed: Optional[int] = None
    guidance_scale: Optional[float] = None


class ImageObject(BaseModel):
    """Model representing a generated image."""

    url: Optional[str] = None
    b64_json: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageGenerationResponse(BaseModel):
    """Response model for image generation."""

    created: int
    data: List[ImageObject]
    model: str


class ErrorResponse(BaseModel):
    """Error response model."""

    error: Dict[str, Any]


# ============== FastAPI App ==============
app = FastAPI(
    title="HuggingFace Image Generation API",
    description="OpenAI-compatible API for image generation using HuggingFace InferenceClient",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============== Initialize Inference Client ==============
# Global client instance
_client: Optional[InferenceClient] = None


def get_client() -> InferenceClient:
    """Get or create the InferenceClient instance."""
    global _client
    if _client is None:
        _client = InferenceClient(
            provider="auto",
            api_key=HF_TOKEN,
        )
    return _client


# ============== Routes ==============


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "model": HF_MODEL,
    }


@app.get("/v1/models")
async def list_models():
    """List available models."""
    return {
        "object": "list",
        "data": [
            {
                "id": HF_MODEL,
                "object": "model",
                "created": datetime.utcnow().timestamp(),
                "owned_by": "huggingface",
            }
        ],
    }


@app.get("/v1/models/{model_id}")
async def retrieve_model(model_id: str):
    """Retrieve model information."""
    if model_id != HF_MODEL:
        raise HTTPException(status_code=404, detail={"message": "Model not found"})

    return {
        "id": model_id,
        "object": "model",
        "created": datetime.utcnow().timestamp(),
        "owned_by": "huggingface",
    }


@app.post("/v1/image/generations", response_model=ImageGenerationResponse)
async def create_image_generation(request: ImageGenerationRequest):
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
        size = request.size or "1024x1024"
        try:
            width, height = map(int, size.split("x"))
        except (ValueError, AttributeError):
            width, height = 1024, 1024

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


@app.post("/v1/images/generations", response_model=ImageGenerationResponse)
async def create_image_generation_alternative(request: ImageGenerationRequest):
    """
    Alternative endpoint for image generation.
    Some clients use /v1/images/generations instead of /v1/image/generations.
    """
    return await create_image_generation(request)


# ============== Error Handlers ==============


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Handle unexpected exceptions."""
    return {
        "error": {
            "message": str(exc),
            "type": "internal_server_error",
        }
    }


# ============== Main Entry Point ==============

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        "image_generations:app",
        host=host,
        port=port,
        reload=bool(os.environ.get("RELOAD", False)),
    )
