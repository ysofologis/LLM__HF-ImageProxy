
# HuggingFace Inference Client Proxy

## Image Generation

- There must be a docker image which provides an openai compatible endpoints for image Generation
- the container internally uses the huggingface_hub InferenceClient like that 

```python

import os
from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="auto",
    api_key=os.environ["HF_TOKEN"],
)

# output is a PIL.Image object
image = client.text_to_image(
    "Astronaut riding a horse",
    model="Tongyi-MAI/Z-Image-Turbo:fastest",
)

```

- the HF_TOKEN, and the HF_MODEL will be given as environment variables to the docker container
- the openapi API should be provided using FastAPI or Flusk
- there must be at least the /v1/image/generations endpoints 
- the image_generations.py should be mounnted on the /app/ folder so as to be editable outside the running container
-
