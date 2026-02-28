#! /bin/sh

docker run -d \
  --name hf-image-proxy \
  --net apps \
  --ip 172.18.22.102 \
  --env-file ./.env \
  -v ./main.py:/app/main.py \
  -v ./resolv.conf:/etc/resolv.conf \
  huggingface-image:local
