#!/bin/bash
CURDIRNAME=${PWD##*/}

docker run -d \
    --gpus all \
    -v $(pwd):/wd \
    --network host \
    --name ${USER}_${CURDIRNAME} \
    -v ~/.ssh:/home/${USER}/.ssh:ro \
    ${USER}_${CURDIRNAME}

# We use --network host. This is practically mandatory for multi-node PyTorch DDP inside Docker. It allows the NCCL backend to bind directly to the physical network interfaces, bypassing Docker's bridge network which often blocks intra-node GPU communication.

sleep 2
docker logs -f ${USER}_${CURDIRNAME}
