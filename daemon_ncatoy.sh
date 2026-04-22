# daemon_ncatoy.sh
#!/bin/bash

# Remove existing container if it exists
docker rm -f ncatoy_instance > /dev/null 2>&1

# Run the container in detached mode
# - Mounts the current working directory to /wd as read-only
# - Maps host port 5002 to container port 5002
docker run -d \
    --name ncatoy_instance \
    -p 5002:5002 \
    -v $(pwd):/wd:ro \
    ncatoy

sleep 1
docker logs ncatoy_instance

echo -e "\n---> NCA Toy is running at http://localhost:5002"