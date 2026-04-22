# build_ncatoy.sh
#!/bin/bash

# Build the minimal image using the dedicated Dockerfile
docker build -f Dockerfile.ncatoy -t ncatoy .