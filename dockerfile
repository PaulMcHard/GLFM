# Use NVIDIA CUDA base image with CUDNN support
FROM nvidia/cuda:11.3.1-cudnn8-devel

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV CONDA_DIR=/opt/conda
ENV PATH=$CONDA_DIR/bin:$PATH

# Fix NVIDIA GPG key issues
RUN apt-key del 7fa2af80 && \
    apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/3bf863cc.pub && \
    apt-key adv --fetch-keys https://developer.download.nvidia.com/compute/machine-learning/repos/ubuntu2004/x86_64/7fa2af80.pub

# Install system dependencies
RUN apt-get update && apt-get install -y \
    wget \
    bzip2 \
    ca-certificates \
    git \
    build-essential \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Miniconda
RUN wget --quiet https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh

# Install Miniconda with verbose output
RUN bash /tmp/miniconda.sh -b -p /opt/conda

# Clean up download
RUN rm /tmp/miniconda.sh

# Initialize conda
RUN /opt/conda/bin/conda init bash

# Configure conda for system-wide access  
RUN ln -sf /opt/conda/etc/profile.d/conda.sh /etc/profile.d/conda.sh && \
    echo ". /opt/conda/etc/profile.d/conda.sh" >> ~/.bashrc && \
    echo "conda activate base" >> ~/.bashrc

# Create conda environment with Python 3.8
SHELL ["/bin/bash", "-c"]
RUN /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
RUN /opt/conda/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

RUN /opt/conda/bin/conda create --name GLFM python=3.8 -y

# Activate environment and install PyTorch with CUDA 11.3 support
RUN /opt/conda/envs/GLFM/bin/pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 torchaudio==0.12.1 --extra-index-url https://download.pytorch.org/whl/cu113

# Set working directory
WORKDIR /workspace

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN /opt/conda/envs/GLFM/bin/pip install tifffile open3d-cpu && \
    /opt/conda/envs/GLFM/bin/pip install -r requirements.txt && \
    /opt/conda/envs/GLFM/bin/pip install ninja imagecodecs

# Install KNN_CUDA
RUN /opt/conda/envs/GLFM/bin/pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl

# Clone and install Pointnet2_PyTorch
RUN git clone https://github.com/erikwijmans/Pointnet2_PyTorch.git && \
    cd Pointnet2_PyTorch && \
    /opt/conda/envs/GLFM/bin/pip install -r requirements.txt && \
    /opt/conda/envs/GLFM/bin/pip install -e .

# Copy the GLFM source code
COPY . .

# Set the default command to activate the environment
CMD source /opt/conda/etc/profile.d/conda.sh && conda activate GLFM && /bin/bash