# ใช้ Base Image CUDA 12.8 Devel รองรับ RTX 50 Series (Blackwell / sm_120)
FROM nvidia/cuda:12.8.0-devel-ubuntu22.04

# ป้องกัน prompt โดนแขวนระหว่าง apt install
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9;9.0;12.0"

# ติดตั้ง System Packages ที่จำเป็น (รวมถึง CMake / C++ Compiler สำหรับการส่งออก GGUF / Ollama)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    ninja-build \
    && rm -rf /var/lib/apt/lists/*

# ตั้งค่า Alias สำหรับ python
RUN ln -sf /usr/bin/python3 /usr/bin/python

# อัปเกรด pip
RUN python -m pip install --upgrade pip setuptools wheel

# 1. ติดตั้ง PyTorch CUDA 12.8 (รองรับ RTX 5060 Ti / sm_120)
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 || \
    pip install --no-cache-dir --pre torch torchvision torchaudio --index-url https://download.pytorch.org/whl/nightly/cu128

# 2. ติดตั้ง Unsloth และ AI Fine-Tuning Stack
RUN pip install --no-cache-dir \
    "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git" \
    bitsandbytes \
    peft \
    transformers \
    accelerate \
    trl \
    datasets \
    sentencepiece \
    protobuf \
    tiktoken \
    huggingface_hub \
    scipy \
    ninja

# กำหนด Working Directory
WORKDIR /workspace

# คำสั่งเริ่มต้น
CMD ["bash"]
