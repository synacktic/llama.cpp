# Intel Arc B390 (Panther Lake / Xe3) Vulkan server image for llama.cpp (Inkling-2-Mini).
# Arch Linux base provides Mesa 26.2+ ANV (vulkan-intel), which is required for Panther Lake Xe3.
# Build from the repository root:
#   docker build -t local-ai/inkling-2-mini-b390-vulkan -f .devops/intel-b390-vulkan.Dockerfile .

FROM docker.io/library/archlinux:base-devel@sha256:25f10772416c8021a1a6bbdc2598c76b71645cc405335b52c02d13bdf37059a3 AS build

RUN pacman -Syu --noconfirm --needed \
        cmake \
        ninja \
        git \
        shaderc \
        glslang \
        spirv-headers \
        vulkan-headers \
        vulkan-icd-loader && \
    rm -rf /var/cache/pacman/pkg/*

WORKDIR /src
COPY . .

RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_VULKAN=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON \
        -DGGML_FMA=ON \
        -DGGML_F16C=ON \
        -DGGML_BMI2=ON \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_APP=OFF \
        -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DLLAMA_OPENSSL=OFF \
        -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
        -DCMAKE_INSTALL_RPATH=/app && \
    cmake --build build --target llama-server -j"$(nproc)" && \
    mkdir -p /app && \
    cp build/bin/llama-server /app/ && \
    find build -name "*.so*" -exec cp -P {} /app/ \;

FROM docker.io/library/archlinux:base@sha256:2c5ac1ad1892a11f26b77c0de62d15556ab4b11e97c166db9706f13e35ab77a7 AS server

ARG IMAGE_URL=https://github.com/synacktic/llama.cpp
ARG IMAGE_SOURCE=https://github.com/synacktic/llama.cpp
LABEL org.opencontainers.image.title="llama.cpp-vulkan-b390" \
      org.opencontainers.image.description="llama-server with Intel Xe3/Arc B390 Vulkan kernels for Inkling-2-Mini" \
      org.opencontainers.image.url=$IMAGE_URL \
      org.opencontainers.image.source=$IMAGE_SOURCE

RUN pacman -Syu --noconfirm --needed \
        vulkan-intel \
        vulkan-icd-loader \
        libgomp \
        curl \
        ca-certificates && \
    rm -rf /var/cache/pacman/pkg/*

COPY --from=build /app/ /app/

ENV LD_LIBRARY_PATH=/app \
    LLAMA_ARG_HOST=0.0.0.0 \
    LLAMA_ARG_PORT=8080

WORKDIR /app
EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --retries=3 CMD ["curl", "-sf", "http://127.0.0.1:8080/health"]

ENTRYPOINT ["/app/llama-server"]
