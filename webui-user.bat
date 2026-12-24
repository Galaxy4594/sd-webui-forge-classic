@echo off

:: set PYTHON=
:: set GIT=
:: set VENV_DIR=

set CUDA_MODULE_LOADING=LAZY
set TRITON_DEFAULT_FP_FUSION=0
set TORCHINDUCTOR_CACHE_DIR=%~dp0cache\torchinductor
set TRITON_CACHE_DIR=%~dp0cache\triton
set TORCHINDUCTOR_FX_GRAPH_CACHE=1
set COMMANDLINE_ARGS=--uv --cuda-malloc --cuda-stream --pin-shared-memory --fast-fp16-excl-bf16 --enable-triton-backend --pynvml

:: --xformers --sage --uv
:: --pin-shared-memory --cuda-malloc --cuda-stream
:: --skip-python-version-check --skip-torch-cuda-test --skip-version-check --skip-prepare-environment --skip-install

call webui.bat
