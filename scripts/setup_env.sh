#!/usr/bin/env bash
# 安装数据集下载与读取所需依赖
set -e

echo ">> 安装 huggingface_hub / pandas / pyarrow ..."
pip3 install -U "huggingface_hub[cli]" pandas pyarrow

echo ">> 配置国内镜像 hf-mirror (当前 shell 生效)"
export HF_ENDPOINT="https://hf-mirror.com"
echo "   如需持久化,请把下面一行加入 ~/.bashrc :"
echo "   export HF_ENDPOINT=https://hf-mirror.com"

echo ">> 完成。可运行: python3 scripts/download.py --list"
