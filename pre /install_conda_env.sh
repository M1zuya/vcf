#!/bin/bash

# 使用conda的绝对路径
CONDA_PATH="/home/houkunchi/miniconda3/bin/conda"

# 检查conda是否可用
if [ ! -f "$CONDA_PATH" ]; then
    echo "Conda not found at $CONDA_PATH"
    exit 1
fi

echo "Installing environment from environment.yml..."

# 执行conda env create命令
"$CONDA_PATH" env create -f environment.yml

if [ $? -eq 0 ]; then
    echo "Environment created successfully!"
else
    echo "Failed to create environment."
    echo "Trying to install pip dependencies as fallback..."
    
    # 提取pip依赖
    PIP_DEPS=$(grep -A 100 "- pip:" environment.yml | grep -v "- pip:" | grep -v "^$" | grep -v "^#")
    
    if [ -n "$PIP_DEPS" ]; then
        echo "Found pip dependencies. Installing..."
        
        # 升级pip
        pip install --upgrade pip
        
        # 安装依赖
        echo "$PIP_DEPS" | while read -r dep; do
            if [ -n "$dep" ]; then
                # 修复格式错误
                dep=$(echo "$dep" | sed 's/=$//')
                echo "Installing: $dep"
                pip install "$dep"
            fi
        done
        
        echo "Pip dependencies installed successfully!"
    else
        echo "No pip dependencies found."
    fi
fi
