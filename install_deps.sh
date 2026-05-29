#!/bin/bash

# 直接执行pip命令安装依赖
echo "Installing dependencies..."
/usr/bin/pip3 install -r requirements.txt

if [ $? -eq 0 ]; then
    echo "Dependencies installed successfully!"
else
    echo "Failed to install dependencies."
fi
