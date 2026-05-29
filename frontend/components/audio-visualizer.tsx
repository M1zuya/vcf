"use client"

import { useEffect, useRef } from "react"

interface AudioVisualizerProps {
  audioData: Float32Array
}

export function AudioVisualizer({ audioData }: AudioVisualizerProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null)

  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return

    const ctx = canvas.getContext("2d")
    if (!ctx) return

    // 清空画布
    ctx.clearRect(0, 0, canvas.width, canvas.height)

    // 检查音频数据是否有效
    if (!audioData || audioData.length === 0) {
      // 绘制空状态提示
      ctx.fillStyle = "#666"
      ctx.font = "14px Arial"
      ctx.textAlign = "center"
      ctx.fillText("无音频数据", canvas.width / 2, canvas.height / 2)
      return
    }

    // 检查音频数据是否包含有效值
    let hasValidData = false
    for (let i = 0; i < audioData.length; i++) {
      if (Math.abs(audioData[i]) > 0.001) {
        hasValidData = true
        break
      }
    }

    if (!hasValidData) {
      // 绘制无效数据提示
      ctx.fillStyle = "#666"
      ctx.font = "14px Arial"
      ctx.textAlign = "center"
      ctx.fillText("音频数据无效或全为零", canvas.width / 2, canvas.height / 2)
      return
    }

    // 设置样式
    ctx.lineWidth = 2
    ctx.strokeStyle = "#10b981" // 绿色
    ctx.beginPath()

    // 计算步长，确保我们不会绘制太多点
    const step = Math.max(1, Math.floor(audioData.length / canvas.width))
    const sliceWidth = canvas.width / (audioData.length / step)
    let x = 0

    // 绘制波形
    for (let i = 0; i < audioData.length; i += step) {
      // 确保数据在有效范围内
      const value = Math.max(-1, Math.min(1, audioData[i]))
      const y = (value * 0.5 + 0.5) * canvas.height

      if (i === 0) {
        ctx.moveTo(x, y)
      } else {
        ctx.lineTo(x, y)
      }

      x += sliceWidth
    }

    ctx.lineTo(canvas.width, canvas.height / 2)
    ctx.stroke()

    // 绘制频谱
    ctx.fillStyle = "rgba(16, 185, 129, 0.3)" // 半透明绿色
    x = 0

    // 计算频谱数据
    const bufferLength = Math.min(256, audioData.length)
    const dataArray = new Uint8Array(bufferLength)

    // 简单模拟频谱数据
    for (let i = 0; i < bufferLength; i++) {
      const index = Math.floor((i / bufferLength) * audioData.length)
      // 确保数据在有效范围内
      const value = Math.max(-1, Math.min(1, audioData[index]))
      dataArray[i] = Math.abs(value) * 255
    }

    const barWidth = canvas.width / bufferLength

    for (let i = 0; i < bufferLength; i++) {
      const barHeight = ((dataArray[i] / 255) * canvas.height) / 2

      ctx.fillRect(x, canvas.height - barHeight, barWidth, barHeight)

      x += barWidth + 1
    }

    // 添加音频信息
    ctx.fillStyle = "#fff"
    ctx.font = "12px Arial"
    ctx.textAlign = "left"
    ctx.fillText(`采样数: ${audioData.length}`, 10, 20)

    // 计算音频统计信息
    let min = 1,
      max = -1,
      sum = 0
    for (let i = 0; i < audioData.length; i++) {
      min = Math.min(min, audioData[i])
      max = Math.max(max, audioData[i])
      sum += Math.abs(audioData[i])
    }
    const avg = sum / audioData.length

    ctx.fillText(`最小值: ${min.toFixed(3)}, 最大值: ${max.toFixed(3)}, 平均: ${avg.toFixed(3)}`, 10, 40)
  }, [audioData])

  return <canvas ref={canvasRef} className="w-full h-full bg-black rounded" width={800} height={200} />
}
