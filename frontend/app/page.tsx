"use client"

import { useState, useRef, useEffect } from "react"
import { SettingsDialog, type ModelConfig } from "@/components/settings-dialog"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { AlertCircle, BarChart, Loader2, Mic, MicOff, Volume2, VolumeX } from "lucide-react"
import { Alert, AlertDescription } from "@/components/ui/alert"
import { useToast } from "@/components/ui/use-toast"
import { AudioVisualizer } from "@/components/audio-visualizer"

// PCM格式转换函数
function convertFloat32ToInt16(buffer: Float32Array) {
  const int16Array = new Int16Array(buffer.length)
  for (let i = 0; i < buffer.length; i++) {
    const sample = Math.max(-1, Math.min(1, buffer[i]))
    int16Array[i] = sample < 0 ? sample * 0x8000 : sample * 0x7fff
  }
  return int16Array
}

function pcmToFloat32(pcmData: Int16Array): Float32Array {
  const floatData = new Float32Array(pcmData.length)
  for (let i = 0; i < pcmData.length; i++) {
    floatData[i] = pcmData[i] / 32768.0
  }
  return floatData
}

// WAV文件编码函数
function encodeWAV(samples: Int16Array): ArrayBuffer {
  const sampleRate = 16000
  const numChannels = 1
  const bytePerSample = 2
  const blockAlign = numChannels * bytePerSample
  const byteRate = sampleRate * blockAlign
  const dataSize = samples.length * bytePerSample

  const buffer = new ArrayBuffer(44 + dataSize)
  const view = new DataView(buffer)

  // RIFF头
  writeString(view, 0, "RIFF")
  view.setUint32(4, 36 + dataSize, true)
  writeString(view, 8, "WAVE")
  writeString(view, 12, "fmt ")
  view.setUint32(16, 16, true)
  view.setUint16(20, 1, true)
  view.setUint16(22, numChannels, true)
  view.setUint32(24, sampleRate, true)
  view.setUint32(28, byteRate, true)
  view.setUint16(32, blockAlign, true)
  view.setUint16(34, 16, true)
  writeString(view, 36, "data")
  view.setUint32(40, dataSize, true)

  // 写入PCM数据
  let index = 44
  for (let i = 0; i < samples.length; i++) {
    view.setInt16(index, samples[i], true)
    index += 2
  }

  return buffer
}

function writeString(view: DataView, offset: number, str: string) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i))
  }
}

// 检查音频数据是否为有效的WAV格式
function isValidWAV(data: Uint8Array): boolean {
  if (data.length < 44) return false // WAV头至少44字节

  // 检查RIFF头
  const header = new TextDecoder().decode(data.slice(0, 4))
  if (header !== "RIFF") return false

  // 检查WAVE标识
  const format = new TextDecoder().decode(data.slice(8, 12))
  if (format !== "WAVE") return false

  return true
}

// 检测音频是否为静音
function isSilentAudio(data: Uint8Array, threshold = 0.01): boolean {
  try {
    // 如果是WAV格式，跳过头部
    let pcmData: Int16Array
    let offset = 0

    if (isValidWAV(data)) {
      offset = 44 // 标准WAV头长度
    }

    // 提取PCM数据
    const pcmLength = Math.floor((data.length - offset) / 2)
    pcmData = new Int16Array(pcmLength)

    const view = new DataView(data.buffer)
    for (let i = 0; i < pcmLength; i++) {
      pcmData[i] = view.getInt16(offset + i * 2, true)
    }

    // 转换为浮点数据进行分析
    const floatData = pcmToFloat32(pcmData)

    // 计算RMS值
    let sumSquares = 0
    for (let i = 0; i < floatData.length; i++) {
      sumSquares += floatData[i] * floatData[i]
    }
    const rms = Math.sqrt(sumSquares / floatData.length)

    // 检查是否低于阈值
    return rms < threshold
  } catch (error) {
    console.error("静音检测失败:", error)
    return false // 出错时默认为非静音
  }
}

// 尝试从二进制数据中提取PCM数据
function extractPCMFromBinary(data: Uint8Array): { sampleRate: number; pcmData: Int16Array } | null {
  try {
    // 默认值
    let sampleRate = 16000
    let pcmData: Int16Array

    if (isValidWAV(data)) {
      // 如果是WAV格式，解析头部
      const view = new DataView(data.buffer)
      sampleRate = view.getUint32(24, true)
      const dataOffset = 44 // 标准WAV头长度

      // 提取PCM数据
      const pcmLength = Math.floor((data.length - dataOffset) / 2)
      pcmData = new Int16Array(pcmLength)

      for (let i = 0; i < pcmLength; i++) {
        pcmData[i] = view.getInt16(dataOffset + i * 2, true)
      }
    } else {
      // 假设是原始PCM数据
      const pcmLength = Math.floor(data.length / 2)
      pcmData = new Int16Array(pcmLength)

      const view = new DataView(data.buffer)
      for (let i = 0; i < pcmLength; i++) {
        pcmData[i] = view.getInt16(i * 2, true)
      }
    }

    return { sampleRate, pcmData }
  } catch (error) {
    console.error("提取PCM数据失败:", error)
    return null
  }
}

declare global {
  interface Window {
    webkitAudioContext: typeof AudioContext
  }
}

// Leave enough true-peak headroom for browser resampling and AAC screen
// recording. Audio chunks remain strictly sequential; no overlap/crossfade is
// introduced, so their duration and A/V timing stay unchanged.
const AUDIO_OUTPUT_GAIN = 0.82

// 定义帧和音频的接口
interface FrameData {
  blob: Blob
  url: string
  hasAudio: boolean
  audioData?: Uint8Array
  audioPacket?: PendingAudioPacket
  decodedAudioBuffer?: AudioBuffer // 预解码的音频缓冲，播放时无需再 decodeAudioData
  isSilent?: boolean
  audioId?: string // 用于标识帧属于哪个音频组
  segmentId?: string
  frameIndex?: number
}

interface MediaMeta {
  tts_id?: number
  turn_id?: number
  segment_id?: string
  sentence_id?: number
  chunk_index?: number
  frame_index?: number
  is_first_frame?: boolean
}

interface PendingAudioPacket {
  data: Uint8Array
  buffer: AudioBuffer | null
  decodePromise?: Promise<AudioBuffer | null>
  id: string
  meta?: MediaMeta
}

export default function Home() {
  const [isConnected, setIsConnected] = useState(false)
  const [isConnecting, setIsConnecting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [serverUrl, setServerUrl] = useState("ws://localhost:14001")
  const [token, setToken] = useState("user-token")
  const [isRecording, setIsRecording] = useState(false)
  const [isMuted, setIsMuted] = useState(false)
  const [subtitle, setSubtitle] = useState("")
  const [isAudioPlaying, setIsAudioPlaying] = useState(false)
  const [showVisualizer, setShowVisualizer] = useState(false)
  const [audioData, setAudioData] = useState<Float32Array | null>(null)
  const [frameInterval, setFrameInterval] = useState<number | null>(null)
  const [modelConfig, setModelConfig] = useState<ModelConfig>({
    avatar_id: "sushi_musetalk",
    face: "/home/houkunchi/project/new_vcf/wav2lip384x384/reference videos/4.mp4",
    audio: "",
    outfile: "results/result_voice.mp4",
    static: false,
    fps: 25,
    pads: [0, 15, 0, 0],
    face_det_batch_size: 4,
    musetalk_batch_size: 8,
    resize_factor: 1,
    crop: [0, -1, 0, -1],
    box: [-1, -1, -1, -1],
    rotate: false,
    nosmooth: false,
    musetalk_host: "10.82.1.240",
    musetalk_port: "6597",
  })

  const { toast } = useToast()

  // Refs
  const imageRef = useRef<HTMLImageElement>(null)
  const currentImageUrl = useRef<string | null>(null)
  const audioSocketRef = useRef<WebSocket | null>(null)
  const videoSocketRef = useRef<WebSocket | null>(null)
  // WebSocket dispatch does not await async onmessage handlers. Serialize all
  // audio/image packets so an image can never overtake the preceding audio
  // decode and trigger a second, out-of-order decode during playback.
  const videoMessageChain = useRef<Promise<void>>(Promise.resolve())
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const connectionAttemptRef = useRef<number>(0)
  const manualDisconnectRef = useRef<boolean>(false)
  const audioContext = useRef<AudioContext | null>(null)
  const audioProcessor = useRef<ScriptProcessorNode | null>(null)
  const audioChunks = useRef<Int16Array[]>([])
  const recordingStartTime = useRef<number>(0)
  const silenceStartTime = useRef<number>(0)
  const isSpeaking = useRef<boolean>(false)
  const maxRecordTimeout = useRef<NodeJS.Timeout | null>(null)
  const animationFrameRef = useRef<number | null>(null)
  const framesQueue = useRef<FrameData[]>([])
  // Keep the payload, decoded buffer and ID in one object so a later audio
  // packet can never be paired with the preceding packet's decoded buffer.
  const pendingAudio = useRef<PendingAudioPacket | null>(null)
  const pendingAudioBySegment = useRef<Map<string, PendingAudioPacket>>(new Map())
  const playedAudioIds = useRef<Set<string>>(new Set())
  const processingFrame = useRef<boolean>(false)
  const playbackPrimed = useRef<boolean>(false)
  const lastFrameTime = useRef<number>(0)
  const currentAudio = useRef<HTMLAudioElement | null>(null)
  const audioSourceNode = useRef<AudioBufferSourceNode | null>(null)
  const audioGainNode = useRef<GainNode | null>(null)
  const audioPlaybackContext = useRef<AudioContext | null>(null)
  const currentAudioId = useRef<string | null>(null)
  const audioPlaybackCount = useRef<number>(0)  // 播放计数，用于定期重置 AudioContext
  const scheduledEndTime = useRef<number>(0)    // 当前已调度音频的结束时间，用于排队播放避免重叠
  const skippedSilentFrames = useRef<number>(0)
  const skippedSilentVideos = useRef<number>(0)

  const [isTestMode, setIsTestMode] = useState(false)
  const [videoStarted, setVideoStarted] = useState(false)
  const [audioPlaybackMethod, setAudioPlaybackMethod] = useState<"element" | "webaudio">("element")
  const [silenceThreshold, setSilenceThreshold] = useState<number>(0.02)
  const [skipSilentAudio, setSkipSilentAudio] = useState<boolean>(false)

  const currentFrameIsSilent = useRef<boolean>(false);
  const currentFrameAudioId = useRef<string | null>(null);

  const ensureAudioOutputGraph = () => {
    if (!audioPlaybackContext.current || audioPlaybackContext.current.state === "closed") {
      audioPlaybackContext.current = new (window.AudioContext || window.webkitAudioContext)()
      audioGainNode.current = null
    }

    if (!audioGainNode.current) {
      const masterGain = audioPlaybackContext.current.createGain()
      masterGain.gain.value = AUDIO_OUTPUT_GAIN
      // Fixed headroom is transparent: unlike DynamicsCompressorNode it does
      // not reshape consonant attacks or recover gain across syllable tails.
      masterGain.connect(audioPlaybackContext.current.destination)
      audioGainNode.current = masterGain
    }

    return {
      context: audioPlaybackContext.current,
      input: audioGainNode.current,
    }
  }

  const initialFrames = useRef<FrameData[]>([])
  const cachedFrameCount = useRef<number>(0) // 已缓存的帧数量
  const cachedFrameIndex = useRef<number>(0)

  // 在状态变量部分添加麦克风权限状态
  const [micPermission, setMicPermission] = useState<"granted" | "denied" | "prompt" | "checking">("checking")

  // 在状态变量部分添加发送队列长度的定时器
  const queueLengthSender = useRef<NodeJS.Timeout | null>(null)

  // 生成唯一的音频ID
  const generateAudioId = (): string => {
    return `audio-${Date.now()}-${Math.floor(Math.random() * 1000)}`
  }

  const segmentKeyFromMeta = (meta?: MediaMeta): string | undefined => {
    if (!meta) return undefined
    if (meta.segment_id) return String(meta.segment_id)
    if (meta.turn_id !== undefined && meta.sentence_id !== undefined && meta.chunk_index !== undefined) {
      return `${meta.turn_id}:${meta.sentence_id}:${meta.chunk_index}`
    }
    return undefined
  }

  const parseMediaPacket = (data: Uint8Array): { type: number; meta?: MediaMeta; payload: Uint8Array } => {
    const type = data[0]
    if ((type === 0x11 || type === 0x12) && data.length >= 5) {
      const view = new DataView(data.buffer, data.byteOffset + 1, 4)
      const headerLen = view.getUint32(0, false)
      const payloadStart = 5 + headerLen
      if (headerLen > 0 && payloadStart <= data.length) {
        try {
          const headerText = new TextDecoder().decode(data.slice(5, payloadStart))
          return { type, meta: JSON.parse(headerText), payload: data.slice(payloadStart) }
        } catch (error) {
          console.error("Failed to parse media packet header:", error)
        }
      }
    }
    return { type, payload: data.slice(1) }
  }

  // 发送队列长度到后端
  const sendQueueLength = async () => {
    try {
      if (!isConnected) return;

      // 构造 HTTP URL - 将 WebSocket 地址转换为 HTTP 地址
      const httpBaseUrl = serverUrl.replace("ws://", "http://");
      
      // 准备要发送的数据
      const payload = {
        token: token,
        length: framesQueue.current.length
      };

      const response = await fetch(`${httpBaseUrl}/length`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        throw new Error(`API returned ${response.status}: ${response.statusText}`);
      }

      if (isTestMode) {
        console.log(`报告队列长度成功: ${payload.length} (token: ${payload.token})`);
      }
      
      return true;
    } catch (error) {
      console.error("发送队列长度失败:", error);
      if (isTestMode) {
        toast({
          title: "发送队列长度失败",
          //description: `${error.message}`,
          description: error instanceof Error ? error.message : String(error),
          variant: "destructive",
        });
      }
      return false;
    }
  };
  
  // 切换测试模式
  const toggleTestMode = () => {
    setIsTestMode(!isTestMode)
    toast({
      title: !isTestMode ? "已开启测试模式" : "已关闭测试模式",
      description: !isTestMode ? "录音将自动下载到本地" : "录音不会下载到本地",
    })

    // 如果开启测试模式，并且有录音数据，则下载用户录制的音频
    if (!isTestMode && audioChunks.current.length > 0) {
      downloadRecordedAudio()
    }
  }

  // 切换跳过静音音频
  const toggleSkipSilentAudio = () => {
    setSkipSilentAudio(!skipSilentAudio)
    toast({
      title: !skipSilentAudio ? "已开启静音跳过" : "已关闭静音跳过",
      description: !skipSilentAudio ? "将跳过静音音频及其对应帧" : "将播放所有音频和帧",
    })
  }

  // 下载用户录制的音频
  const downloadRecordedAudio = () => {
    if (audioChunks.current.length === 0) {
      toast({
        title: "没有录音数据",
        description: "请先录制音频",
        variant: "destructive",
      })
      return
    }

    const totalLength = audioChunks.current.reduce((acc, chunk) => acc + chunk.length, 0)
    const combinedBuffer = new Int16Array(totalLength)
    let offset = 0
    audioChunks.current.forEach((chunk) => {
      combinedBuffer.set(chunk, offset)
      offset += chunk.length
    })

    // 生成WAV格式数据
    const wavBuffer = encodeWAV(combinedBuffer)
    const audioBlob = new Blob([wavBuffer], { type: "audio/wav" })
    const audioUrl = URL.createObjectURL(audioBlob)

    const a = document.createElement("a")
    a.href = audioUrl
    a.download = `recorded-audio-${new Date().getTime()}.wav`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(audioUrl)

    toast({
      title: "录音已下载",
      description: "用户录制的音频已保存到本地",
    })
  }

  // 切换音频可视化
  const toggleVisualizer = () => {
    setShowVisualizer(!showVisualizer)
  }

  // 使用WebAudio API播放音频
  const playAudioWithWebAudio = async (audioData: Uint8Array): Promise<boolean> => {
    try {
      // // 每播放 10 次音频，重置一次 AudioContext 避免状态累积
      // audioPlaybackCount.current += 1
      // if (audioPlaybackCount.current >= 10) {
      //   audioPlaybackCount.current = 0
      //   if (audioPlaybackContext.current) {
      //     await audioPlaybackContext.current.close()
      //     audioPlaybackContext.current = null
      //   }
      //   console.log('[AudioContext] 已重置')
      // }
      // 创建或重用AudioContext
      const output = ensureAudioOutputGraph()

      // 解码音频数据 — 使用 slice(0) 避免 buffer 偏移问题
      const audioBuffer = await output.context.decodeAudioData(
        audioData.buffer.slice(0) as ArrayBuffer
      )

      // 创建音频源，经由 GainNode 接入
      const source = output.context.createBufferSource()
      source.buffer = audioBuffer
      source.connect(output.input)

      // 设置事件处理
      source.onended = () => {
        setIsAudioPlaying(false)
        if (audioSourceNode.current === source) {
          audioSourceNode.current = null
        }
        currentFrameIsSilent.current = false;
        currentFrameAudioId.current = null;
      }

      // 保存引用
      audioSourceNode.current = source

      // 排队播放：让音频自然衔接，服务端已做好首尾平滑处理
      const now = output.context.currentTime
      const startTime = Math.max(now, scheduledEndTime.current)
      scheduledEndTime.current = startTime + audioBuffer.duration
      source.start(startTime)
      setIsAudioPlaying(true)

      // 提取音频数据用于可视化
      if (showVisualizer) {
        const channelData = audioBuffer.getChannelData(0)
        setAudioData(channelData)
      }

      return true
    } catch (error) {
      console.error("WebAudio播放失败:", error)
      return false
    }
  }

  // 使用Audio元素播放音频
  const playAudioWithElement = (audioBlob: Blob, audioUrl: string): Promise<boolean> => {
    return new Promise((resolve) => {
      try {
        // 停止当前播放的音频
        if (currentAudio.current) {
          currentAudio.current.pause()
          currentAudio.current.src = ""
        }

        // 创建新的音频元素
        const audio = new Audio()
        audio.volume = AUDIO_OUTPUT_GAIN

        // 设置事件处理器
        audio.oncanplay = () => {
          setIsAudioPlaying(true)
        }

        audio.onended = () => {
          setIsAudioPlaying(false)
          URL.revokeObjectURL(audioUrl)
          currentFrameIsSilent.current = false;
          currentFrameAudioId.current = null;
          resolve(true)
        }

        audio.onerror = (e) => {
          console.error("音频元素播放失败:", e)
          setIsAudioPlaying(false)
          URL.revokeObjectURL(audioUrl)
          resolve(false)
        }

        // 保存当前音频引用
        currentAudio.current = audio

        // 设置源并播放
        audio.src = audioUrl
        audio
          .play()
          .then(() => {
            // 播放成功
          })
          .catch((err) => {
            console.error("音频播放错误:", err)
            setIsAudioPlaying(false)
            resolve(false)
          })
      } catch (error) {
        console.error("音频元素创建失败:", error)
        resolve(false)
      }
    })
  }

  // 尝试播放PCM数据
  const playPCMAudio = async (pcmData: Int16Array, sampleRate: number): Promise<boolean> => {
    try {
      // 停止当前播放的音频
      if (audioSourceNode.current) {
        try {
          audioSourceNode.current.stop()
        } catch (e) {
          // 忽略已停止的错误
        }
        audioSourceNode.current = null
      }

      // 创建或重用AudioContext
      const output = ensureAudioOutputGraph()

      // 转换为Float32Array
      const floatData = pcmToFloat32(pcmData)

      // 创建音频缓冲区
      const audioBuffer = output.context.createBuffer(1, floatData.length, sampleRate)
      audioBuffer.getChannelData(0).set(floatData)

      // 创建音频源
      const source = output.context.createBufferSource()
      source.buffer = audioBuffer
      source.connect(output.input)

      // 设置事件处理
      source.onended = () => {
        setIsAudioPlaying(false)
        audioSourceNode.current = null
      }

      // 保存引用
      audioSourceNode.current = source

      // 开始播放
      source.start(0)
      setIsAudioPlaying(true)

      // 提取音频数据用于可视化
      if (showVisualizer) {
        setAudioData(floatData)
      }

      return true
    } catch (error) {
      console.error("PCM播放失败:", error)
      return false
    }
  }

  // 使用预解码的 AudioBuffer 直接播放（无异步延迟）
  const playFromDecodedBuffer = (audioBuffer: AudioBuffer, audioId?: string): boolean => {
    try {
      const output = ensureAudioOutputGraph()

      const source = output.context.createBufferSource()
      source.buffer = audioBuffer
      source.connect(output.input)

      source.onended = () => {
        if (output.context.currentTime >= scheduledEndTime.current - 0.02) {
          setIsAudioPlaying(false)
        }
        if (audioSourceNode.current === source) {
          audioSourceNode.current = null
        }
        source.disconnect()
        currentFrameIsSilent.current = false
        currentFrameAudioId.current = null
      }

      audioSourceNode.current = source
      // Audio is the realtime master clock.  Queue decoded speech immediately
      // on the AudioContext timeline; video frames follow when they arrive.
      const now = output.context.currentTime
      const underrun = scheduledEndTime.current > 0 ? now - scheduledEndTime.current : 0
      const startLead = scheduledEndTime.current > now ? 0 : 0.03
      const startTime = Math.max(now + startLead, scheduledEndTime.current)
      scheduledEndTime.current = startTime + audioBuffer.duration
      source.start(startTime)
      setIsAudioPlaying(true)

      if (underrun > 0.02) {
        console.warn(
          `[audio-clock] underrun before ${audioId || "unknown"}: ${underrun.toFixed(3)}s`
        )
      }
      console.log(
        `[audio-clock] scheduled ${audioId || "unknown"} ` +
          `startDelay=${Math.max(0, startTime - now).toFixed(3)}s ` +
          `duration=${audioBuffer.duration.toFixed(3)}s ` +
          `queueUntil=${scheduledEndTime.current.toFixed(3)}`
      )

      // 提取音频数据用于可视化
      if (showVisualizer) {
        const channelData = audioBuffer.getChannelData(0)
        setAudioData(channelData)
      }

      return true
    } catch (error) {
      console.error("预解码音频播放失败:", error)
      return false
    }
  }

  // 尝试多种方法播放音频
  const tryPlayAudio = async (audioData: Uint8Array): Promise<boolean> => {
    // 方法1: 使用WebAudio API直接播放
    const webAudioSuccess = await playAudioWithWebAudio(audioData)
    if (webAudioSuccess) return true

    // 方法2: 尝试提取PCM数据并播放
    const pcmResult = extractPCMFromBinary(audioData)
    if (pcmResult) {
      const pcmSuccess = await playPCMAudio(pcmResult.pcmData, pcmResult.sampleRate)
      if (pcmSuccess) return true
    }

    // 方法3: 使用Audio元素播放
    try {
      //const audioBlob = new Blob([audioData], { type: "audio/wav" })
      const audioBlob = new Blob([audioData as BlobPart], { type: "audio/wav" })
      const audioUrl = URL.createObjectURL(audioBlob)
      const elementSuccess = await playAudioWithElement(audioBlob, audioUrl)
      if (elementSuccess) return true
    } catch (error) {
      console.error("Audio元素播放失败:", error)
    }

    // 所有方法都失败
    console.error("所有音频播放方法都失败")
    return false
  }

  // 移除队列中所有静音音频及其对应帧
  const removeAllSilentAudioFrames = () => {
    if (!skipSilentAudio || framesQueue.current.length === 0) return

    let totalSkippedFrames = 0
    let totalSkippedVideos = 0
    let continueChecking = true

    while (continueChecking && framesQueue.current.length > 45) {
      // 检查队列头部是否是带有静音音频的帧
      const firstFrame = framesQueue.current[0]

      if (firstFrame.hasAudio && firstFrame.isSilent === true) {
        // 记录当前音频ID
        const silentAudioId = firstFrame.audioId

        // 释放当前帧的资源
        URL.revokeObjectURL(firstFrame.url)

        // 移除队列中所有具有相同audioId的帧
        let skippedCount = 1 // 已经跳过了一帧
        const remainingFrames: FrameData[] = []

        // 从队列的第二个元素开始检查
        for (let i = 1; i < framesQueue.current.length; i++) {
          const nextFrame = framesQueue.current[i]
          if (nextFrame.audioId === silentAudioId) {
            // 释放资源
            URL.revokeObjectURL(nextFrame.url)
            skippedCount++
          } else {
            // 保留不相关的帧
            remainingFrames.push(nextFrame)
          }
        }

        // 更新帧队列
        framesQueue.current = remainingFrames

        // 更新统计信息
        totalSkippedFrames += skippedCount
        totalSkippedVideos++

        if (isTestMode) {
          console.log(`跳过静音视频，ID: ${silentAudioId}，共跳过 ${skippedCount} 帧`)
        }
      } else {
        // 如果队列头部不是静音音频，则停止检查
        continueChecking = false
      }
    }

    // 更新全局统计信息
    skippedSilentFrames.current += totalSkippedFrames
    skippedSilentVideos.current += totalSkippedVideos

    if (totalSkippedVideos > 0 && isTestMode) {
      toast({
        title: "批量跳过静音视频",
        description: `已跳过${totalSkippedVideos}个静音视频，共${totalSkippedFrames}帧`,
      })
    }
  }

  // Wav2Lip maps audio duration to video at 25 FPS: 0.2s audio -> 5 frames.
  // Keep the browser clock on the same timeline or video outruns audio by 20%.
  const TARGET_FPS = 25
  const FRAME_TIME = 1000 / TARGET_FPS
  const TOLERANCE = 3
  const MIN_START_BUFFER = 3 // audio is master; keep video prebuffer small so it follows speech
  const MAX_FRAME_QUEUE = 75
  const HARD_MAX_FRAME_QUEUE = 100

  const enqueueFrame = (frame: FrameData) => {
    framesQueue.current.push(frame)
    // A Wav2Lip batch arrives as a burst.  Avoid deleting a whole segment when
    // catching up; that caused paragraph-sized visual jumps.  Prefer shedding
    // old non-audio frames while preserving the audio anchor frame.
    while (framesQueue.current.length > HARD_MAX_FRAME_QUEUE) {
      let dropIndex = framesQueue.current.findIndex((queuedFrame) => !queuedFrame.hasAudio)
      if (dropIndex < 0) {
        dropIndex = 0
      }
      const stale = framesQueue.current.splice(dropIndex, 1)[0]
      if (stale) {
        URL.revokeObjectURL(stale.url)
      }
    }
  }

  // 处理帧队列，使用 rAF timestamp 控制 25fps 稳定输出
  const processFrameQueue = (timestamp: number) => {
    if (!isConnected) return
    if (processingFrame.current) return
    if (framesQueue.current.length === 0) {
      playbackPrimed.current = false
      return
    }

    if (!playbackPrimed.current) {
      if (framesQueue.current.length < MIN_START_BUFFER) return
      playbackPrimed.current = true
      lastFrameTime.current = timestamp - FRAME_TIME
    }

    // 帧率控制：距离上次播放不足一帧时间则跳过
    const elapsed = timestamp - lastFrameTime.current
    if (elapsed < FRAME_TIME - TOLERANCE) return

    // 检查并移除所有静音音频及其对应帧
    if (skipSilentAudio) {
      removeAllSilentAudioFrames()
    }

    if (framesQueue.current.length === 0) return

    // 防止帧积压：如果落后超过1.5帧时间，直接对齐到当前时间戳
    if (elapsed > FRAME_TIME * 1.5) {
      lastFrameTime.current = timestamp
    } else {
      lastFrameTime.current += FRAME_TIME
    }

    processingFrame.current = true

    const frame = framesQueue.current.shift()
    if (frame) {
      // 更新当前帧状态
      currentFrameIsSilent.current = frame.isSilent || false;
      currentFrameAudioId.current = frame.audioId || null;

      // 释放之前的URL
      if (currentImageUrl.current) {
        URL.revokeObjectURL(currentImageUrl.current)
      }

      // Update the already-mounted image directly. React state updates for
      // every JPEG caused the whole page to render on each video frame.
      if (imageRef.current) {
        imageRef.current.src = frame.url
        currentImageUrl.current = frame.url
      }

      // Audio normally starts when its packet is decoded.  This block is only
      // a fallback for legacy packets or decode races where the audio was not
      // already scheduled by the audio-clock path.
      if (frame.hasAudio && frame.audioData && frame.audioId && !playedAudioIds.current.has(frame.audioId)) {
        playedAudioIds.current.add(frame.audioId)
        const decodedBuf = frame.decodedAudioBuffer || frame.audioPacket?.buffer
        if (decodedBuf) {
          playFromDecodedBuffer(decodedBuf, frame.audioId)
        } else {
          console.warn("Audio reached playback without predecode:", frame.audioId)
          // 降级：异步解码后播放
          tryPlayAudio(frame.audioData).catch((err) => {
            console.error("音频播放异常:", err)
          })
        }
      }
    }

    processingFrame.current = false
  }

  // 设置 rAF 帧处理循环和队列长度发送定时器
  useEffect(() => {
    if (isConnected) {
      let rafId: number
      // 使用 requestAnimationFrame 驱动帧播放，浏览器刷新前回调，天然流畅
      const rafLoop = (timestamp: number) => {
        processFrameQueue(timestamp)
        rafId = requestAnimationFrame(rafLoop)
      }
      rafId = requestAnimationFrame(rafLoop)
      setFrameInterval(rafId)

      // 每500毫秒发送一次队列长度
      queueLengthSender.current = setInterval(() => {
        sendQueueLength();
      }, 200);

      return () => {
        cancelAnimationFrame(rafId)
        if (queueLengthSender.current) {
          clearInterval(queueLengthSender.current);
        }
      }
    } else {
      if (frameInterval !== null) {
        cancelAnimationFrame(frameInterval)
        setFrameInterval(null)
      }
      if (queueLengthSender.current) {
        clearInterval(queueLengthSender.current);
        queueLengthSender.current = null;
      }
    }
  }, [isConnected])

  // 清理之前的图片URL
  useEffect(() => {
    return () => {
      if (currentImageUrl.current) {
        URL.revokeObjectURL(currentImageUrl.current)
        currentImageUrl.current = null
      }
    }
  }, [])

  // 在useEffect部分添加权限检查
  // 在现有的useEffect下方添加这个新的useEffect
  useEffect(() => {
    // 检查麦克风权限
    checkMicrophonePermission()
  }, [])

  // Use the host that served the page. A hard-coded localhost websocket points
  // at the viewer's PC when the UI is opened through the server IP.
  useEffect(() => {
    const wsScheme = window.location.protocol === "https:" ? "wss" : "ws"
    setServerUrl(`${wsScheme}://${window.location.hostname}:14001`)
  }, [])

  // // 处理页面可见性变化 - 防止后台标签页音频暂停
  // useEffect(() => {
  //   const handleVisibilityChange = () => {
  //     if (!document.hidden) {
  //       // 页面变为可见，恢复音频上下文
  //       if (audioPlaybackContext.current && audioPlaybackContext.current.state === 'suspended') {
  //         audioPlaybackContext.current.resume().catch(console.error)
  //       }
  //       if (audioContext.current && audioContext.current.state === 'suspended') {
  //         audioContext.current.resume().catch(console.error)
  //       }
  //       console.log('页面可见，音频上下文已恢复')
  //     }
  //   }

  //   document.addEventListener('visibilitychange', handleVisibilityChange)
  //   return () => {
  //     document.removeEventListener('visibilitychange', handleVisibilityChange)
  //   }
  // }, [])

  // Connect to WebSocket servers
  const handleConnect = () => {
    if (isConnected) {
      manualDisconnectRef.current = true
      connectionAttemptRef.current += 1
      disconnectSockets()
      return
    }

    manualDisconnectRef.current = false
    const attempt = ++connectionAttemptRef.current
    setIsConnecting(true)
    setError(null)

    const scheduleReconnect = () => {
      if (manualDisconnectRef.current || attempt !== connectionAttemptRef.current) return
      if (reconnectTimerRef.current) return
      setIsConnected(false)
      setIsConnecting(true)
      setError("连接中断，正在自动重连…")
      framesQueue.current.forEach((frame) => URL.revokeObjectURL(frame.url))
      framesQueue.current = []
      playbackPrimed.current = false
      if (currentImageUrl.current) {
        URL.revokeObjectURL(currentImageUrl.current)
        currentImageUrl.current = null
      }
      setVideoStarted(false)
      reconnectTimerRef.current = setTimeout(() => {
        reconnectTimerRef.current = null
        handleConnect()
      }, 1000)
    }

    try {
      // Connect to audio WebSocket
      const audioSocket = new WebSocket(`${serverUrl}/audio/${token}`)
      audioSocketRef.current = audioSocket

      framesQueue.current = []
      playbackPrimed.current = false

      audioSocket.binaryType = "arraybuffer"

      audioSocket.onopen = () => {
        console.log("Audio WebSocket connected")

        // Connect to video WebSocket after audio is connected
        const videoSocket = new WebSocket(`${serverUrl.replace("14001", "14002")}/video/${token}`)
        videoSocket.binaryType = "arraybuffer"
        videoSocketRef.current = videoSocket

        videoSocket.onopen = () => {
          console.log("Video WebSocket connected")
          if (attempt !== connectionAttemptRef.current) {
            videoSocket.close()
            return
          }
          setIsConnected(true)
          setIsConnecting(false)

          // 预创建 AudioContext，避免首次播放音频时懒创建延迟
          ensureAudioOutputGraph()

          toast({ title: "连接成功", description: "已连接到虚拟人交互系统" })
        }

        videoSocket.onmessage = (event) => {
          void handleVideoMessage(event).catch((messageError) => {
            console.error("Video packet processing failed:", messageError)
          })
        }

        videoSocket.onerror = (error) => {
          console.error("Video WebSocket error:", error)
          setError("Failed to connect to video server")
          setIsConnecting(false)
          setIsConnected(false)
          audioSocket.close()
          scheduleReconnect()
        }

        videoSocket.onclose = () => {
          console.log("Video WebSocket closed")
          if (attempt !== connectionAttemptRef.current) return
          setIsConnected(false)
          if (audioSocket.readyState === WebSocket.OPEN) {
            audioSocket.close()
          }
          // 清空帧队列
          framesQueue.current = []
          playbackPrimed.current = false
          scheduleReconnect()
        }
      }

      audioSocket.onmessage = (event) => {
        if (typeof event.data === "string") {
          const config = JSON.parse(event.data)
          console.log("音频配置:", config)
        }
      }

      audioSocket.onerror = (error) => {
        console.error("Audio WebSocket error:", error)
        setError("Failed to connect to audio server")
        setIsConnecting(false)
        setIsConnected(false)
        scheduleReconnect()
      }

      audioSocket.onclose = () => {
        console.log("Audio WebSocket closed")
        if (attempt !== connectionAttemptRef.current) return
        setIsConnected(false)
        if (videoSocketRef.current?.readyState === WebSocket.OPEN) {
          videoSocketRef.current.close()
        }
        scheduleReconnect()
      }

      // 在连接成功后发送一次队列长度
      if (isConnected) {
        setTimeout(() => {
          sendQueueLength();
        }, 100);
      }
    } catch (err) {
      console.error("Connection error:", err)
      setError("Failed to establish connection")
      setIsConnecting(false)
      setIsConnected(false)
      scheduleReconnect()
    }
  }

  // Disconnect from WebSocket servers
  const disconnectSockets = () => {
    manualDisconnectRef.current = true
    connectionAttemptRef.current += 1
    if (reconnectTimerRef.current) {
      clearTimeout(reconnectTimerRef.current)
      reconnectTimerRef.current = null
    }
    // 停止队列长度发送定时器
    if (queueLengthSender.current) {
      clearInterval(queueLengthSender.current);
      queueLengthSender.current = null;
    }

    initialFrames.current.forEach((frame) => {
      URL.revokeObjectURL(frame.url)
    })
    initialFrames.current = []
    cachedFrameCount.current = 0

    if (audioSocketRef.current) {
      audioSocketRef.current.close()
      audioSocketRef.current = null
    }

    if (videoSocketRef.current) {
      videoSocketRef.current.close()
      videoSocketRef.current = null
    }

    setIsConnected(false)

    // 清理音频资源
    if (audioProcessor.current) {
      audioProcessor.current.disconnect()
      audioProcessor.current = null
    }

    if (audioContext.current && audioContext.current.state !== "closed") {
      audioContext.current.close()
      audioContext.current = null
    }

    // 停止当前播放的音频 (Audio元素)
    if (currentAudio.current) {
      currentAudio.current.pause()
      currentAudio.current.src = ""
      currentAudio.current = null
    }

    // 停止当前播放的音频 (WebAudio)
    if (audioSourceNode.current) {
      try {
        audioSourceNode.current.stop()
      } catch (e) {
        // 忽略已停止的错误
      }
      audioSourceNode.current = null
    }

    if (audioPlaybackContext.current && audioPlaybackContext.current.state !== "closed") {
      audioPlaybackContext.current.close()
      audioPlaybackContext.current = null
    }
    audioGainNode.current = null

    setIsRecording(false)

    // 清理图片URL
    if (currentImageUrl.current) {
      URL.revokeObjectURL(currentImageUrl.current)
      currentImageUrl.current = null
      if (imageRef.current) imageRef.current.src = "/placeholder.svg"
    }

    // 停止音频可视化
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current)
      animationFrameRef.current = null
    }

    // 清空帧队列并释放所有URL
    framesQueue.current.forEach((frame) => {
      URL.revokeObjectURL(frame.url)
    })
    framesQueue.current = []
    playbackPrimed.current = false

    // 清理待处理的音频
    pendingAudio.current = null
    pendingAudioBySegment.current.clear()
    videoMessageChain.current = Promise.resolve()
    currentAudioId.current = null
    playedAudioIds.current.clear()

    // 重置跳过的静音帧计数
    skippedSilentFrames.current = 0
    skippedSilentVideos.current = 0
    scheduledEndTime.current = 0

    setVideoStarted(false)
    setIsAudioPlaying(false)
  }

  // 在disconnectSockets函数后添加以下函数

  // 检查麦克风权限状态
  const checkMicrophonePermission = async () => {
    setMicPermission("checking")

    try {
      // 检查是否支持permissions API
      if (navigator.permissions && navigator.permissions.query) {
        const result = await navigator.permissions.query({ name: "microphone" as PermissionName })

        setMicPermission(result.state as "granted" | "denied" | "prompt")

        // 监听权限变化
        result.onchange = () => {
          setMicPermission(result.state as "granted" | "denied" | "prompt")
        }
      } else {
        // 如果不支持permissions API，尝试直接请求麦克风
        try {
          const stream = await navigator.mediaDevices.getUserMedia({ audio: true })
          // 获取成功，释放流
          stream.getTracks().forEach((track) => track.stop())
          setMicPermission("granted")
        } catch (err) {
          // 获取失败，可能是被拒绝或者没有设备
          setMicPermission("denied")
        }
      }
    } catch (error) {
      console.error("检查麦克风权限失败:", error)
      setMicPermission("denied")
    }
  }

  // 请求麦克风权限
  const requestMicrophonePermission = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          noiseSuppression: true,
          echoCancellation: true,
        },
      })

      // 获取成功，释放流
      stream.getTracks().forEach((track) => track.stop())

      setMicPermission("granted")
      toast({
        title: "麦克风权限已授予",
        description: "现在可以开始录音了",
      })

      return true
    } catch (error) {
      console.error("请求麦克风权限失败:", error)

      let errorMessage = "无法访问麦克风"

      // 根据错误类型提供更具体的信息
      if (error instanceof DOMException) {
        if (error.name === "NotAllowedError" || error.name === "PermissionDeniedError") {
          errorMessage = "麦克风访问被拒绝，请在浏览器设置中允许访问"
        } else if (error.name === "NotFoundError" || error.name === "DevicesNotFoundError") {
          errorMessage = "未找到麦克风设备，请确认设备已连接"
        } else if (error.name === "NotReadableError" || error.name === "TrackStartError") {
          errorMessage = "麦克风被其他应用程序占用，请关闭其他使用麦克风的应用"
        }
      }

      setMicPermission("denied")
      toast({
        title: "麦克风访问失败",
        description: errorMessage,
        variant: "destructive",
      })

      return false
    }
  }

  // Handle video messages from the server
  const handleVideoMessage = async (event: MessageEvent) => {
    if (!(event.data instanceof ArrayBuffer)) {
      console.error("Received non-binary data")
      return
    }

    const data = new Uint8Array(event.data)
    const packet = parseMediaPacket(data)
    const meta = packet.meta
    const segmentKey = segmentKeyFromMeta(meta)
    const messageType = data[0] // 第一个字节是类型

    if (messageType === 0x01 || messageType === 0x12) {
      // 接收图片数据
      try {
        const imgData = packet.payload
        const imgBlob = new Blob([imgData], { type: "image/jpeg" })
        const imgUrl = URL.createObjectURL(imgBlob)
        // A frame without audio is still a valid video frame. Idle frames are
        // intentionally audio-free to keep the mouth still, so the image view
        // must mount as soon as the first image packet arrives.
        if (!videoStarted) {
          setVideoStarted(true)
        }
        // ⚠️ 缓存第一段视频帧（根据 audioId 判定分组，只缓存一次）
        if (cachedFrameCount.current < 40) {
          // 克隆新的 blob 和 url 防止 revoke 冲突
          const clonedBlob = new Blob([imgData], { type: "image/jpeg" })
          const clonedUrl = URL.createObjectURL(clonedBlob)

          const clonedFrame: FrameData = {
            blob: clonedBlob,
            url: clonedUrl,
            hasAudio: false,
          }

          initialFrames.current.push(clonedFrame)
          cachedFrameCount.current += 1
        }

        // 检查是否有待处理的音频
        const matchedAudio = segmentKey ? pendingAudioBySegment.current.get(segmentKey) : undefined
        const audioForFrame = matchedAudio || (!segmentKey ? pendingAudio.current : null)

        // Prefer exact segment binding. The old fallback is kept only for the
        // legacy 0x01/0x02 packet format where no metadata exists.
        if (audioForFrame) {
          // 检测音频是否为静音
          const isSilent = isSilentAudio(audioForFrame.data, silenceThreshold)

          // 创建带音频的帧（携带预解码的 AudioBuffer）
          const frame: FrameData = {
            blob: imgBlob,
            url: imgUrl,
            hasAudio: true,
            audioData: audioForFrame.data,
            audioPacket: audioForFrame,
            decodedAudioBuffer: audioForFrame.buffer || undefined,
            isSilent: isSilent,
            audioId: audioForFrame.id,
            segmentId: segmentKey,
            frameIndex: meta?.frame_index,
          }

          // 添加到队列
          enqueueFrame(frame)

          if (isTestMode && isSilent) {
            console.log(`检测到静音音频，ID: ${audioForFrame.id}`)
          }

          // 清空待处理的音频数据
          if (segmentKey) {
            pendingAudioBySegment.current.delete(segmentKey)
          }
          if (pendingAudio.current && pendingAudio.current.id === audioForFrame.id) {
            pendingAudio.current = null
          }

          // 如果是第一帧，标记视频已开始
          if (!videoStarted) {
            setVideoStarted(true)
            console.log("视频开始 - 带音频的第一帧")
          }
        } else {
          // 创建不带音频的帧，使用当前音频ID
          const frame: FrameData = {
            blob: imgBlob,
            url: imgUrl,
            hasAudio: false,
            audioId: segmentKey || currentAudioId.current || undefined,
            segmentId: segmentKey,
            frameIndex: meta?.frame_index,
          }

          // 添加到队列
          enqueueFrame(frame)
        }
      } catch (error) {
        console.error("处理图片数据出错:", error)
      }
    } else if (messageType === 0x02 || messageType === 0x11) {
      // 接收音频数据
      try {
        const audioData = packet.payload
        if (audioData.length === 0) return

        // 生成新的音频ID
        const audioId = segmentKey || generateAudioId()
        currentAudioId.current = audioId

        // Store the complete packet state before decoding. The following image
        // can therefore bind to this exact audio packet even if decode is still
        // in flight.
        const pendingPacket: PendingAudioPacket = { data: audioData, buffer: null, id: audioId, meta }
        pendingAudio.current = pendingPacket
        if (segmentKey) {
          pendingAudioBySegment.current.set(segmentKey, pendingPacket)
        }

        // 立即预解码音频，缓存结果供首帧到达时同步播放
        try {
          const output = ensureAudioOutputGraph()
          const audioBuffer = await output.context.decodeAudioData(
            audioData.buffer.slice(0) as ArrayBuffer
          )
          if (pendingAudio.current && pendingAudio.current.id === audioId) {
            pendingAudio.current.buffer = audioBuffer
          }
          const mappedPacket = segmentKey ? pendingAudioBySegment.current.get(segmentKey) : undefined
          if (mappedPacket && mappedPacket.id === audioId) {
            mappedPacket.buffer = audioBuffer
          }

          // Schedule speech as soon as it is decoded.  Do not wait for the
          // corresponding video's first frame; video is allowed to chase/drop,
          // but audio must remain continuous.
          if (!playedAudioIds.current.has(audioId)) {
            playedAudioIds.current.add(audioId)
            playFromDecodedBuffer(audioBuffer, audioId)
          }

          if (isTestMode) {
            console.log(
              `音频预解码成功, ID: ${audioId}, 时长: ${audioBuffer.duration.toFixed(3)}s`
            )
          }
        } catch (decodeErr) {
          console.error("音频预解码失败:", decodeErr)
          if (pendingAudio.current && pendingAudio.current.id === audioId) {
            pendingAudio.current.buffer = null
          }
          const mappedPacket = segmentKey ? pendingAudioBySegment.current.get(segmentKey) : undefined
          if (mappedPacket && mappedPacket.id === audioId) {
            mappedPacket.buffer = null
          }
        }

        console.log(`收到音频并已按音频主时钟排队播放，ID: ${audioId}`)

        // 测试模式下自动下载原始音频
        if (isTestMode) {
          const audioBlob = new Blob([audioData], { type: "audio/wav" })
          const audioUrl = URL.createObjectURL(audioBlob)

          const a = document.createElement("a")
          a.href = audioUrl
          a.download = `raw-audio-${new Date().getTime()}.wav`
          document.body.appendChild(a)
          a.click()
          document.body.removeChild(a)
          URL.revokeObjectURL(audioUrl)

          // 检测是否为静音
          const isSilent = isSilentAudio(audioData, silenceThreshold)

          toast({
            title: "原始音频已下载",
            description: `已保存为WAV格式，大小: ${(audioData.length / 1024).toFixed(2)}KB，${
              isSilent ? "静音" : "非静音"
            }，ID: ${currentAudioId.current}`,
          })
        }
      } catch (error) {
        console.error("音频处理错误:", error)
      }
    }
  }

  // 修改startRecording函数的开头部分
  const startRecording = async () => {
    if (isMuted) {
      toast({ title: "已静音", description: "请先取消静音", variant: "destructive" })
      return
    }

    if (!isConnected) {
      toast({ title: "未连接", description: "请先连接到服务器", variant: "destructive" })
      return
    }

    // 检查麦克风权限
    if (micPermission !== "granted") {
      const permissionGranted = await requestMicrophonePermission()
      if (!permissionGranted) return
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          noiseSuppression: true,
          echoCancellation: true,
        },
      })

      audioContext.current = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: 16000,
      })

      const source = audioContext.current.createMediaStreamSource(stream)
      audioProcessor.current = audioContext.current.createScriptProcessor(1024, 1, 1)

      audioChunks.current = []
      recordingStartTime.current = Date.now()
      silenceStartTime.current = Date.now()
      isSpeaking.current = false

      audioProcessor.current.onaudioprocess = (event) => {
        const channelData = event.inputBuffer.getChannelData(0)
        const pcmData = convertFloat32ToInt16(channelData)

        // VAD检测
        let sum = 0
        for (let i = 0; i < channelData.length; i++) {
          sum += Math.abs(channelData[i])
        }
        const avg = sum / channelData.length
        const isSpeech = avg > 0.020  // 降低阈值，更容易检测到语音

        // 只在检测到语音后才开始保存数据（避免保存全是静音的录音）
        if (isSpeech || isSpeaking.current) {
          audioChunks.current.push(pcmData)
        }

        if (isSpeech) {
          isSpeaking.current = true
          silenceStartTime.current = Date.now()
        } else if (isSpeaking.current) {
          const silenceDuration = Date.now() - silenceStartTime.current
          if (silenceDuration > 250) stopRecording()
        }
      }

      source.connect(audioProcessor.current)
      audioProcessor.current.connect(audioContext.current.destination)
      setIsRecording(true)

      // 设置最大录音时间
      // maxRecordTimeout.current = setTimeout(stopRecording, 10000)

      toast({ title: "开始录音", description: "请开始说话..." })
    } catch (error) {
      console.error("录音错误:", error)
      toast({ title: "麦克风访问失败", description: "无法访问麦克风", variant: "destructive" })
    }
  }

  // Stop recording and send audio
  const stopRecording = () => {
    if (maxRecordTimeout.current) clearTimeout(maxRecordTimeout.current)

    if (audioProcessor.current) {
      audioProcessor.current.disconnect()
      audioProcessor.current = null
    }

    if (audioContext.current && audioContext.current.state !== "closed") {
      audioContext.current.close()
      audioContext.current = null
    }

    // 合并音频数据
    // 至少保存少量chunk（避免完全空录音）
    const minChunks = 20
    if (audioChunks.current.length < minChunks) {
      // 如果录音太短，添加一些静音数据至少确保可以发送
      const emptyChunk = new Int16Array(1024)
      for (let i = 0; i < minChunks - audioChunks.current.length; i++) {
        audioChunks.current.push(emptyChunk)
      }
    }
    
    if (audioChunks.current.length === 0) {
      setIsRecording(false)
      toast({ title: "录音为空", description: "未检测到语音", variant: "destructive" })
      return
    }

    const totalLength = audioChunks.current.reduce((acc, chunk) => acc + chunk.length, 0)
    const combinedBuffer = new Int16Array(totalLength)
    let offset = 0
    audioChunks.current.forEach((chunk) => {
      combinedBuffer.set(chunk, offset)
      offset += chunk.length
    })

    // 生成WAV格式数据
    const wavBuffer = encodeWAV(combinedBuffer)

    // 测试模式下下载用户录制的音频
    if (isTestMode) {
      const audioBlob = new Blob([wavBuffer], { type: "audio/wav" })
      const audioUrl = URL.createObjectURL(audioBlob)

      const a = document.createElement("a")
      a.href = audioUrl
      a.download = `recorded-audio-${new Date().getTime()}.wav`
      document.body.appendChild(a)
      a.click()
      document.body.removeChild(a)
      URL.revokeObjectURL(audioUrl)

      toast({
        title: "录音已下载",
        description: "用户录制的音频已保存到本地",
      })
    }

    // 发送WAV格式数据到服务器
    if (audioSocketRef.current?.readyState === WebSocket.OPEN && !isMuted) {
      audioSocketRef.current.send(wavBuffer)
      console.log("录音已发送")
      toast({ title: "录音已发送", description: "正在等待回复..." })
    } else {
      toast({ title: "发送失败", description: "未连接到服务器或已静音", variant: "destructive" })
    }

    setIsRecording(false)
  }

  // Toggle mute
  const toggleMute = () => {
    setIsMuted(!isMuted)
    toast({
      title: !isMuted ? "已静音" : "已取消静音",
      description: !isMuted ? "将不会发送或接收音频" : "可以正常发送和接收音频",
    })
  }

  // 切换音频播放方法
  const toggleAudioPlaybackMethod = () => {
    const newMethod = audioPlaybackMethod === "element" ? "webaudio" : "element"
    setAudioPlaybackMethod(newMethod)
    toast({
      title: `已切换到${newMethod === "element" ? "Audio元素" : "WebAudio API"}播放`,
      description: "如果当前方法播放失败，可尝试切换",
    })
  }

  // Clean up on unmount
  useEffect(() => {
    return () => {
      disconnectSockets()
    }
  }, [])

  return (
    <main className="flex min-h-screen flex-col items-center justify-center p-4 bg-gray-50">
      <Card className="w-full max-w-3xl">
        <CardHeader>
          <CardTitle className="text-center">苏轼虚拟人交互系统</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          {error && (
            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          {/* 在return部分的Card内容中添加麦克风权限提示和请求按钮 */}
          {/* 在现有的Alert下方添加这段代码 */}
          {micPermission === "denied" && (
            <Alert variant="destructive" className="mb-4">
              <AlertCircle className="h-4 w-4" />
              <AlertDescription className="flex justify-between items-center">
                <span>麦克风访问被拒绝，无法录音</span>
                <Button size="sm" onClick={requestMicrophonePermission}>
                  请求权限
                </Button>
              </AlertDescription>
            </Alert>
          )}

          <div className="relative aspect-video bg-black rounded-lg overflow-hidden">
            {videoStarted ? (
              <img
                src="/placeholder.svg"
                alt="虚拟人"
                className="w-full h-full object-contain"
                ref={imageRef}
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center text-white">
                {isConnected ? "等待图像..." : "未连接"}
              </div>
            )}

            {!isConnected && !isConnecting && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/50 text-white">
                <p>点击下方按钮建立连接</p>
              </div>
            )}

            {isConnecting && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/50 text-white">
                <Loader2 className="h-8 w-8 animate-spin mr-2" />
                <p>正在连接...</p>
              </div>
            )}

            {isConnected && subtitle && (
              <div className="absolute bottom-0 left-0 right-0 p-4 bg-black/70 text-white text-center">
                <p>{subtitle}</p>
              </div>
            )}
          </div>

          {showVisualizer && audioData && (
            <div className="bg-black rounded-lg p-2 h-32">
              <AudioVisualizer audioData={audioData} />
            </div>
          )}

          <div className="w-full flex gap-2">
            <Button
              onClick={handleConnect}
              disabled={isConnecting}
              variant={isConnected ? "destructive" : "default"}
              className="flex-1"
            >
              {isConnecting ? (
                <>
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                  连接中
                </>
              ) : isConnected ? (
                "断开连接"
              ) : (
                "建立连接"
              )}
            </Button>

            <Button
              variant={isRecording ? "destructive" : "default"}
              className="flex-1"
              onClick={isRecording ? stopRecording : startRecording}
              disabled={!isConnected || isConnecting}
            >
              {isRecording ? <MicOff className="mr-2 h-4 w-4" /> : <Mic className="mr-2 h-4 w-4" />}
              {isRecording ? "停止录音" : "开始录音"}
            </Button>

            <Button variant="outline" onClick={toggleMute} disabled={!isConnected || isConnecting}>
              {isMuted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
            </Button>

            <Button variant={isTestMode ? "secondary" : "outline"} onClick={toggleTestMode} className="flex-1">
              {isTestMode ? "关闭测试" : "开启测试"}
            </Button>

            <Button variant={showVisualizer ? "secondary" : "outline"} onClick={toggleVisualizer}>
              <BarChart className="h-4 w-4" />
            </Button>
          </div>

          <div className="flex justify-center gap-2">
            <Button variant="outline" size="sm" onClick={toggleAudioPlaybackMethod}>
              切换音频播放方式 ({audioPlaybackMethod === "element" ? "Audio元素" : "WebAudio API"})
            </Button>

            <Button variant={skipSilentAudio ? "secondary" : "outline"} size="sm" onClick={toggleSkipSilentAudio}>
              {skipSilentAudio ? "禁用静音跳过" : "启用静音跳过"}
            </Button>
          </div>

          {/* 在状态显示文本中添加麦克风权限状态 */}
          {/* 修改现有的状态文本行 */}
          <div className="text-xs text-muted-foreground text-center">
            状态: {isConnected ? "已连接" : "未连接"}
            {isRecording ? " | 录音中" : ""}
            {isAudioPlaying ? " | 正在播放" : ""}
            {isMuted ? " | 已静音" : ""}
            {isTestMode ? " | 测试模式" : ""}
            {showVisualizer ? " | 音频可视化" : ""}
            {framesQueue.current.length > 0 ? ` | 帧队列: ${framesQueue.current.length}` : ""}
            {videoStarted ? " | 视频已开始" : ""}
            {skipSilentAudio
              ? ` | 静音跳过: ${skippedSilentVideos.current}个视频/${skippedSilentFrames.current}帧`
              : ""}
            {` | 麦克风: ${
              micPermission === "granted"
                ? "已授权"
                : micPermission === "denied"
                  ? "已拒绝"
                  : micPermission === "prompt"
                    ? "未决定"
                    : "检查中"
            }`}
          </div>

          <SettingsDialog
            serverUrl={serverUrl}
            setServerUrl={setServerUrl}
            token={token}
            setToken={setToken}
            isConnected={isConnected}
            config={modelConfig}
            setConfig={setModelConfig}
          />
        </CardContent>
      </Card>
    </main>
  )
}
