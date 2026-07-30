"use client"

import { useState, useRef, useEffect } from "react"
import { Button } from "@/components/ui/button"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { AlertCircle, BarChart, Circle, Loader2, LockKeyhole, Mic, MicOff, Radio, Sparkles, Volume2, VolumeX } from "lucide-react"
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

// The first speech segment uses a small adaptive A/V preroll.  Eight frames
// at the 25 FPS Wav2Lip clock are 320 ms, so the lower bound keeps the initial
// Speech must not begin until a small, contiguous Wav2Lip runway has decoded.
// This is separate from the larger steady-state video lead maintained after
// audio starts.
const SPEECH_START_BUFFER_FRAMES = 5
const SPEECH_VIDEO_LEAD_FRAMES = 8
const ADAPTIVE_PREROLL_DEFAULT_SEC = 0.40
const ADAPTIVE_PREROLL_MIN_SEC = 0.40
const ADAPTIVE_PREROLL_MAX_SEC = 0.55
const ADAPTIVE_PREROLL_SAFETY_SEC = 0.06
const ADAPTIVE_PREROLL_SAMPLE_WINDOW = 20
// Audio starts only after speech video is actually decoded.  This is merely a
// WebAudio scheduling margin; any remaining idle frames are added separately
// from the real local FIFO at the handoff boundary.
const AUDIO_START_SAFETY_SEC = 0.05

// 定义帧和音频的接口
interface FrameData {
  blob: Blob
  url: string
  imageSource?: ImageBitmap | HTMLImageElement
  receivedAtMs?: number
  decodedAtMs?: number
  decodeMs?: number
  hasAudio: boolean
  audioData?: Uint8Array
  audioPacket?: PendingAudioPacket
  decodedAudioBuffer?: AudioBuffer // 预解码的音频缓冲，播放时无需再 decodeAudioData
  isSilent?: boolean
  audioId?: string // 用于标识帧属于哪个音频组
  segmentId?: string
  turnKey?: string
  audioPtsSamples?: number
  frameIndex?: number
  isIdle?: boolean
  videoSeq?: number
}

interface MediaMeta {
  tts_id?: number
  turn_id?: number
  segment_id?: string
  sentence_id?: number
  chunk_index?: number
  frame_index?: number
  is_first_frame?: boolean
  is_idle?: boolean
  audio_pts_samples?: number
  duration_samples?: number
  sample_rate?: number
  video_seq?: number
}

interface PendingAudioPacket {
  data: Uint8Array
  buffer: AudioBuffer | null
  decodePromise?: Promise<AudioBuffer | null>
  id: string
  meta?: MediaMeta
}

interface CharacterCardData {
  id: string
  name: string
  title: string
  description: string
  greeting: string
  ready: boolean
}

const FALLBACK_CHARACTERS: CharacterCardData[] = [
  { id: "su_shi", name: "苏轼", title: "东坡居士", description: "默认生产角色", greeting: "且坐，听我慢慢说来。", ready: true },
  { id: "li_bai", name: "李白", title: "诗仙李白", description: "角色包待填充", greeting: "", ready: false },
  { id: "li_qingzhao", name: "李清照", title: "易安居士", description: "角色包待填充", greeting: "", ready: false },
]

export default function Home() {
  const [isConnected, setIsConnected] = useState(false)
  const [isConnecting, setIsConnecting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // The browser connects to the actual deployed API ports.  Do not point at
  // localhost:3001: that is the viewer's computer when this page is opened
  // from another device, not the server that runs the character service.
  const [serverUrl, setServerUrl] = useState("ws://10.82.1.239:14001")
  const [token, setToken] = useState("user-token")
  const [characters, setCharacters] = useState<CharacterCardData[]>(FALLBACK_CHARACTERS)
  const [characterId, setCharacterId] = useState("su_shi")
  const [isSwitchingCharacter, setIsSwitchingCharacter] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const [isMuted, setIsMuted] = useState(false)
  const [subtitle, setSubtitle] = useState("")
  const [isAudioPlaying, setIsAudioPlaying] = useState(false)
  const [showVisualizer, setShowVisualizer] = useState(false)
  const [audioData, setAudioData] = useState<Float32Array | null>(null)
  const [frameInterval, setFrameInterval] = useState<number | null>(null)
  const { toast } = useToast()
  const activeCharacter = characters.find((item) => item.id === characterId) || characters[0]

  // Refs
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const audioSocketRef = useRef<WebSocket | null>(null)
  const videoSocketRef = useRef<WebSocket | null>(null)
  const mediaAudioSocketRef = useRef<WebSocket | null>(null)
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
  // JPEG decode is asynchronous and can complete out of order. Keep it out
  // of the WebSocket/audio chain, then release only consecutive ready frames
  // into the presentation queue.
  const decodedFramesPending = useRef<Map<number, FrameData>>(new Map())
  // A JPEG that never resolves must not hold every newer decoded frame behind
  // it. This is separate from decodedFramesPending: entries here are still
  // decoding and therefore have no imageSource yet.
  const decodingFramesPending = useRef<Map<number, {
    frame: FrameData
    timer: ReturnType<typeof setTimeout> | null
  }>>(new Map())
  const skippedDecodeSequences = useRef<Set<number>>(new Set())
  const incomingFrameSequence = useRef<number>(0)
  const nextReadyFrameSequence = useRef<number>(0)
  const frameDecodeGeneration = useRef<number>(0)
  const lastPresentedAtMs = useRef<number>(0)
  // Transport acknowledgement is based only on frames that have actually
  // reached the canvas, never on received/decoded queue length.
  const latestPresentedVideoSeq = useRef<number>(-1)
  const lastSentPresentationAckSeq = useRef<number>(-1)
  const lastPresentationAckAtMs = useRef<number>(0)
  const presentationAckTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const speechLowWaterActive = useRef<boolean>(false)
  const playbackTelemetry = useRef({ slowDecodes: 0, displayGaps: 0, speechUnderruns: 0 })
  // Keep the payload, decoded buffer and ID in one object so a later audio
  // packet can never be paired with the preceding packet's decoded buffer.
  const pendingAudio = useRef<PendingAudioPacket | null>(null)
  const pendingAudioBySegment = useRef<Map<string, PendingAudioPacket>>(new Map())
  // New media protocol: audio arrives directly from TTS (0x21), whereas
  // video can arrive later from Wav2Lip.  These maps keep a PTS timeline
  // rather than pairing audio with a video first-frame packet.
  const directAudioBySegment = useRef<Map<string, PendingAudioPacket>>(new Map())
  const scheduledDirectAudio = useRef<Set<string>>(new Set())
  // The backend increments tts_id for every user recording.  Keep the last
  // accepted id locally so packets from an interrupted reply can never revive
  // its already-stopped audio/video timeline.
  const latestMediaTurnId = useRef<number>(-1)
  const suppressSpeechThroughTurnId = useRef<number>(-1)
  const turnPlaybackOrigin = useRef<Map<string, number>>(new Map())
  // Client-side samples used to learn how much time the next turn needs for
  // its first eight decoded video frames.  They are deliberately local: no
  // backend or TTS scheduling is changed by this adaptation.
  const adaptiveTurnPrerollSec = useRef<number>(ADAPTIVE_PREROLL_DEFAULT_SEC)
  const turnAudioArrivedAtMs = useRef<Map<string, number>>(new Map())
  const turnVideoReadyAtMs = useRef<Map<string, number>>(new Map())
  const turnVideoGateReady = useRef<Set<string>>(new Set())
  const turnSpeechStartDelaySec = useRef<Map<string, number>>(new Map())
  const turnVideoReadySamplesSec = useRef<number[]>([])
  // DecodeAudioData resolves asynchronously and may finish out of order.
  // Keep the next required PTS per turn so decode completion can never alter
  // the media order established by the backend.
  const directTurnNextPtsSamples = useRef<Map<string, number>>(new Map())
  // A PCM WAV round-trip can differ by a handful of samples between the
  // server-side numpy length and browser decode length.  Record a genuine
  // discontinuity once instead of silently retrying the same rejected packet
  // every animation frame.
  const directTurnBlockedPts = useRef<Map<string, string>>(new Map())
  const directTurnGateWaitReported = useRef<Set<string>>(new Set())
  const directTurnHorizonWaitReported = useRef<Set<string>>(new Set())
  const playedAudioIds = useRef<Set<string>>(new Set())
  // Each speech segment receives one AudioContext start time.  Its video
  // frames are presented against that exact clock instead of an independent
  // wall-clock rAF cadence.
  const segmentPlaybackStart = useRef<Map<string, number>>(new Map())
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
  const queueLengthRequestInFlight = useRef<boolean>(false)
  const lastQueueLengthReportAtMs = useRef<number>(0)
  const idleLowWaterReported = useRef<boolean>(false)
  // Four static frames cover 160ms.  Ask the backend for the next unit when
  // five decoded frames remain, leaving enough runway for a ~100ms render.
  const IDLE_REFILL_TRIGGER_FRAMES = 5
  // Static production is server-clocked.  The browser only waits for this
  // initial local runway; it does not request or throttle future idle work.
  const IDLE_START_BUFFER_FRAMES = 12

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
    if ((type === 0x11 || type === 0x12 || type === 0x21) && data.length >= 5) {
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
  const getIdleQueueLength = () => framesQueue.current.reduce(
    (count, frame) => count + (frame.isIdle ? 1 : 0),
    0,
  )

  const sendQueueLength = async (urgent = false) => {
    try {
      if (!isConnected || queueLengthRequestInFlight.current) return false
      const now = performance.now()
      if (!urgent && now - lastQueueLengthReportAtMs.current < 100) return false
      queueLengthRequestInFlight.current = true

      // 构造 HTTP URL - 将 WebSocket 地址转换为 HTTP 地址
      const httpBaseUrl = serverUrl.replace("ws://", "http://");
      
      // 准备要发送的数据
      const payload = {
        token: token,
        length: framesQueue.current.length,
        idle_length: getIdleQueueLength(),
        decode_slow_events: playbackTelemetry.current.slowDecodes,
        display_gap_events: playbackTelemetry.current.displayGaps,
        speech_underrun_events: playbackTelemetry.current.speechUnderruns,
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

      playbackTelemetry.current.slowDecodes = 0
      playbackTelemetry.current.displayGaps = 0
      playbackTelemetry.current.speechUnderruns = 0
      lastQueueLengthReportAtMs.current = performance.now()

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
    } finally {
      queueLengthRequestInFlight.current = false
    }
  };

  const reportIdleLowWater = () => {
    const idleLength = getIdleQueueLength()
    if (idleLength > IDLE_REFILL_TRIGGER_FRAMES) {
      idleLowWaterReported.current = false
      return
    }
    if (!idleLowWaterReported.current) {
      idleLowWaterReported.current = true
      void sendQueueLength(true)
    }
  }
  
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
  const playFromDecodedBuffer = (
    audioBuffer: AudioBuffer,
    audioId?: string,
    requestedStart?: number,
  ): number | null => {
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
      // Give rAF one scheduling interval to present the matching first image
      // before the audio timeline reaches its zero point.
      const startLead = scheduledEndTime.current > now ? 0 : 0.04
      const startTime = Math.max(now + startLead, scheduledEndTime.current, requestedStart ?? 0)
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

      return startTime
    } catch (error) {
      console.error("预解码音频播放失败:", error)
      return null
    }
  }

  // Keep a modest audio runway.  TTS may be ahead of video, but scheduling a
  // whole paragraph into AudioContext would make interruption and recovery
  // impossible.  This is a time-based jitter buffer, not a frame-count queue.
  const AUDIO_SCHEDULE_AHEAD_SEC = 0.80
  // 8 samples at 16 kHz is 0.5 ms: inaudible, but enough to avoid a permanent
  // strict-equality stall caused by WAV decoder/sample-accounting rounding.
  const AUDIO_PTS_CONTINUITY_TOLERANCE_SAMPLES = 8
  const turnKeyFromMeta = (meta?: MediaMeta): string | undefined => {
    return meta?.turn_id === undefined ? undefined : String(meta.turn_id)
  }

  const mediaTurnIdFromMeta = (meta?: MediaMeta): number | undefined => {
    const raw = meta?.turn_id ?? meta?.tts_id
    const value = typeof raw === "number" ? raw : Number(raw)
    return Number.isFinite(value) ? value : undefined
  }

  const rememberMediaTurn = (meta?: MediaMeta) => {
    const turnId = mediaTurnIdFromMeta(meta)
    if (turnId !== undefined) {
      latestMediaTurnId.current = Math.max(latestMediaTurnId.current, turnId)
    }
    return turnId
  }

  const isSuppressedSpeechTurn = (meta?: MediaMeta) => {
    const turnId = rememberMediaTurn(meta)
    return turnId !== undefined && turnId <= suppressSpeechThroughTurnId.current
  }

  // Diagnostics only. Browser console history may be lost when its tab is
  // handed back to the user, so persist the few playback-failure signals in
  // the colocated Next.js server log as well. This never controls media flow.
  const reportPlayback = (event: string, details: Record<string, unknown> = {}) => {
    void fetch("/api/playback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ event, at_ms: Math.round(performance.now()), ...details }),
      keepalive: true,
    }).catch(() => undefined)
  }

  const flushPresentationAck = () => {
    presentationAckTimer.current = null
    const videoSeq = latestPresentedVideoSeq.current
    const socket = videoSocketRef.current
    if (
      videoSeq <= lastSentPresentationAckSeq.current ||
      socket?.readyState !== WebSocket.OPEN
    ) return
    socket.send(JSON.stringify({ type: "frame_presented", video_seq: videoSeq }))
    lastSentPresentationAckSeq.current = videoSeq
    lastPresentationAckAtMs.current = performance.now()
  }

  const acknowledgePresentedFrame = (videoSeq?: number) => {
    if (videoSeq === undefined || videoSeq <= latestPresentedVideoSeq.current) return
    latestPresentedVideoSeq.current = videoSeq
    const remainingMs = Math.max(
      0,
      100 - (performance.now() - lastPresentationAckAtMs.current),
    )
    if (remainingMs === 0) {
      flushPresentationAck()
    } else if (presentationAckTimer.current === null) {
      presentationAckTimer.current = setTimeout(flushPresentationAck, remainingMs)
    }
  }

  const keepTimingMapBounded = (map: Map<string, number>) => {
    while (map.size > 64) {
      const oldest = map.keys().next().value
      if (oldest === undefined) break
      map.delete(oldest)
    }
  }

  const updateAdaptivePrerollSample = (turnKey: string) => {
    const audioArrivedAt = turnAudioArrivedAtMs.current.get(turnKey)
    const videoReadyAt = turnVideoReadyAtMs.current.get(turnKey)
    if (audioArrivedAt === undefined || videoReadyAt === undefined) return

    // Ignore reconnect/clock anomalies rather than allowing one bad client
    // sample to distort the next turns.
    const readinessSec = (videoReadyAt - audioArrivedAt) / 1000
    turnAudioArrivedAtMs.current.delete(turnKey)
    turnVideoReadyAtMs.current.delete(turnKey)
    if (readinessSec < 0.02 || readinessSec > 1.5) return

    const samples = turnVideoReadySamplesSec.current
    samples.push(readinessSec)
    if (samples.length > ADAPTIVE_PREROLL_SAMPLE_WINDOW) samples.shift()

    const ordered = [...samples].sort((a, b) => a - b)
    const p95 = ordered[Math.max(0, Math.ceil(ordered.length * 0.95) - 1)]
    const nextPreroll = Math.min(
      ADAPTIVE_PREROLL_MAX_SEC,
      Math.max(ADAPTIVE_PREROLL_MIN_SEC, p95 + ADAPTIVE_PREROLL_SAFETY_SEC),
    )
    adaptiveTurnPrerollSec.current = nextPreroll
    console.info(
      `[av-preroll] turn=${turnKey} videoReady=${readinessSec.toFixed(3)}s ` +
      `p95=${p95.toFixed(3)}s next=${nextPreroll.toFixed(3)}s n=${ordered.length}`,
    )
  }

  const noteTurnVideoReady = (frame: FrameData) => {
    if (
      !frame.turnKey ||
      frame.isIdle ||
      frame.audioPtsSamples !== 0 ||
      frame.frameIndex === undefined ||
      frame.frameIndex < SPEECH_START_BUFFER_FRAMES - 1 ||
      turnVideoReadyAtMs.current.has(frame.turnKey)
    ) return

    // frame_index is scoped to the first Wav2Lip segment.  Count the static
    // frames still in front of this speech run: they remain part of the video
    // timeline and must play through before audio starts.  This is local
    // presentation timing only, never a request/credit sent back to backend.
    let leadingIdleFrames = 0
    for (const queuedFrame of framesQueue.current) {
      if (!queuedFrame.isIdle) break
      leadingIdleFrames += 1
    }
    turnVideoGateReady.current.add(frame.turnKey)
    turnSpeechStartDelaySec.current.set(
      frame.turnKey,
      leadingIdleFrames / TARGET_FPS + AUDIO_START_SAFETY_SEC,
    )
    turnVideoReadyAtMs.current.set(frame.turnKey, performance.now())
    keepTimingMapBounded(turnVideoReadyAtMs.current)
    updateAdaptivePrerollSample(frame.turnKey)
  }

  const getLeadingIdleFrameCount = () => {
    let leadingIdleFrames = 0
    for (const queuedFrame of framesQueue.current) {
      if (!queuedFrame.isIdle) break
      leadingIdleFrames += 1
    }
    return leadingIdleFrames
  }

  const flushDirectAudioTimeline = () => {
    const output = ensureAudioOutputGraph()
    const now = output.context.currentTime
    const packetsByTurn = new Map<string, Array<[string, PendingAudioPacket]>>()

    for (const [segmentId, packet] of directAudioBySegment.current.entries()) {
      if (scheduledDirectAudio.current.has(segmentId)) continue
      const turnKey = turnKeyFromMeta(packet.meta)
      if (!turnKey) continue
      const packets = packetsByTurn.get(turnKey) || []
      packets.push([segmentId, packet])
      packetsByTurn.set(turnKey, packets)
    }

    // A turn is a strict sample sequence.  In particular, do not allow a
    // later, already-decoded packet to create the turn origin while PTS=0 is
    // still decoding.  That was the source of the mid-sentence frame freeze.
    for (const [turnKey, packets] of packetsByTurn.entries()) {
      packets.sort(([, left], [, right]) =>
        (left.meta?.audio_pts_samples ?? 0) - (right.meta?.audio_pts_samples ?? 0)
      )

      while (true) {
        const expectedPts = directTurnNextPtsSamples.current.get(turnKey)
        const next = packets.find(([, packet]) => {
          if (!packet.buffer) return false
          const pts = packet.meta?.audio_pts_samples ?? 0
          // The first packet must be the real beginning of the turn.  Later
          // packets may differ by a few samples after browser-side WAV decode;
          // a real gap remains blocked and is logged below.
          return expectedPts === undefined
            ? pts === 0
            : Math.abs(pts - expectedPts) <= AUDIO_PTS_CONTINUITY_TOLERANCE_SAMPLES
        })
        if (!next) {
          if (expectedPts !== undefined) {
            const availablePts = packets
              .filter(([, packet]) => Boolean(packet.buffer))
              .map(([, packet]) => packet.meta?.audio_pts_samples ?? 0)
              .join(",")
            const signature = `${expectedPts}|${availablePts || "decoding"}`
            if (directTurnBlockedPts.current.get(turnKey) !== signature) {
              directTurnBlockedPts.current.set(turnKey, signature)
              reportPlayback("pts_blocked", {
                turn: turnKey,
                expected_pts: expectedPts,
                available_pts: availablePts || "decoding",
              })
              console.warn(
                `[media-pts-blocked] turn=${turnKey} expected=${expectedPts} ` +
                `available=${availablePts || "decoding"}`,
              )
            }
          }
          break
        }

        const [segmentId, packet] = next
        const meta = packet.meta
        const sampleRate = meta?.sample_rate || 16000
        const ptsSamples = meta?.audio_pts_samples ?? 0
        const ptsSeconds = ptsSamples / sampleRate
        const existingOrigin = turnPlaybackOrigin.current.get(turnKey)
        if (expectedPts !== undefined && ptsSamples !== expectedPts) {
          reportPlayback("pts_tolerance", {
            turn: turnKey,
            segment: segmentId,
            expected_pts: expectedPts,
            actual_pts: ptsSamples,
          })
          console.info(
            `[media-pts-tolerance] turn=${turnKey} segment=${segmentId} ` +
            `expected=${expectedPts} actual=${ptsSamples}`,
          )
        }
        directTurnBlockedPts.current.delete(turnKey)
        // The first PCM packet must wait for decoded speech video.  The
        // remaining idle tail is measured from the local FIFO at that exact
        // handoff, so static frames are never deleted or skipped.
        if (existingOrigin === undefined && !turnVideoGateReady.current.has(turnKey)) {
          if (!directTurnGateWaitReported.current.has(turnKey)) {
            directTurnGateWaitReported.current.add(turnKey)
            reportPlayback("audio_wait_video_gate", {
              turn: turnKey,
              segment: segmentId,
              queue: framesQueue.current.length,
            })
          }
          break
        }
        // Do not reuse the static-tail count captured when speech video first
        // arrived.  Idle frames keep playing while audio decode/scheduling is
        // pending; the old frozen value could remain above the 0.8s horizon
        // forever and deadlock the next reply.  Re-read the FIFO at every
        // scheduling attempt, while still playing every frame in order.
        const currentStartDelaySec = existingOrigin === undefined
          ? getLeadingIdleFrameCount() / TARGET_FPS + AUDIO_START_SAFETY_SEC
          : 0
        if (existingOrigin === undefined) {
          turnSpeechStartDelaySec.current.set(turnKey, currentStartDelaySec)
        }
        const requestedStart = existingOrigin === undefined
          ? now + currentStartDelaySec
          : existingOrigin + ptsSeconds

        // Do not place audio more than the runway ahead of the hardware
        // clock.  A later rAF tick resumes from this exact PTS.
        if (requestedStart - now > AUDIO_SCHEDULE_AHEAD_SEC) {
          if (!directTurnHorizonWaitReported.current.has(turnKey)) {
            directTurnHorizonWaitReported.current.add(turnKey)
            reportPlayback("audio_wait_horizon", {
              turn: turnKey,
              segment: segmentId,
              wait_ms: Math.round((requestedStart - now) * 1000),
              queue: framesQueue.current.length,
            })
          }
          break
        }

        const startTime = playFromDecodedBuffer(packet.buffer, packet.id, requestedStart)
        if (startTime === null) break

        if (existingOrigin === undefined) {
          turnPlaybackOrigin.current.set(turnKey, startTime)
        }
        directTurnGateWaitReported.current.delete(turnKey)
        directTurnHorizonWaitReported.current.delete(turnKey)
        const durationSamples = Math.max(
          1,
          meta?.duration_samples ?? Math.round(packet.buffer.duration * sampleRate),
        )
        directTurnNextPtsSamples.current.set(turnKey, ptsSamples + durationSamples)
        segmentPlaybackStart.current.set(segmentId, startTime)
        scheduledDirectAudio.current.add(segmentId)
        directAudioBySegment.current.delete(segmentId)
        reportPlayback("audio_scheduled", {
          turn: turnKey,
          segment: segmentId,
          pts: ptsSamples,
          start_delay_ms: Math.round((startTime - now) * 1000),
          queue: framesQueue.current.length,
        })
        const packetIndex = packets.findIndex(([id]) => id === segmentId)
        if (packetIndex >= 0) packets.splice(packetIndex, 1)
        console.log(
          `[media-timeline] audio scheduled segment=${segmentId} ` +
          `pts=${ptsSeconds.toFixed(3)}s start=${startTime.toFixed(3)}s ` +
          `preroll=${existingOrigin === undefined
            ? (turnSpeechStartDelaySec.current.get(turnKey) ?? AUDIO_START_SAFETY_SEC).toFixed(3)
            : "continue"}s`
        )
      }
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
        releaseFrame(firstFrame)

        // 移除队列中所有具有相同audioId的帧
        let skippedCount = 1 // 已经跳过了一帧
        const remainingFrames: FrameData[] = []

        // 从队列的第二个元素开始检查
        for (let i = 1; i < framesQueue.current.length; i++) {
          const nextFrame = framesQueue.current[i]
          if (nextFrame.audioId === silentAudioId) {
            // 释放资源
            releaseFrame(nextFrame)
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
  // A 25 fps stream has a 40 ms frame budget.  250 ms is deliberately much
  // larger than ordinary decode jitter, but short enough that one pathological
  // JPEG cannot freeze all newer frames for a visible beat.
  const JPEG_DECODE_HEAD_TIMEOUT_MS = 250
  // Start a new speech run with 5 decoded frames (200 ms).  Once audio has
  // started, retain an 8-frame / 320 ms warning lead for normal jitter.
  const MIN_START_BUFFER = SPEECH_START_BUFFER_FRAMES
  const VIDEO_LOW_WATER_FRAMES = SPEECH_VIDEO_LEAD_FRAMES
  const VIDEO_DISPLAY_GAP_WARN_MS = 60
  // Keep lip-sync close without treating ordinary browser/JPEG jitter as a
  // reason to throw away a speaking frame.  At 25 fps this is 120 ms (three
  // frames), which is short enough to remain visually aligned with speech.
  const MAX_VIDEO_LAG_SEC = 3 / TARGET_FPS

  const scheduleSegmentAudio = (frame: FrameData): number | undefined => {
    const timelineKey = frame.segmentId || frame.audioId
    if (!timelineKey) return undefined

    const existingStart = segmentPlaybackStart.current.get(timelineKey)
    if (existingStart !== undefined) return existingStart
    if (!frame.hasAudio || !frame.audioId || playedAudioIds.current.has(frame.audioId)) {
      return undefined
    }

    const decodedBuffer = frame.decodedAudioBuffer || frame.audioPacket?.buffer
    if (!decodedBuffer) return undefined

    playedAudioIds.current.add(frame.audioId)
    const startTime = playFromDecodedBuffer(decodedBuffer, frame.audioId)
    if (startTime === null) return undefined

    segmentPlaybackStart.current.set(timelineKey, startTime)
    // Segment IDs are monotonically produced per turn. Keep this map bounded
    // across a long conversation without losing active timing.
    while (segmentPlaybackStart.current.size > 128) {
      const oldestKey = segmentPlaybackStart.current.keys().next().value
      if (oldestKey === undefined) break
      segmentPlaybackStart.current.delete(oldestKey)
    }
    return startTime
  }

  const releaseFrame = (frame: FrameData) => {
    if (frame.imageSource instanceof ImageBitmap) {
      frame.imageSource.close()
    }
    URL.revokeObjectURL(frame.url)
  }

  const clearCanvas = () => {
    const canvas = canvasRef.current
    const context = canvas?.getContext("2d")
    if (canvas && context) context.clearRect(0, 0, canvas.width, canvas.height)
  }

  const resetVideoFrameBuffers = (clearCanvasAfter = true) => {
    frameDecodeGeneration.current += 1
    framesQueue.current.forEach(releaseFrame)
    framesQueue.current = []
    decodedFramesPending.current.forEach(releaseFrame)
    decodedFramesPending.current.clear()
    decodingFramesPending.current.forEach(({ frame, timer }) => {
      if (timer !== null) clearTimeout(timer)
      releaseFrame(frame)
    })
    decodingFramesPending.current.clear()
    skippedDecodeSequences.current.clear()
    incomingFrameSequence.current = 0
    nextReadyFrameSequence.current = 0
    latestPresentedVideoSeq.current = -1
    lastSentPresentationAckSeq.current = -1
    lastPresentationAckAtMs.current = 0
    if (presentationAckTimer.current !== null) {
      clearTimeout(presentationAckTimer.current)
      presentationAckTimer.current = null
    }
    playbackPrimed.current = false
    speechLowWaterActive.current = false
    idleLowWaterReported.current = false
    if (clearCanvasAfter) clearCanvas()
  }

  const enqueueFrame = (frame: FrameData) => {
    // The packet is already atomically paired and decoded. Schedule audio as
    // soon as its first frame enters the queue so adjacent segments remain
    // continuous; presentation below still waits for the returned clock time.
    if (frame.hasAudio) scheduleSegmentAudio(frame)
    framesQueue.current.push(frame)
    noteTurnVideoReady(frame)
    if (!frame.isIdle && framesQueue.current.length >= VIDEO_LOW_WATER_FRAMES) {
      speechLowWaterActive.current = false
    }
    // Never discard a future frame here.  TTS audio is intentionally
    // independent and can arrive far ahead of the playout clock; deleting a
    // FIFO frame by count creates a hole in the video timeline.  Backend
    // production is deliberately independent of this browser FIFO.
  }

  const drainDecodedFramesInOrder = () => {
    while (true) {
      const sequence = nextReadyFrameSequence.current
      const next = decodedFramesPending.current.get(sequence)
      if (next) {
        decodedFramesPending.current.delete(sequence)
        nextReadyFrameSequence.current += 1
        enqueueFrame(next)
        if (!videoStarted) setVideoStarted(true)
        continue
      }
      // Only a decode explicitly declared stale may be bypassed.  Normal
      // out-of-order JPEGs still wait here, preserving the source-frame order.
      if (skippedDecodeSequences.current.delete(sequence)) {
        nextReadyFrameSequence.current += 1
        continue
      }
      break
    }
  }

  const enqueueDecodedFrame = (frame: FrameData) => {
    const sequence = incomingFrameSequence.current++
    const decodeGeneration = frameDecodeGeneration.current
    const receivedAtMs = performance.now()
    frame.receivedAtMs = receivedAtMs

    const bypassStalledHeadDecode = () => {
      const pending = decodingFramesPending.current.get(sequence)
      if (
        !pending ||
        pending.frame !== frame ||
        decodeGeneration !== frameDecodeGeneration.current
      ) return

      // A later frame may have arrived first. Do not relax ordering unless
      // this exact sequence is now the head that blocks presentation.
      if (sequence !== nextReadyFrameSequence.current) {
        pending.timer = setTimeout(bypassStalledHeadDecode, 25)
        return
      }

      decodingFramesPending.current.delete(sequence)
      skippedDecodeSequences.current.add(sequence)
      releaseFrame(frame)
      playbackTelemetry.current.slowDecodes += 1
      reportPlayback("jpeg_decode_head_timeout", {
        sequence,
        wait_ms: Math.round(performance.now() - receivedAtMs),
        queued_decoded: decodedFramesPending.current.size,
      })
      console.warn(
        `[video-decode] bypass stalled head jpeg seq=${sequence} ` +
        `wait=${(performance.now() - receivedAtMs).toFixed(1)}ms`,
      )
      drainDecodedFramesInOrder()
    }

    const timer = setTimeout(bypassStalledHeadDecode, JPEG_DECODE_HEAD_TIMEOUT_MS)
    decodingFramesPending.current.set(sequence, { frame, timer })

    const commitDecoded = (source: ImageBitmap | HTMLImageElement) => {
      const pending = decodingFramesPending.current.get(sequence)
      if (
        decodeGeneration !== frameDecodeGeneration.current ||
        !pending ||
        pending.frame !== frame
      ) {
        if (source instanceof ImageBitmap) source.close()
        URL.revokeObjectURL(frame.url)
        return
      }
      if (pending.timer !== null) clearTimeout(pending.timer)
      decodingFramesPending.current.delete(sequence)
      frame.imageSource = source
      frame.decodedAtMs = performance.now()
      frame.decodeMs = frame.decodedAtMs - receivedAtMs
      if (frame.decodeMs > 20) {
        playbackTelemetry.current.slowDecodes += 1
        console.warn(`[video-decode] slow jpeg decode ${frame.decodeMs.toFixed(1)}ms seq=${sequence}`)
      }
      decodedFramesPending.current.set(sequence, frame)
      drainDecodedFramesInOrder()
    }

    const failDecode = (error: unknown) => {
      console.warn("[video-decode] JPEG decode failed", error)
      const pending = decodingFramesPending.current.get(sequence)
      if (pending?.frame !== frame) return
      if (pending.timer !== null) clearTimeout(pending.timer)
      decodingFramesPending.current.delete(sequence)
      skippedDecodeSequences.current.add(sequence)
      releaseFrame(frame)
      drainDecodedFramesInOrder()
    }

    if (typeof createImageBitmap === "function") {
      createImageBitmap(frame.blob).then(commitDecoded).catch(() => {
        const image = new Image()
        image.onload = () => commitDecoded(image)
        image.onerror = failDecode
        image.src = frame.url
      })
    } else {
      const image = new Image()
      image.onload = () => commitDecoded(image)
      image.onerror = failDecode
      image.src = frame.url
    }
  }

  const drawFrameToCanvas = (frame: FrameData): boolean => {
    const canvas = canvasRef.current
    const source = frame.imageSource
    if (!canvas || !source) {
      releaseFrame(frame)
      return false
    }
    const width = source instanceof ImageBitmap ? source.width : source.naturalWidth
    const height = source instanceof ImageBitmap ? source.height : source.naturalHeight
    const context = canvas.getContext("2d", { alpha: false })
    if (!context || width <= 0 || height <= 0) {
      releaseFrame(frame)
      return false
    }
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    context.drawImage(source, 0, 0, width, height)
    releaseFrame(frame)
    return true
  }

  const discardOverdueVideoFrames = () => {
    const context = audioPlaybackContext.current
    if (!context) return 0

    let dropped = 0
    while (framesQueue.current.length > 0) {
      const candidate = framesQueue.current[0]
      // Static frames are Wav2Lip source-motion continuity, not stale copies
      // of speech. They must play through in FIFO order and are never subject
      // to the audio catch-up drop rule.
      if (candidate.isIdle) break
      const timelineKey = candidate.segmentId || candidate.audioId
      const segmentStart = timelineKey
        ? (segmentPlaybackStart.current.get(timelineKey) ?? scheduleSegmentAudio(candidate))
        : undefined

      // Legacy/idle packets without a shared audio PTS keep their existing
      // FIFO behavior.  Only speech frames with an exact audio clock may be
      // discarded for catch-up.
      if (segmentStart === undefined || candidate.frameIndex === undefined) break

      const framePts = segmentStart + Math.max(0, candidate.frameIndex) / TARGET_FPS
      if (context.currentTime - framePts <= MAX_VIDEO_LAG_SEC) break

      // Do not make a late frame disappear unless the following talking frame
      // is already decoded and belongs to the same reply.  If it is the last
      // ready frame, drawing it a little late preserves motion continuity and
      // avoids the visible freeze that occurred when a brief rAF/decode wobble
      // emptied the queue.
      const successor = framesQueue.current[1]
      if (!successor || successor.isIdle || successor.turnKey !== candidate.turnKey) break

      const stale = framesQueue.current.shift()
      if (stale) {
        releaseFrame(stale)
        dropped += 1
      }
    }
    return dropped
  }

  // 处理帧队列，使用 rAF timestamp 控制 25fps 稳定输出
  const processFrameQueue = (timestamp: number) => {
    if (!isConnected) return
    if (processingFrame.current) return
    flushDirectAudioTimeline()
    if (framesQueue.current.length === 0) {
      const context = audioPlaybackContext.current
      if (context && scheduledEndTime.current > context.currentTime + 0.02 && !speechLowWaterActive.current) {
        speechLowWaterActive.current = true
        playbackTelemetry.current.speechUnderruns += 1
        reportPlayback("speech_underrun", {
          queue: 0,
          audio_ahead_ms: Math.round((scheduledEndTime.current - context.currentTime) * 1000),
        })
        console.warn(`[video-buffer] speech underrun: queue=0 audioAhead=${(scheduledEndTime.current - context.currentTime).toFixed(3)}s`)
      }
      playbackPrimed.current = false
      return
    }

    if (!playbackPrimed.current) {
      // Idle is still generated in 4-frame units so a new speech turn does
      // not wait behind a long Wav2Lip request.  However, starting after only
      // three decoded frames leaves just 120 ms of runway.  A normal 100 ms
      // idle render plus browser/report jitter can then exhaust the FIFO.
      // Static output is now driven solely by the backend media clock.  Hold
      // one 12-frame / 480ms local runway before its first presentation so a
      // short decode or browser scheduling wobble cannot immediately starve
      // the canvas.  This is a display gate, not a feedback signal to the
      // server.
      const requiredStartFrames = framesQueue.current[0]?.isIdle ? IDLE_START_BUFFER_FRAMES : MIN_START_BUFFER
      if (framesQueue.current.length < requiredStartFrames) return
      playbackPrimed.current = true
      lastFrameTime.current = timestamp - FRAME_TIME
    }

    // Audio is the master clock.  If a speaking JPEG is already more than a
    // frame late, it can no longer be displayed in sync; discard only that
    // obsolete visual frame and paint the next due frame immediately.  This
    // must never delay or interrupt the audio timeline.
    const droppedForCatchup = discardOverdueVideoFrames()
    if (framesQueue.current.length === 0) return
    if (droppedForCatchup > 0) {
      lastFrameTime.current = timestamp - FRAME_TIME
    }

    // Do not render any frame from a scheduled segment before the shared
    // AudioContext timeline reaches its corresponding Wav2Lip frame PTS.
    const nextFrame = framesQueue.current[0]
    const activeContext = audioPlaybackContext.current
    if (
      !nextFrame.isIdle &&
      framesQueue.current.length < VIDEO_LOW_WATER_FRAMES &&
      activeContext &&
      scheduledEndTime.current > activeContext.currentTime + 0.02 &&
      !speechLowWaterActive.current
    ) {
      speechLowWaterActive.current = true
      playbackTelemetry.current.speechUnderruns += 1
      reportPlayback("speech_low_water", {
        queue: framesQueue.current.length,
        audio_ahead_ms: Math.round((scheduledEndTime.current - activeContext.currentTime) * 1000),
        segment: nextFrame.segmentId || "unknown",
      })
      console.warn(`[video-buffer] low water: queue=${framesQueue.current.length} audioAhead=${(scheduledEndTime.current - activeContext.currentTime).toFixed(3)}s`)
    }
    const timelineKey = nextFrame.segmentId || nextFrame.audioId
    const segmentStart = timelineKey
      ? (segmentPlaybackStart.current.get(timelineKey) ?? scheduleSegmentAudio(nextFrame))
      : undefined

    // Speech video is never allowed to start on arrival order alone.  Until
    // its direct-TTS audio has a concrete AudioContext start time, keep the
    // frame buffered; idle footage remains free-running.
    if (!nextFrame.isIdle && nextFrame.segmentId && segmentStart === undefined) return

    if (
      segmentStart !== undefined &&
      nextFrame.frameIndex !== undefined &&
      audioPlaybackContext.current
    ) {
      const videoPts = segmentStart + Math.max(0, nextFrame.frameIndex) / TARGET_FPS
      // A tiny margin avoids waiting a whole browser refresh after the audio
      // clock crosses the frame boundary.
      if (audioPlaybackContext.current.currentTime + 0.002 < videoPts) return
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
      const nowMs = performance.now()
      if (lastPresentedAtMs.current > 0) {
        const displayGapMs = nowMs - lastPresentedAtMs.current
        if (displayGapMs > VIDEO_DISPLAY_GAP_WARN_MS && !frame.isIdle) {
          playbackTelemetry.current.displayGaps += 1
          reportPlayback("speech_display_gap", {
            gap_ms: Math.round(displayGapMs),
            queue: framesQueue.current.length,
            segment: frame.segmentId || "unknown",
          })
          console.warn(
            `[video-display] gap=${displayGapMs.toFixed(1)}ms queue=${framesQueue.current.length} ` +
            `decode=${(frame.decodeMs || 0).toFixed(1)}ms segment=${frame.segmentId || "unknown"}`
          )
        }
      }
      lastPresentedAtMs.current = nowMs
      drawFrameToCanvas(frame)

      // Modern packets are scheduled when their decoded first frame enters
      // the queue. This remains a compatibility fallback for legacy packets
      // that carry no decoded buffer or segment metadata.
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

      return () => {
        cancelAnimationFrame(rafId)
      }
    } else {
      if (frameInterval !== null) {
        cancelAnimationFrame(frameInterval)
        setFrameInterval(null)
      }
      queueLengthSender.current = null;
    }
  }, [isConnected])

  // 清理之前的图片URL
  useEffect(() => {
    return () => resetVideoFrameBuffers()
  }, [])

  // 在useEffect部分添加权限检查
  // 在现有的useEffect下方添加这个新的useEffect
  useEffect(() => {
    // 检查麦克风权限
    checkMicrophonePermission()
  }, [])

  // Use the host that served the page and the deployed audio/API port.
  useEffect(() => {
    const wsScheme = window.location.protocol === "https:" ? "wss" : "ws"
    setServerUrl(`${wsScheme}://${window.location.hostname}:14001`)
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const apiUrl = serverUrl.replace(/^ws/, "http")
    fetch(`${apiUrl}/characters`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("character registry unavailable")
        const payload = await response.json()
        if (Array.isArray(payload.characters)) setCharacters(payload.characters)
      })
      .catch(() => {
        // Keep the Su Shi fallback usable while an older backend is restarting.
      })
    return () => controller.abort()
  }, [serverUrl])

  const selectCharacter = async (next: CharacterCardData) => {
    if (next.id === characterId || isSwitchingCharacter) return
    if (!next.ready) {
      toast({ title: `${next.name}角色包尚未就绪`, description: "请补齐资产并在 manifest.json 中启用。" })
      return
    }
    setIsSwitchingCharacter(true)
    try {
      if (isConnected || isConnecting) disconnectSockets()
      const apiUrl = serverUrl.replace(/^ws/, "http")
      const response = await fetch(`${apiUrl}/characters/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token, character_id: next.id }),
      })
      if (!response.ok) throw new Error((await response.json()).detail || "角色切换失败")
      setCharacterId(next.id)
      resetVideoFrameBuffers()
      setVideoStarted(false)
      setSubtitle("")
      toast({ title: `已选择${next.name}`, description: "建立连接后将以该角色开始新会话。" })
    } catch (switchError) {
      toast({ title: "角色切换失败", description: String(switchError), variant: "destructive" })
    } finally {
      setIsSwitchingCharacter(false)
    }
  }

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
      resetVideoFrameBuffers()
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

      resetVideoFrameBuffers()

      audioSocket.binaryType = "arraybuffer"

      audioSocket.onopen = () => {
        console.log("Audio WebSocket connected")

        // Connect to video WebSocket after audio is connected
        const mediaServerUrl = serverUrl.replace(/:\d+$/, ":14002")
        const videoSocket = new WebSocket(`${mediaServerUrl}/video/${token}`)
        videoSocket.binaryType = "arraybuffer"
        videoSocketRef.current = videoSocket
        let mediaAudioSocket: WebSocket | null = null

        videoSocket.onopen = () => {
          console.log("Video WebSocket connected")
          if (attempt !== connectionAttemptRef.current) {
            videoSocket.close()
            return
          }
          // TTS audio has its own WebSocket, so it cannot serialize ahead of
          // JPEGs on the video transport during a long response.
          mediaAudioSocket = new WebSocket(`${mediaServerUrl}/media_audio/${token}`)
          mediaAudioSocket.binaryType = "arraybuffer"
          mediaAudioSocketRef.current = mediaAudioSocket
          mediaAudioSocket.onopen = () => {
            if (attempt !== connectionAttemptRef.current) {
              mediaAudioSocket?.close()
              return
            }
            console.log("Media audio WebSocket connected")
          }
          mediaAudioSocket.onmessage = (event) => {
            void handleVideoMessage(event).catch((messageError) => {
              console.error("Media audio packet processing failed:", messageError)
            })
          }
          mediaAudioSocket.onerror = (error) => {
            console.error("Media audio WebSocket error:", error)
            if (attempt !== connectionAttemptRef.current) return
            mediaAudioSocket?.close()
            videoSocket.close()
            audioSocket.close()
            scheduleReconnect()
          }
          mediaAudioSocket.onclose = () => {
            console.log("Media audio WebSocket closed")
            if (attempt !== connectionAttemptRef.current) return
            setIsConnected(false)
            if (videoSocket.readyState === WebSocket.OPEN) videoSocket.close()
            if (audioSocket.readyState === WebSocket.OPEN) audioSocket.close()
            scheduleReconnect()
          }
          setIsConnected(true)
          setIsConnecting(false)

          // 预创建 AudioContext，避免首次播放音频时懒创建延迟
          ensureAudioOutputGraph()

          toast({ title: "连接成功", description: "已连接到虚拟人交互系统" })
        }

        videoSocket.onmessage = (event) => {
          // A 0x11 audio packet is immediately followed by its 0x12 first
          // image. Serialize asynchronous decoding so the image cannot enter
          // the playback queue before its exact AudioBuffer is ready.
          videoMessageChain.current = videoMessageChain.current
            .then(() => handleVideoMessage(event))
            .catch((messageError) => {
              console.error("Video packet processing failed:", messageError)
            })
        }

        videoSocket.onerror = (error) => {
          console.error("Video WebSocket error:", error)
          setError("Failed to connect to video server")
          setIsConnecting(false)
          setIsConnected(false)
          mediaAudioSocket?.close()
          audioSocket.close()
          scheduleReconnect()
        }

        videoSocket.onclose = () => {
          console.log("Video WebSocket closed")
          if (attempt !== connectionAttemptRef.current) return
          setIsConnected(false)
          mediaAudioSocket?.close()
          if (audioSocket.readyState === WebSocket.OPEN) {
            audioSocket.close()
          }
          // 清空帧队列
          resetVideoFrameBuffers()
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
        if (mediaAudioSocketRef.current?.readyState === WebSocket.OPEN) {
          mediaAudioSocketRef.current.close()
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

    if (mediaAudioSocketRef.current) {
      mediaAudioSocketRef.current.close()
      mediaAudioSocketRef.current = null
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

    clearCanvas()

    // 停止音频可视化
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current)
      animationFrameRef.current = null
    }

    // 清空帧队列并释放所有URL
    resetVideoFrameBuffers()

    // 清理待处理的音频
    pendingAudio.current = null
    pendingAudioBySegment.current.clear()
    directAudioBySegment.current.clear()
    scheduledDirectAudio.current.clear()
    turnPlaybackOrigin.current.clear()
    turnAudioArrivedAtMs.current.clear()
    turnVideoReadyAtMs.current.clear()
    turnVideoGateReady.current.clear()
    turnSpeechStartDelaySec.current.clear()
    turnVideoReadySamplesSec.current = []
    adaptiveTurnPrerollSec.current = ADAPTIVE_PREROLL_DEFAULT_SEC
    directTurnNextPtsSamples.current.clear()
    directTurnBlockedPts.current.clear()
    directTurnGateWaitReported.current.clear()
    directTurnHorizonWaitReported.current.clear()
    segmentPlaybackStart.current.clear()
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

  // Retire one reply without reconnecting either WebSocket.  Closing sockets
  // here used to restart video priming and was the source of the visible
  // freeze at the beginning of the second recorded question.
  const interruptCurrentReplyForUserInput = () => {
    suppressSpeechThroughTurnId.current = Math.max(
      suppressSpeechThroughTurnId.current,
      latestMediaTurnId.current,
    )

    if (currentAudio.current) {
      currentAudio.current.pause()
      currentAudio.current.src = ""
      currentAudio.current = null
    }
    if (audioSourceNode.current) {
      try { audioSourceNode.current.stop() } catch { /* already stopped */ }
      audioSourceNode.current = null
    }
    // Closing the context stops every future AudioBufferSourceNode too, not
    // just the newest node tracked above.
    if (audioPlaybackContext.current && audioPlaybackContext.current.state !== "closed") {
      void audioPlaybackContext.current.close()
    }
    audioPlaybackContext.current = null
    audioGainNode.current = null
    scheduledEndTime.current = 0
    setIsAudioPlaying(false)

    pendingAudio.current = null
    pendingAudioBySegment.current.clear()
    directAudioBySegment.current.clear()
    scheduledDirectAudio.current.clear()
    turnPlaybackOrigin.current.clear()
    turnAudioArrivedAtMs.current.clear()
    turnVideoReadyAtMs.current.clear()
    turnVideoGateReady.current.clear()
    turnSpeechStartDelaySec.current.clear()
    directTurnNextPtsSamples.current.clear()
    directTurnBlockedPts.current.clear()
    directTurnGateWaitReported.current.clear()
    directTurnHorizonWaitReported.current.clear()
    segmentPlaybackStart.current.clear()
    playedAudioIds.current.clear()
    currentAudioId.current = null
    videoMessageChain.current = Promise.resolve()

    // Keep the last painted avatar frame on canvas while fresh idle frames
    // arrive.  This removes the black-screen/12-frame-prime gap on barge-in.
    resetVideoFrameBuffers(false)
    playbackPrimed.current = true
    lastFrameTime.current = performance.now() - FRAME_TIME
    setVideoStarted(true)
    console.info("[reply-interrupt] local media timeline retired", {
      suppressThrough: suppressSpeechThroughTurnId.current,
    })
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

    if (messageType === 0x21) {
      if (isSuppressedSpeechTurn(meta)) {
        console.debug("[reply-interrupt] drop stale direct audio", meta?.turn_id ?? meta?.tts_id)
        return
      }
      // Direct TTS audio: it intentionally does not wait for Wav2Lip.  The
      // first eight decoded video frames of a turn gate only the initial start; every
      // later audio segment is scheduled by its own media PTS.
      try {
        const audioData = packet.payload
        if (audioData.length === 0) return
        const audioId = segmentKey || generateAudioId()
        const directPacket: PendingAudioPacket = {
          data: audioData,
          buffer: null,
          id: audioId,
          meta,
        }
        if (segmentKey) {
          directAudioBySegment.current.set(segmentKey, directPacket)
        }

        // Measure from the first direct-TTS packet of a turn to the eighth
        // decoded matching JPEG. This is the real client-side A/V readiness
        // time used to choose the preroll for later turns.
        const turnKey = turnKeyFromMeta(meta)
        if (turnKey && (meta?.audio_pts_samples ?? 0) === 0) {
          turnAudioArrivedAtMs.current.set(turnKey, performance.now())
          keepTimingMapBounded(turnAudioArrivedAtMs.current)
          updateAdaptivePrerollSample(turnKey)
        }

        const output = ensureAudioOutputGraph()
        const decodeStartedAt = performance.now()
        reportPlayback("audio_decode_start", {
          turn: turnKey || "unknown",
          segment: segmentKey || audioId,
          pts: meta?.audio_pts_samples ?? 0,
          bytes: audioData.byteLength,
        })
        // Register the segment synchronously, then decode outside the
        // WebSocket message chain.  Awaiting decodeAudioData here meant one
        // slow browser decode stopped every later audio and JPEG packet behind
        // it, which is exactly the failure pattern seen at the second reply.
        directPacket.decodePromise = output.context.decodeAudioData(
          audioData.buffer.slice(0) as ArrayBuffer
        )
        void directPacket.decodePromise.then((audioBuffer) => {
          directPacket.buffer = audioBuffer
          reportPlayback("audio_decode_done", {
            turn: turnKey || "unknown",
            segment: segmentKey || audioId,
            pts: meta?.audio_pts_samples ?? 0,
            decode_ms: Math.round(performance.now() - decodeStartedAt),
            samples: audioBuffer.length,
          })
          flushDirectAudioTimeline()
        }).catch((decodeErr) => {
          reportPlayback("audio_decode_failed", {
            turn: turnKey || "unknown",
            segment: segmentKey || audioId,
            pts: meta?.audio_pts_samples ?? 0,
            error: String(decodeErr),
          })
          console.error("Direct TTS audio decode failed:", decodeErr)
        })
      } catch (decodeErr) {
        console.error("Direct TTS audio decode failed:", decodeErr)
      }
      return
    }

    if (messageType === 0x01 || messageType === 0x12) {
      // 接收图片数据
      try {
        const imgData = packet.payload
        const imgBlob = new Blob([imgData], { type: "image/jpeg" })
        const imgUrl = URL.createObjectURL(imgBlob)
        const isIdleFrame = meta?.is_idle === true || segmentKey?.startsWith("idle:") === true
        // Idle is always allowed through: it is the visual resting state after
        // a stop command.  Only stale talking frames are unsafe to display.
        if (!isIdleFrame && isSuppressedSpeechTurn(meta)) {
          URL.revokeObjectURL(imgUrl)
          console.debug("[reply-interrupt] drop stale talking frame", meta?.turn_id ?? meta?.tts_id)
          return
        }
        rememberMediaTurn(meta)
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
            turnKey: turnKeyFromMeta(meta),
            audioPtsSamples: meta?.audio_pts_samples,
            frameIndex: meta?.frame_index,
            isIdle: isIdleFrame,
            videoSeq: meta?.video_seq,
          }

          // 添加到队列
          enqueueDecodedFrame(frame)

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
            turnKey: turnKeyFromMeta(meta),
            audioPtsSamples: meta?.audio_pts_samples,
            frameIndex: meta?.frame_index,
            isIdle: isIdleFrame,
            videoSeq: meta?.video_seq,
          }

          // 添加到队列
          enqueueDecodedFrame(frame)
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

        // Decode before releasing the following first image from the
        // serialized WebSocket chain. Playback itself is intentionally
        // deferred until that first image reaches its AudioContext PTS.
        try {
          const output = ensureAudioOutputGraph()
          pendingPacket.decodePromise = output.context.decodeAudioData(
            audioData.buffer.slice(0) as ArrayBuffer
          )
          const audioBuffer = await pendingPacket.decodePromise
          if (pendingAudio.current && pendingAudio.current.id === audioId) {
            pendingAudio.current.buffer = audioBuffer
          }
          const mappedPacket = segmentKey ? pendingAudioBySegment.current.get(segmentKey) : undefined
          if (mappedPacket && mappedPacket.id === audioId) {
            mappedPacket.buffer = audioBuffer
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

        console.log(`收到音频并完成预解码，等待匹配首帧按同一时间线起播，ID: ${audioId}`)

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
      // Stop local scheduled output at the same instant the new recording is
      // submitted. The server performs the matching tts_id cancellation before
      // ASR, so the next turn cannot be mixed with this old one.
      interruptCurrentReplyForUserInput()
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

  const desktopCharacterGallery = (
    <aside aria-label="选择角色" className="hidden w-[168px] overflow-hidden rounded-[20px] border border-[#d6c49d]/30 bg-[#102127]/78 text-[#edf2ed] shadow-[0_28px_70px_rgba(5,12,14,0.32)] backdrop-blur-md xl:absolute xl:left-0 xl:top-10 xl:block">
      <div className="border-b border-[#d6c49d]/20 bg-[linear-gradient(135deg,rgba(226,198,125,0.16),rgba(16,33,39,0.12))] px-4 py-4">
        <div className="flex items-center gap-2.5">
          <span className="flex h-8 w-8 items-center justify-center rounded-full border border-[#e8cb83]/45 bg-[#d8b668]/10 text-[#ebd69c]">
            <Sparkles className="h-4 w-4" />
          </span>
          <div>
            <h2 className="font-serif text-sm tracking-[0.2em] text-[#f0d995]">人物馆</h2>
            <p className="mt-0.5 text-[10px] text-[#aebbb2]">选择一位人物</p>
          </div>
        </div>
      </div>
      <div className="space-y-2 p-2.5">
        {characters.map((item, index) => {
          const selected = item.id === characterId
          const tint = index === 0 ? "from-[#4a5139] to-[#172e2e]" : index === 1 ? "from-[#3b3a4f] to-[#17242c]" : "from-[#4a3841] to-[#202b30]"
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={selected}
              disabled={!item.ready || isSwitchingCharacter}
              onClick={() => void selectCharacter(item)}
              className={`group relative min-h-[78px] w-full overflow-hidden rounded-xl border px-3 py-2.5 text-left transition-all duration-200 ${selected ? "border-[#efd58d] bg-[#293e36] shadow-[0_0_0_1px_rgba(239,213,141,0.22),0_8px_20px_rgba(0,0,0,0.16)]" : "border-[#d6c49d]/18 bg-[#0b1b20]/70"} ${item.ready ? "hover:-translate-y-0.5 hover:border-[#e5c980]/60 hover:bg-[#193137]" : "cursor-not-allowed opacity-55"}`}
            >
              <span className={`absolute inset-y-0 left-0 w-1 bg-gradient-to-b ${tint} opacity-90`} />
              <span className="relative flex items-center gap-2.5 pl-1">
                <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border font-serif text-base ${selected ? "border-[#f0d995]/65 bg-[#e8cb83]/15 text-[#ffe8aa]" : "border-white/15 bg-black/10 text-[#e4ddc8]"}`}>{item.name.slice(0, 1)}</span>
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-serif text-[15px] tracking-[0.08em] text-[#f2e6c5]">{item.name}</span>
                  <span className="mt-0.5 block truncate text-[10px] text-[#aebbb2]">{item.title}</span>
                </span>
                {!item.ready && <LockKeyhole className="h-3 w-3 shrink-0 text-[#b1b9b3]" />}
              </span>
            </button>
          )
        })}
      </div>
      <p className="border-t border-[#d6c49d]/15 px-3.5 py-3 text-[10px] leading-4 text-[#91a099]">切换人物会结束当前会话，并清空旧音视频。</p>
    </aside>
  )

  return (
    <main
      className="relative min-h-screen bg-[#172028] p-4 text-[#edf2ed] sm:p-7 lg:p-10"
      style={{
        backgroundImage:
          "linear-gradient(118deg, rgba(13, 27, 28, 0.48) 0%, rgba(31, 44, 38, 0.24) 48%, rgba(20, 30, 29, 0.42) 100%), url('/images/su-shi-landscape.png')",
        backgroundPosition: "center",
        backgroundSize: "cover",
        backgroundAttachment: "fixed",
      }}
    >
      <div className="w-full">
      {desktopCharacterGallery}
      <Card className="mx-auto w-full max-w-[920px] overflow-hidden border-[#d6c49d]/35 bg-[#102127]/68 text-[#edf2ed] shadow-[0_32px_100px_rgba(5,12,14,0.38)] backdrop-blur-sm">
        <CardHeader className="relative flex-row items-center justify-between border-b border-[#d6c49d]/25 bg-[#102127]/45 px-5 py-5 sm:px-8">
          <div className="relative pl-4">
            <span className="absolute bottom-1 left-0 top-1 w-px bg-[#d6b66d]" />
            <CardTitle className="font-serif text-xl tracking-[0.24em] text-[#ebd69c] sm:text-2xl">{activeCharacter?.name || "苏轼"}</CardTitle>
          </div>
          <div className="flex items-center gap-2 rounded-full border border-[#d6c49d]/20 bg-[#16312e]/65 px-3 py-1.5 text-xs text-[#d5ddd4] shadow-inner shadow-black/10">
            <Circle className={`h-2.5 w-2.5 fill-current ${isConnected ? "text-emerald-400" : "text-[#8f9b9b]"}`} />
            {isConnecting ? "正在连接" : isConnected ? "在线" : "未连接"}
          </div>
        </CardHeader>
        <CardContent className="space-y-4 p-4 sm:px-8 sm:pb-6 sm:pt-5">
          {error && (
            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          <div>
            <aside aria-label="选择角色" className="overflow-hidden rounded-[18px] border border-[#d6c49d]/25 bg-[#0b1b20]/70 shadow-[0_18px_45px_rgba(4,10,12,0.18)] xl:hidden">
              <div className="border-b border-[#d6c49d]/15 bg-[linear-gradient(90deg,rgba(226,198,125,0.13),rgba(16,33,39,0.12))] px-3.5 py-3">
                <div className="flex items-center gap-2">
                  <span className="flex h-7 w-7 items-center justify-center rounded-full border border-[#e8cb83]/45 bg-[#d8b668]/10 text-[#ebd69c]">
                    <Sparkles className="h-3.5 w-3.5" />
                  </span>
                  <div>
                    <h2 className="font-serif text-sm tracking-[0.18em] text-[#f0d995]">人物馆</h2>
                    <p className="mt-0.5 text-[10px] text-[#9eaca4]">切换会开启新会话</p>
                  </div>
                </div>
              </div>

              <div className="grid gap-2 p-2.5 sm:grid-cols-3 lg:grid-cols-1">
                {characters.map((item, index) => {
                  const selected = item.id === characterId
                  const tint = index === 0 ? "from-[#4a5139] to-[#172e2e]" : index === 1 ? "from-[#3b3a4f] to-[#17242c]" : "from-[#4a3841] to-[#202b30]"
                  return (
                    <button
                      key={item.id}
                      type="button"
                      aria-pressed={selected}
                      disabled={!item.ready || isSwitchingCharacter}
                      onClick={() => void selectCharacter(item)}
                      className={`group relative min-h-[76px] overflow-hidden rounded-xl border px-3 py-2.5 text-left transition-all duration-200 ${selected ? "border-[#efd58d] bg-[#293e36] shadow-[0_0_0_1px_rgba(239,213,141,0.2),0_8px_20px_rgba(0,0,0,0.16)]" : "border-[#d6c49d]/18 bg-[#102127]/75"} ${item.ready ? "hover:-translate-y-0.5 hover:border-[#e5c980]/60 hover:bg-[#193137]" : "cursor-not-allowed opacity-55"}`}
                    >
                      <div className={`absolute inset-y-0 left-0 w-1 bg-gradient-to-b ${tint} opacity-90`} />
                      <div className="relative flex items-center gap-2.5 pl-1">
                        <span className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border font-serif text-base ${selected ? "border-[#f0d995]/65 bg-[#e8cb83]/15 text-[#ffe8aa]" : "border-white/15 bg-black/10 text-[#e4ddc8]"}`}>{item.name.slice(0, 1)}</span>
                        <span className="min-w-0 flex-1">
                          <span className="block truncate font-serif text-[15px] tracking-[0.08em] text-[#f2e6c5]">{item.name}</span>
                          <span className="mt-0.5 block truncate text-[10px] text-[#aebbb2]">{item.title}</span>
                        </span>
                        <span className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] ${item.ready ? (selected ? "border-[#efd58d]/50 bg-[#efd58d]/10 text-[#ffe5a2]" : "border-[#9fb9a5]/35 bg-[#9fb9a5]/10 text-[#cce0cf]") : "border-white/15 bg-black/10 text-[#b1b9b3]"}`}>
                          {!item.ready && <LockKeyhole className="h-2.5 w-2.5" />}
                          {item.ready ? (selected ? "当前" : "可选") : "待配"}
                        </span>
                      </div>
                    </button>
                  )
                })}
              </div>
            </aside>

            <div className="min-w-0 space-y-4">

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

          <div className="mx-auto aspect-square w-full max-w-[760px] rounded-[30px] border border-[#e2d0a2]/65 bg-[linear-gradient(135deg,#eee5cf_0%,#bca878_50%,#eee5cf_100%)] p-[9px] shadow-[0_24px_65px_rgba(5,12,14,0.42)]">
            <div className="relative h-full w-full overflow-hidden rounded-[22px] border border-[#241f17]/35 bg-[#0b1516]">
            {videoStarted ? (
              <canvas
                ref={canvasRef}
                aria-label="虚拟人"
                className="w-full h-full object-contain"
              />
            ) : (
              <div className="flex h-full w-full flex-col items-center justify-center gap-3 text-[#c5d0cb]">
                <Radio className="h-7 w-7 text-[#d6c49d]/70" />
                <p>{isConnected ? "正在等待图像流…" : "等待连接虚拟人服务"}</p>
              </div>
            )}

            {!isConnected && !isConnecting && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/60 p-6 text-center text-white">
                <p>建立连接后，苏轼将在这里出现</p>
              </div>
            )}

            {isConnecting && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/60 text-white">
                <Loader2 className="mr-2 h-7 w-7 animate-spin text-[#d6c49d]" />
                <p>正在连接服务…</p>
              </div>
            )}

            {isConnected && subtitle && (
              <div className="absolute bottom-0 left-0 right-0 bg-black/65 p-4 text-center font-serif text-lg text-[#f3ecd9] backdrop-blur-sm">
                <p>{subtitle}</p>
              </div>
            )}
            </div>
          </div>

          {showVisualizer && (
            <div className="mx-auto h-40 w-full max-w-[760px] rounded-2xl border border-[#d6c49d]/30 bg-[#102127]/85 p-3 shadow-xl shadow-black/20">
              <div className="mb-2 flex items-center justify-between text-xs text-[#b9c9c3]">
                <span className="tracking-[0.12em] text-[#ead7a8]">输出音频波形</span>
                <span>{audioData ? `最新 PCM：${audioData.length.toLocaleString()} samples` : "等待后端音频"}</span>
              </div>
              <AudioVisualizer audioData={audioData || new Float32Array(0)} />
            </div>
          )}

          <div className="mx-auto flex w-full max-w-[760px] flex-wrap gap-2 rounded-[18px] border border-[#d6c49d]/25 bg-[#0b1b20]/92 p-2.5 shadow-[0_18px_40px_rgba(4,10,12,0.28)] backdrop-blur-xl sm:flex-nowrap">
            <Button
              onClick={handleConnect}
              disabled={isConnecting}
              variant={isConnected ? "destructive" : "default"}
              className={`h-11 flex-1 rounded-xl border font-medium ${isConnected ? "border-[#a7524c]/55 bg-[#622f2f] text-[#fff0e7] hover:bg-[#763936]" : "border-[#d7bd7c]/55 bg-[#2e3c35] text-[#f3e7c7] hover:bg-[#3a5044]"}`}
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
              className="h-11 flex-[2] rounded-xl border border-[#7eafa1]/35 bg-[#2d7669] font-medium text-[#f4f6ee] shadow-[inset_0_1px_0_rgba(255,255,255,0.16)] hover:bg-[#398979]"
              onClick={isRecording ? stopRecording : startRecording}
              disabled={!isConnected || isConnecting}
            >
              {isRecording ? <MicOff className="mr-2 h-4 w-4" /> : <Mic className="mr-2 h-4 w-4" />}
              {isRecording ? "停止录音" : "开始录音"}
            </Button>

            <Button variant="outline" onClick={toggleMute} disabled={!isConnected || isConnecting} className="h-11 rounded-xl border-[#d6c49d]/20 bg-[#e7ddc6]/[0.06] px-4 text-[#e7e4d9] hover:bg-[#e7ddc6]/[0.14] hover:text-[#fff8e5]">
              {isMuted ? <VolumeX className="h-4 w-4" /> : <Volume2 className="h-4 w-4" />}
            </Button>

            <Button variant={isTestMode ? "secondary" : "outline"} onClick={toggleTestMode} className="hidden h-12 rounded-xl border-white/15 bg-white/5 text-[#c5d0cb] hover:bg-white/10 hover:text-white">
              {isTestMode ? "关闭测试" : "开启测试"}
            </Button>

            <Button variant={showVisualizer ? "secondary" : "outline"} onClick={toggleVisualizer} className="h-11 rounded-xl border-[#d6c49d]/20 bg-[#e7ddc6]/[0.06] px-4 text-[#c5d0cb] hover:bg-[#e7ddc6]/[0.14] hover:text-[#fff8e5]">
              <BarChart className="h-4 w-4" />
              <span className="ml-2">{showVisualizer ? "隐藏波形" : "显示波形"}</span>
            </Button>
          </div>

          <div className="hidden flex flex-wrap justify-center gap-2">
            <Button variant="outline" size="sm" onClick={toggleAudioPlaybackMethod} className="border-white/10 bg-white/5 text-[#c5d0cb] hover:bg-white/10 hover:text-white">
              切换音频播放方式 ({audioPlaybackMethod === "element" ? "Audio元素" : "WebAudio API"})
            </Button>

            <Button variant={skipSilentAudio ? "secondary" : "outline"} size="sm" onClick={toggleSkipSilentAudio} className="border-white/10 bg-white/5 text-[#c5d0cb] hover:bg-white/10 hover:text-white">
              {skipSilentAudio ? "禁用静音跳过" : "启用静音跳过"}
            </Button>
          </div>

          {/* 在状态显示文本中添加麦克风权限状态 */}
          {/* 修改现有的状态文本行 */}
          <div className="mx-auto max-w-[760px] rounded-xl border border-[#d6c49d]/15 bg-[#102127]/45 px-4 py-2.5 text-center text-xs leading-5 text-[#b7c1b8]">
            状态: {isConnected ? "已连接" : "未连接"}
            {isRecording ? " | 录音中" : ""}
            {isAudioPlaying ? " | 正在播放" : ""}
            {isMuted ? " | 已静音" : ""}
            {isTestMode ? " | 测试模式" : ""}
            {showVisualizer ? " | 音频可视化" : ""}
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

            </div>
          </div>

        </CardContent>
      </Card>
      </div>
    </main>
  )
}
