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
// 512 samples at 16 kHz gives the VAD a 32 ms decision cadence. The old
// 1024-sample callback quantized a 250 ms stop threshold in 64 ms steps.
const VAD_PROCESSOR_BUFFER_SIZE = 512
const VAD_SILENCE_STOP_MS = 200
const MIN_RECORDING_SAMPLES = 10_240 // 640 ms, including the confirmed quiet tail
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
// requestAnimationFrame is suspended in background tabs. Keep the media clock
// advancing there in small batches, with decoded-frame arrivals acting as an
// additional event-driven wake-up when browser timers are throttled.
const BACKGROUND_MEDIA_TICK_MS = 200
const MAX_BACKGROUND_CATCHUP_FRAMES = 75
// A socket open is not proof that the browser has actually painted a frame.
// Give the initial JPEG/decode/rAF path time to complete, then reconnect if it
// did not produce one real canvas draw.  This is deliberately independent of
// audio and of the normal 25fps video clock.
const FIRST_PAINT_WATCHDOG_MS = 1600
const ENABLE_WEBRTC_MEDIA = process.env.NEXT_PUBLIC_ENABLE_WEBRTC_MEDIA !== "0"
const TURN_CREDENTIAL = process.env.NEXT_PUBLIC_TURN_CREDENTIAL ?? ""
const DEFAULT_WEBRTC_ICE_SERVERS: RTCIceServer[] = [
  {
    // The in-app browser maps localhost TURN sockets to the host network.
    // A literal 127.0.0.1 stays inside its browser sandbox and gathers no
    // relay candidate.
    urls: "turn:localhost:3478?transport=tcp",
    username: "vcf",
    credential: TURN_CREDENTIAL,
  },
]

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
  source_seq?: number
  source_asset?: string
  source_index?: number
  continuity_only?: boolean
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
  { id: "li_bai", name: "李白", title: "诗仙李白", description: "已接入人物提示词、RAG、记忆与音视频资产", greeting: "", ready: true },
  { id: "li_qingzhao", name: "李清照", title: "易安居士", description: "已接入人物提示词、RAG、记忆与音视频资产", greeting: "", ready: true },
]

const CHARACTER_DISPLAY_ORDER = new Map(
  FALLBACK_CHARACTERS.map((character, index) => [character.id, index]),
)

function orderCharactersForDisplay(items: CharacterCardData[]): CharacterCardData[] {
  return [...items].sort((left, right) => {
    const leftRank = CHARACTER_DISPLAY_ORDER.get(left.id) ?? Number.MAX_SAFE_INTEGER
    const rightRank = CHARACTER_DISPLAY_ORDER.get(right.id) ?? Number.MAX_SAFE_INTEGER
    return leftRank - rightRank
  })
}

export default function Home() {
  const [isConnected, setIsConnected] = useState(false)
  const [isConnecting, setIsConnecting] = useState(false)
  const [isReconnecting, setIsReconnecting] = useState(false)
  const [error, setError] = useState<string | null>(null)
  // Use the dedicated local SSH tunnels.  Codex's automatic 14001/14002
  // forwarding may retain a stale listener after the remote services restart.
  // Use one address family for the three local SSH forwards.  `localhost`
  // may resolve to ::1 first and was splitting signaling and TURN traffic
  // across two independent forwarding processes during reconnects.
  const [serverUrl, setServerUrl] = useState("ws://127.0.0.1:3001")
  const [token, setToken] = useState("user-token")
  const [characters, setCharacters] = useState<CharacterCardData[]>(FALLBACK_CHARACTERS)
  const [characterId, setCharacterId] = useState("su_shi")
  const [pendingCharacterId, setPendingCharacterId] = useState<string | null>(null)
  const [isSwitchingCharacter, setIsSwitchingCharacter] = useState(false)
  const [isRecording, setIsRecording] = useState(false)
  const [isMuted, setIsMuted] = useState(false)
  const [subtitle, setSubtitle] = useState("")
  const [isAudioPlaying, setIsAudioPlaying] = useState(false)
  const [showVisualizer, setShowVisualizer] = useState(false)
  const [usingWebRTC, setUsingWebRTC] = useState(false)
  const [audioData, setAudioData] = useState<Float32Array | null>(null)
  const { toast } = useToast()
  const displayedCharacterId = pendingCharacterId ?? characterId
  const activeCharacter = characters.find((item) => item.id === displayedCharacterId) || characters[0]

  // Keep reconnects in this tab on one identity, while preventing another
  // browser tab from taking over the same backend session and closing it.
  useEffect(() => {
    const storageKey = "vcf-browser-session-token"
    const existingToken = window.sessionStorage.getItem(storageKey)
    const browserToken = existingToken || `browser-${window.crypto.randomUUID()}`
    window.sessionStorage.setItem(storageKey, browserToken)
    setToken(browserToken)
  }, [])

  // Refs
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const webrtcVideoRef = useRef<HTMLVideoElement>(null)
  const peerConnectionRef = useRef<RTCPeerConnection | null>(null)
  const rtcDiagnosticsRef = useRef<HTMLOutputElement>(null)
  const remoteMediaStreamRef = useRef<MediaStream | null>(null)
  // `videoStarted` is UI state.  This ref is the authoritative signal that a
  // frame reached the canvas, and can therefore be read safely by WebSocket
  // callbacks without depending on a React render having completed.
  const hasPaintedVideoFrame = useRef<boolean>(false)
  const audioSocketRef = useRef<WebSocket | null>(null)
  const videoSocketRef = useRef<WebSocket | null>(null)
  const mediaAudioSocketRef = useRef<WebSocket | null>(null)
  // WebSocket dispatch does not await async onmessage handlers. Serialize all
  // audio/image packets so an image can never overtake the preceding audio
  // decode and trigger a second, out-of-order decode during playback.
  const videoMessageChain = useRef<Promise<void>>(Promise.resolve())
  const reconnectTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  const firstPaintWatchdogTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const connectionAttemptRef = useRef<number>(0)
  // Media from a socket that has been replaced can still finish decoding after
  // close().  Keep a transport epoch so those late callbacks have no path
  // back into the visible/audio queues.
  const mediaConnectionEpoch = useRef<number>(0)
  // A user barge-in does not reconnect the sockets.  Its own reply epoch,
  // combined with the server's monotonic tts_id, retires every packet from the
  // previous answer while allowing the new answer to use the same transports.
  const replyEpoch = useRef<number>(0)
  const replyEpochByTurn = useRef<Map<number, number>>(new Map())
  const manualDisconnectRef = useRef<boolean>(false)
  const audioContext = useRef<AudioContext | null>(null)
  const audioProcessor = useRef<ScriptProcessorNode | null>(null)
  const microphoneStream = useRef<MediaStream | null>(null)
  const recordingStartInFlight = useRef(false)
  // Continuous listening is enabled after a successful connection.  It may be
  // paused manually, but submitting one utterance never disables it.
  const continuousListeningEnabled = useRef(true)
  const audioChunks = useRef<Int16Array[]>([])
  const recordingStartTime = useRef<number>(0)
  const silenceStartTime = useRef<number>(0)
  const isSpeaking = useRef<boolean>(false)
  // One VAD utterance owns one barge-in transaction.  The control message is
  // sent on the first speech chunk; the completed WAV later reuses it.
  const bargeInSentForUtterance = useRef<boolean>(false)
  const bargeInAckTimeout = useRef<ReturnType<typeof setTimeout> | null>(null)
  const isMutedRef = useRef<boolean>(isMuted)
  const maxRecordTimeout = useRef<NodeJS.Timeout | null>(null)
  const animationFrameRef = useRef<number | null>(null)
  const backgroundFramePumpRef = useRef<(() => void) | null>(null)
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

  const isCurrentSpeechTurn = (meta?: MediaMeta) => {
    const turnId = rememberMediaTurn(meta)
    if (turnId === undefined) return true
    if (turnId <= suppressSpeechThroughTurnId.current) return false

    const knownEpoch = replyEpochByTurn.current.get(turnId)
    if (knownEpoch === undefined) {
      replyEpochByTurn.current.set(turnId, replyEpoch.current)
      // A session normally contains only a handful of turns.  Bound this map
      // anyway because the browser can remain connected for a long time.
      while (replyEpochByTurn.current.size > 32) {
        const oldestTurn = replyEpochByTurn.current.keys().next().value
        if (oldestTurn === undefined) break
        replyEpochByTurn.current.delete(oldestTurn)
      }
      return true
    }
    return knownEpoch === replyEpoch.current
  }

  const isRetiredMediaTurn = (meta?: MediaMeta) => {
    const turnId = mediaTurnIdFromMeta(meta)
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
    if (firstPaintWatchdogTimer.current !== null) {
      clearTimeout(firstPaintWatchdogTimer.current)
      firstPaintWatchdogTimer.current = null
    }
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
    if (clearCanvasAfter) {
      hasPaintedVideoFrame.current = false
      setVideoStarted(false)
      clearCanvas()
    }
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
    // Hidden tabs do not receive rAF callbacks. Drive presentation from media
    // arrival as well, so the FIFO and the shared audio clock keep moving.
    if (typeof document !== "undefined" && document.hidden) {
      backgroundFramePumpRef.current?.()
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

    const retryStalledHeadDecode = () => {
      const pending = decodingFramesPending.current.get(sequence)
      if (
        !pending ||
        pending.frame !== frame ||
        decodeGeneration !== frameDecodeGeneration.current
      ) return

      // A later frame may have arrived first. Do not relax ordering unless
      // this exact sequence is now the head that blocks presentation.
      if (sequence !== nextReadyFrameSequence.current) {
        pending.timer = setTimeout(retryStalledHeadDecode, 25)
        return
      }

      // A decode timeout is not permission to remove a source frame. Retry the
      // same JPEG through the HTMLImageElement decoder and keep newer frames
      // ordered behind it until this exact sequence is available.
      pending.timer = null
      playbackTelemetry.current.slowDecodes += 1
      reportPlayback("jpeg_decode_head_timeout", {
        sequence,
        wait_ms: Math.round(performance.now() - receivedAtMs),
        queued_decoded: decodedFramesPending.current.size,
      })
      console.warn(
        `[video-decode] retry stalled head jpeg seq=${sequence} ` +
        `wait=${(performance.now() - receivedAtMs).toFixed(1)}ms`,
      )
      const image = new Image()
      image.onload = () => commitDecoded(image)
      image.onerror = failDecode
      image.src = frame.url
    }

    const timer = setTimeout(retryStalledHeadDecode, JPEG_DECODE_HEAD_TIMEOUT_MS)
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
      console.warn("[video-decode] JPEG decode failed; retrying the same frame", error)
      const pending = decodingFramesPending.current.get(sequence)
      if (pending?.frame !== frame) return
      if (pending.timer !== null) clearTimeout(pending.timer)
      pending.timer = setTimeout(() => {
        const retryImage = new Image()
        retryImage.onload = () => commitDecoded(retryImage)
        retryImage.onerror = failDecode
        retryImage.src = frame.url
      }, 100)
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

  const drawFrameToCanvas = (frame: FrameData): "drawn" | "retry" | "discarded" => {
    const canvas = canvasRef.current
    const source = frame.imageSource
    // The canvas remains mounted, but keep this retry path for the short
    // mount/hydration window and never discard the only first frame because
    // React has not assigned the ref yet.
    if (!canvas) return "retry"
    if (!source) {
      releaseFrame(frame)
      return "discarded"
    }
    const width = source instanceof ImageBitmap ? source.width : source.naturalWidth
    const height = source instanceof ImageBitmap ? source.height : source.naturalHeight
    const context = canvas.getContext("2d", { alpha: false })
    if (!context || width <= 0 || height <= 0) {
      releaseFrame(frame)
      return "discarded"
    }
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width
      canvas.height = height
    }
    context.drawImage(source, 0, 0, width, height)
    releaseFrame(frame)
    return "drawn"
  }

  const discardOverdueVideoFrames = () => {
    // The backend bounds lead before generation. Once a source frame reaches
    // the browser, deleting it would advance body motion without displaying
    // the corresponding pose. Preserve strict FIFO even when audio is late.
    return 0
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

    // Audio supplies presentation timestamps, but it never authorizes deleting
    // a generated body-motion frame. Producer-side bounds prevent runaway lag.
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
      const drawResult = drawFrameToCanvas(frame)
      if (drawResult === "retry") {
        // Do not create a visual hole when a reconnect receives data one
        // render before the persistent canvas ref becomes available.
        framesQueue.current.unshift(frame)
        lastFrameTime.current = timestamp - FRAME_TIME
        processingFrame.current = false
        return
      }
      if (drawResult === "drawn") {
        if (!hasPaintedVideoFrame.current) {
          hasPaintedVideoFrame.current = true
          setVideoStarted(true)
          if (firstPaintWatchdogTimer.current !== null) {
            clearTimeout(firstPaintWatchdogTimer.current)
            firstPaintWatchdogTimer.current = null
          }
          console.info("[video-first-paint] first frame drawn")
        }

        // Update presentation state only after pixels were actually drawn.
        currentFrameIsSilent.current = frame.isSilent || false
        currentFrameAudioId.current = frame.audioId || null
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
      }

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

  // Use rAF while visible, then switch to a batched media-clock pump while the
  // tab is hidden. Browsers throttle background timers, so decoded frame
  // arrivals also invoke the same pump through backgroundFramePumpRef.
  useEffect(() => {
    if (!isConnected) {
      backgroundFramePumpRef.current = null
      queueLengthSender.current = null
      return
    }

    let rafId: number | null = null
    let backgroundTimer: number | null = null
    let disposed = false

    const resumeAudioContexts = () => {
      for (const context of [audioPlaybackContext.current, audioContext.current]) {
        if (context?.state === "suspended") {
          void context.resume().catch((resumeError) => {
            console.warn("AudioContext resume deferred until the next user gesture", resumeError)
          })
        }
      }
    }

    const processBackgroundBatch = () => {
      if (disposed || !document.hidden) return
      const now = performance.now()
      const elapsed = lastFrameTime.current > 0 ? now - lastFrameTime.current : FRAME_TIME
      const dueFrames = Math.max(1, Math.floor(elapsed / FRAME_TIME))
      const batchSize = Math.min(dueFrames, MAX_BACKGROUND_CATCHUP_FRAMES)

      for (let index = 0; index < batchSize; index += 1) {
        const queueLengthBefore = framesQueue.current.length
        const frameTimeBefore = lastFrameTime.current
        const tickTime = frameTimeBefore > 0
          ? Math.min(now, frameTimeBefore + FRAME_TIME)
          : now
        processFrameQueue(tickTime)
        if (
          framesQueue.current.length === queueLengthBefore &&
          lastFrameTime.current === frameTimeBefore
        ) break
      }
    }

    const rafLoop = (timestamp: number) => {
      if (disposed || document.hidden) return
      processFrameQueue(timestamp)
      rafId = requestAnimationFrame(rafLoop)
    }

    const stopSchedulers = () => {
      if (rafId !== null) {
        cancelAnimationFrame(rafId)
        rafId = null
      }
      if (backgroundTimer !== null) {
        window.clearInterval(backgroundTimer)
        backgroundTimer = null
      }
    }

    const startSchedulerForVisibility = () => {
      stopSchedulers()
      resumeAudioContexts()
      if (document.hidden) {
        processBackgroundBatch()
        backgroundTimer = window.setInterval(processBackgroundBatch, BACKGROUND_MEDIA_TICK_MS)
      } else {
        rafId = requestAnimationFrame(rafLoop)
      }
    }

    backgroundFramePumpRef.current = processBackgroundBatch
    document.addEventListener("visibilitychange", startSchedulerForVisibility)
    startSchedulerForVisibility()

    return () => {
      disposed = true
      backgroundFramePumpRef.current = null
      document.removeEventListener("visibilitychange", startSchedulerForVisibility)
      stopSchedulers()
    }
  }, [isConnected])

  // 清理之前的图片URL
  useEffect(() => {
    return () => resetVideoFrameBuffers()
  }, [])

  useEffect(() => {
    let disposed = false
    type ExtendedInboundVideoStats = RTCInboundRtpStreamStats & {
      mediaType?: string
      frameWidth?: number
      frameHeight?: number
      framesPerSecond?: number
      framesReceived?: number
      framesDecoded?: number
      framesDropped?: number
      freezeCount?: number
      totalFreezesDuration?: number
      qpSum?: number
    }

    const sampleRtcStats = async () => {
      const output = rtcDiagnosticsRef.current
      if (!output || disposed) return
      const pc = peerConnectionRef.current
      const video = webrtcVideoRef.current
      if (!pc) {
        output.textContent = JSON.stringify({
          atMs: Date.now(),
          connectionState: "none",
        })
        return
      }
      try {
        const reports = await pc.getStats()
        const inbound: ExtendedInboundVideoStats[] = []
        reports.forEach((report) => {
          const candidate = report as ExtendedInboundVideoStats
          if (
            report.type === "inbound-rtp" &&
            (candidate.kind === "video" || candidate.mediaType === "video")
          ) {
            inbound.push(candidate)
          }
        })
        output.textContent = JSON.stringify({
          atMs: Date.now(),
          connectionState: pc.connectionState,
          video: video
            ? {
                currentTime: video.currentTime,
                width: video.videoWidth,
                height: video.videoHeight,
                readyState: video.readyState,
                paused: video.paused,
              }
            : null,
          inbound: inbound.map((stats) => ({
            timestamp: stats.timestamp,
            bytesReceived: stats.bytesReceived,
            packetsReceived: stats.packetsReceived,
            packetsLost: stats.packetsLost,
            jitter: stats.jitter,
            frameWidth: stats.frameWidth,
            frameHeight: stats.frameHeight,
            framesPerSecond: stats.framesPerSecond,
            framesReceived: stats.framesReceived,
            framesDecoded: stats.framesDecoded,
            framesDropped: stats.framesDropped,
            freezeCount: stats.freezeCount,
            totalFreezesDuration: stats.totalFreezesDuration,
            qpSum: stats.qpSum,
          })),
        })
      } catch (error) {
        output.textContent = JSON.stringify({
          atMs: Date.now(),
          connectionState: pc.connectionState,
          error: String(error),
        })
      }
    }

    void sampleRtcStats()
    const timer = window.setInterval(() => {
      void sampleRtcStats()
    }, 1000)
    return () => {
      disposed = true
      window.clearInterval(timer)
    }
  }, [])

  // 在useEffect部分添加权限检查
  // 在现有的useEffect下方添加这个新的useEffect
  useEffect(() => {
    // 检查麦克风权限
    checkMicrophonePermission()
  }, [])

  useEffect(() => {
    const controller = new AbortController()
    const apiUrl = serverUrl.replace(/^ws/, "http")
    fetch(`${apiUrl}/characters`, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error("character registry unavailable")
        const payload = await response.json()
        if (Array.isArray(payload.characters)) {
          setCharacters(orderCharactersForDisplay(payload.characters))
        }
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
    // A role switch is a hard media boundary. Give the click immediate visual
    // state, then retire the old decoder/queues before any network await lets
    // another old-role frame reach the screen.
    setPendingCharacterId(next.id)
    setIsSwitchingCharacter(true)
    replyEpoch.current += 1
    replyEpochByTurn.current.clear()
    disconnectSockets()
    setSubtitle("")
    try {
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
      setPendingCharacterId(null)
      setIsSwitchingCharacter(false)
    }
  }

  // Connect to WebSocket servers
  const handleConnect = async () => {
    if (isConnected) {
      manualDisconnectRef.current = true
      connectionAttemptRef.current += 1
      disconnectSockets()
      return
    }

    manualDisconnectRef.current = false
    continuousListeningEnabled.current = true
    const attempt = ++connectionAttemptRef.current
    const socketEpoch = ++mediaConnectionEpoch.current
    const selectedCharacterId = characterId
    const isCurrentConnection = () => (
      attempt === connectionAttemptRef.current &&
      socketEpoch === mediaConnectionEpoch.current &&
      !manualDisconnectRef.current
    )
    setIsConnecting(true)
    setError(null)

    const scheduleReconnect = () => {
      if (manualDisconnectRef.current || attempt !== connectionAttemptRef.current) return
      if (reconnectTimerRef.current) return
      setIsConnected(false)
      setIsConnecting(true)
      setIsReconnecting(true)
      setError(null)
      resetVideoFrameBuffers()
      setVideoStarted(false)
      reconnectTimerRef.current = setTimeout(() => {
        reconnectTimerRef.current = null
        handleConnect()
      }, 1000)
    }

    try {
      // The primary audio service owns the role used by LLM/TTS, whereas the
      // media service receives the role in its video URL.  Synchronize the
      // primary service first, then open either WebSocket, so a stable token
      // can never reuse a previous role on a new connection or reconnect.
      const apiUrl = serverUrl.replace(/^ws/, "http")
      const selectionResponse = await fetch(`${apiUrl}/characters/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token, character_id: selectedCharacterId }),
      })
      if (!selectionResponse.ok) {
        throw new Error((await selectionResponse.json()).detail || "角色同步失败")
      }
      if (attempt !== connectionAttemptRef.current || socketEpoch !== mediaConnectionEpoch.current) return

      // Connect to audio WebSocket
      const audioSocket = new WebSocket(`${serverUrl}/audio/${token}`)
      audioSocketRef.current = audioSocket

      resetVideoFrameBuffers()

      audioSocket.binaryType = "arraybuffer"

      audioSocket.onopen = () => {
        console.log("Audio WebSocket connected")
        if (!isCurrentConnection()) {
          audioSocket.close()
          return
        }

        if (ENABLE_WEBRTC_MEDIA) {
          void (async () => {
            const mediaServerUrl = serverUrl.replace(/:\d+$/, ":3002")
            const mediaHttpUrl = mediaServerUrl.replace(/^ws/, "http")
            const configResponse = await fetch(`${mediaHttpUrl}/webrtc/config`)
            if (!configResponse.ok) throw new Error("WebRTC配置获取失败")
            const mediaConfig = await configResponse.json()
            if (!isCurrentConnection()) return
            const configuredIceServers = Array.isArray(mediaConfig.iceServers)
              ? mediaConfig.iceServers
              : []
            const pc = new RTCPeerConnection({
              iceServers: configuredIceServers.length > 0
                ? configuredIceServers
                : DEFAULT_WEBRTC_ICE_SERVERS,
              // Prefer the direct UDP host pair on the LAN and keep TURN as
              // fallback. Forcing relay routes real-time media through
              // TURN/TCP over SSH (TCP-over-TCP), which adds head-of-line
              // blocking and can leave this browser with no usable candidate.
              iceTransportPolicy: "all",
            })
            pc.onicecandidate = (event) => {
              console.log(`[webrtc] iceCandidate=${event.candidate?.candidate || "complete"}`)
            }
            pc.onicecandidateerror = (event) => {
              console.error(
                `[webrtc] iceCandidateError code=${event.errorCode} ` +
                `url=${event.url || "unknown"} text=${event.errorText || "unknown"}`,
              )
            }
            peerConnectionRef.current?.close()
            peerConnectionRef.current = pc
            // Keep a read-only diagnostics handle for browser-side RTC
            // quality tests. This does not alter negotiation or playback.
            ;(window as typeof window & {
              __vcfPeerConnection?: RTCPeerConnection
            }).__vcfPeerConnection = pc
            const remoteStream = new MediaStream()
            remoteMediaStreamRef.current = remoteStream

            const audioTransceiver = pc.addTransceiver("audio", { direction: "recvonly" })
            pc.addTransceiver("video", { direction: "recvonly" })
            const audioJitterBufferTargetMs = Number(mediaConfig.audioJitterBufferTargetMs)
            if (
              Number.isFinite(audioJitterBufferTargetMs) &&
              audioJitterBufferTargetMs >= 0 &&
              "jitterBufferTarget" in audioTransceiver.receiver
            ) {
              try {
                audioTransceiver.receiver.jitterBufferTarget = audioJitterBufferTargetMs
                console.log(`[webrtc] audioJitterBufferTarget=${audioJitterBufferTargetMs}ms`)
              } catch (jitterBufferError) {
                console.warn("WebRTC audio jitter buffer target is not supported", jitterBufferError)
              }
            }

            pc.ontrack = (trackEvent) => {
              if (!isCurrentConnection() || peerConnectionRef.current !== pc) {
                trackEvent.track.stop()
                return
              }
              if (!remoteStream.getTracks().some((track) => track.id === trackEvent.track.id)) {
                remoteStream.addTrack(trackEvent.track)
              }
              const video = webrtcVideoRef.current
              if (video) {
                video.srcObject = remoteStream
                video.muted = isMuted
                void video.play().catch((playError) => {
                  console.warn("WebRTC media autoplay is waiting for user interaction", playError)
                })
              }
            }

            let disconnectedTimer: ReturnType<typeof setTimeout> | null = null
            pc.onconnectionstatechange = () => {
              console.log(`[webrtc] connectionState=${pc.connectionState}`)
              if (!isCurrentConnection() || peerConnectionRef.current !== pc) {
                if (pc.connectionState !== "closed") pc.close()
                return
              }
              if (pc.connectionState === "connected") {
                if (disconnectedTimer) clearTimeout(disconnectedTimer)
                setUsingWebRTC(true)
                setIsConnected(true)
                setIsConnecting(false)
                setIsReconnecting(false)
                setError(null)
                toast({ title: "连接成功", description: "WebRTC 音视频连接已建立" })
                return
              }
              if (pc.connectionState === "disconnected") {
                if (disconnectedTimer) clearTimeout(disconnectedTimer)
                disconnectedTimer = setTimeout(() => {
                  if (
                    pc.connectionState === "disconnected" &&
                    attempt === connectionAttemptRef.current &&
                    !manualDisconnectRef.current
                  ) {
                    pc.close()
                    if (audioSocket.readyState === WebSocket.OPEN) audioSocket.close()
                    scheduleReconnect()
                  }
                }, 2500)
                return
              }
              if (
                pc.connectionState === "failed" &&
                attempt === connectionAttemptRef.current &&
                !manualDisconnectRef.current
              ) {
                if (audioSocket.readyState === WebSocket.OPEN) audioSocket.close()
                scheduleReconnect()
              }
            }

            const offer = await pc.createOffer()
            if (!isCurrentConnection()) {
              pc.close()
              return
            }
            await pc.setLocalDescription(offer)
            if (pc.iceGatheringState !== "complete") {
              await new Promise<void>((resolve) => {
                const timeout = window.setTimeout(resolve, 3000)
                const onGatheringStateChange = () => {
                  if (pc.iceGatheringState === "complete") {
                    window.clearTimeout(timeout)
                    pc.removeEventListener("icegatheringstatechange", onGatheringStateChange)
                    resolve()
                  }
                }
                pc.addEventListener("icegatheringstatechange", onGatheringStateChange)
              })
            }
            if (!isCurrentConnection()) {
              pc.close()
              return
            }
            if (!pc.localDescription) throw new Error("WebRTC Offer创建失败")

            const localCandidateLines = pc.localDescription.sdp
              .split("\n")
              .filter((line) => line.startsWith("a=candidate:"))
              .map((line) => line.trim())
            console.log(`[webrtc] localCandidates=${localCandidateLines.join(" | ") || "none"}`)

            const answerResponse = await fetch(
              `${mediaHttpUrl}/webrtc/offer/${encodeURIComponent(token)}?character_id=${encodeURIComponent(selectedCharacterId)}`,
              {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                  sdp: pc.localDescription.sdp,
                  type: pc.localDescription.type,
                }),
              },
            )
            if (!isCurrentConnection()) {
              pc.close()
              return
            }
            if (!answerResponse.ok) {
              const detail = await answerResponse.text()
              throw new Error(`WebRTC信令失败: ${detail}`)
            }
            const answer = await answerResponse.json()
            if (!isCurrentConnection()) {
              pc.close()
              return
            }
            await pc.setRemoteDescription(answer)
          })().catch((webrtcError) => {
            console.error("WebRTC connection failed", webrtcError)
            if (!isCurrentConnection()) return
            peerConnectionRef.current?.close()
            peerConnectionRef.current = null
            remoteMediaStreamRef.current = null
            setUsingWebRTC(false)
            if (attempt !== connectionAttemptRef.current || manualDisconnectRef.current) return
            if (audioSocket.readyState === WebSocket.OPEN) audioSocket.close()
            scheduleReconnect()
          })
          return
        }

        // Connect to video WebSocket after audio is connected
        const mediaServerUrl = serverUrl.replace(/:\d+$/, ":3002")
        // 14002 is a separate media process, so it cannot read 14001's
        // in-memory selection map. Carry the selected character explicitly.
        const videoSocket = new WebSocket(
          `${mediaServerUrl}/video/${token}?character_id=${encodeURIComponent(selectedCharacterId)}`
        )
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
            void handleVideoMessage(event, socketEpoch).catch((messageError) => {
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
          setIsReconnecting(false)

          // The media socket being open only says the transport is available.
          // A reconnect is healthy only after one JPEG has been drawn.  If the
          // initial frame is lost in transit or decode, close this attempt so
          // the existing onclose path performs a clean retry and asks the
          // backend for a new prime window.
          if (firstPaintWatchdogTimer.current !== null) {
            clearTimeout(firstPaintWatchdogTimer.current)
          }
          firstPaintWatchdogTimer.current = setTimeout(() => {
            firstPaintWatchdogTimer.current = null
            if (
              attempt === connectionAttemptRef.current &&
              !manualDisconnectRef.current &&
              !hasPaintedVideoFrame.current &&
              videoSocket.readyState === WebSocket.OPEN
            ) {
              console.warn(`[video-first-paint] timeout after ${FIRST_PAINT_WATCHDOG_MS}ms; reconnecting`)
              videoSocket.close()
            }
          }, FIRST_PAINT_WATCHDOG_MS)

          // 预创建 AudioContext，避免首次播放音频时懒创建延迟
          ensureAudioOutputGraph()

          toast({ title: "连接成功", description: "已连接到虚拟人交互系统" })
        }

        videoSocket.onmessage = (event) => {
          // A 0x11 audio packet is immediately followed by its 0x12 first
          // image. Serialize asynchronous decoding so the image cannot enter
          // the playback queue before its exact AudioBuffer is ready.
          videoMessageChain.current = videoMessageChain.current
            .then(() => handleVideoMessage(event, socketEpoch))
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
          if (config?.type === "barge_in_ack") {
            if (bargeInAckTimeout.current !== null) {
              clearTimeout(bargeInAckTimeout.current)
              bargeInAckTimeout.current = null
            }
            // The server now emits silence for the retired turn. Restore the
            // WebRTC element without pausing video or rebuilding its stream.
            if (webrtcVideoRef.current) {
              webrtcVideoRef.current.muted = isMutedRef.current
            }
            console.info("[barge-in] server acknowledged", config)
            return
          }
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
        if (peerConnectionRef.current) {
          peerConnectionRef.current.close()
          peerConnectionRef.current = null
        }
        remoteMediaStreamRef.current = null
        setUsingWebRTC(false)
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
    continuousListeningEnabled.current = false
    connectionAttemptRef.current += 1
    // Invalidate callbacks already queued by the sockets being closed.
    mediaConnectionEpoch.current += 1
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

    if (peerConnectionRef.current) {
      peerConnectionRef.current.close()
      peerConnectionRef.current = null
    }
    if (remoteMediaStreamRef.current) {
      remoteMediaStreamRef.current.getTracks().forEach((track) => track.stop())
      remoteMediaStreamRef.current = null
    }
    if (webrtcVideoRef.current) {
      // srcObject=null alone may leave the decoder's last composited frame on
      // screen. load() resets that media element immediately, so the next
      // character can never inherit a painted frame from the previous one.
      webrtcVideoRef.current.pause()
      webrtcVideoRef.current.srcObject = null
      webrtcVideoRef.current.removeAttribute("src")
      webrtcVideoRef.current.load()
    }
    setUsingWebRTC(false)

    setIsConnected(false)
    setIsReconnecting(false)

    // 清理音频资源
    if (audioProcessor.current) {
      audioProcessor.current.disconnect()
      audioProcessor.current = null
    }

    if (microphoneStream.current) {
      microphoneStream.current.getTracks().forEach((track) => track.stop())
      microphoneStream.current = null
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
    replyEpoch.current += 1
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

    // Keep every already-decoded video frame. Barge-in retires old audio, not
    // the one global body-motion FIFO.
    playbackPrimed.current = true
    lastFrameTime.current = performance.now() - FRAME_TIME
    setVideoStarted(true)
    console.info("[reply-interrupt] local media timeline retired", {
      suppressThrough: suppressSpeechThroughTurnId.current,
      replyEpoch: replyEpoch.current,
    })
  }

  const beginBargeInForUserSpeech = () => {
    if (bargeInSentForUtterance.current) return
    bargeInSentForUtterance.current = true
    interruptCurrentReplyForUserInput()

    const socket = audioSocketRef.current
    if (socket?.readyState !== WebSocket.OPEN) return

    // Mute only the remote audio for the control-message round trip. The video
    // element keeps playing the same MediaStream and therefore never loses its
    // decoder, clock or last/global source position.
    if (webrtcVideoRef.current) webrtcVideoRef.current.muted = true
    socket.send(JSON.stringify({ type: "barge_in", client_time_ms: Date.now() }))
    if (bargeInAckTimeout.current !== null) clearTimeout(bargeInAckTimeout.current)
    bargeInAckTimeout.current = setTimeout(() => {
      bargeInAckTimeout.current = null
      if (webrtcVideoRef.current) {
        webrtcVideoRef.current.muted = isMutedRef.current
      }
    }, 300)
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
  const handleVideoMessage = async (event: MessageEvent, socketEpoch: number) => {
    // WebSocket close is asynchronous.  Do this check before parsing or
    // decoding so an old role cannot consume work or re-enter a fresh queue.
    if (socketEpoch !== mediaConnectionEpoch.current) return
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
      if (!isCurrentSpeechTurn(meta)) {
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
        const retiredFrame = meta?.continuity_only === true || isRetiredMediaTurn(meta)
        const isIdleFrame = meta?.is_idle === true || segmentKey?.startsWith("idle:") === true || retiredFrame
        // Retired speech audio is stopped immediately, but its already-created
        // pictures still carry required consecutive body poses. Treat them as
        // continuity-only video instead of deleting them.
        rememberMediaTurn(meta)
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

    if (audioProcessor.current || recordingStartInFlight.current) return

    // 检查麦克风权限
    if (micPermission !== "granted") {
      const permissionGranted = await requestMicrophonePermission()
      if (!permissionGranted) return
    }

    recordingStartInFlight.current = true
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          sampleRate: 16000,
          channelCount: 1,
          noiseSuppression: true,
          echoCancellation: true,
        },
      })

      microphoneStream.current = stream

      audioContext.current = new (window.AudioContext || window.webkitAudioContext)({
        sampleRate: 16000,
      })

      const source = audioContext.current.createMediaStreamSource(stream)
      audioProcessor.current = audioContext.current.createScriptProcessor(
        VAD_PROCESSOR_BUFFER_SIZE,
        1,
        1,
      )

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
          if (!isSpeaking.current) beginBargeInForUserSpeech()
          isSpeaking.current = true
          silenceStartTime.current = Date.now()
        } else if (isSpeaking.current) {
          const silenceDuration = Date.now() - silenceStartTime.current
          if (silenceDuration > VAD_SILENCE_STOP_MS) stopRecording(true, true)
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
    } finally {
      recordingStartInFlight.current = false
    }
  }

  // Stop recording and send audio
  // `keepListening` finishes only the current utterance.  The microphone and
  // VAD remain connected, so the next user utterance has no getUserMedia or
  // AudioContext restart gap.
  const stopRecording = (sendAudio = true, keepListening = false) => {
    if (maxRecordTimeout.current) clearTimeout(maxRecordTimeout.current)

    if (!keepListening && audioProcessor.current) {
      audioProcessor.current.disconnect()
      audioProcessor.current = null
    }

    if (!keepListening && microphoneStream.current) {
      microphoneStream.current.getTracks().forEach((track) => track.stop())
      microphoneStream.current = null
    }

    if (!keepListening && audioContext.current && audioContext.current.state !== "closed") {
      audioContext.current.close()
      audioContext.current = null
    }

    if (!sendAudio) {
      audioChunks.current = []
      isSpeaking.current = false
      recordingStartTime.current = 0
      bargeInSentForUtterance.current = false
      setIsRecording(false)
      return
    }

    // Keep a small minimum ASR input without tying it to the callback size.
    // The former 20 x 1024 rule padded short utterances to 1.28 seconds.
    let recordedSamples = audioChunks.current.reduce((sum, chunk) => sum + chunk.length, 0)
    while (recordedSamples < MIN_RECORDING_SAMPLES) {
      const paddingSamples = Math.min(
        VAD_PROCESSOR_BUFFER_SIZE,
        MIN_RECORDING_SAMPLES - recordedSamples,
      )
      audioChunks.current.push(new Int16Array(paddingSamples))
      recordedSamples += paddingSamples
    }
    
    if (audioChunks.current.length === 0) {
      isSpeaking.current = false
      if (keepListening) {
        silenceStartTime.current = Date.now()
        setIsRecording(true)
      } else {
        setIsRecording(false)
      }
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
    if (keepListening) {
      // Reset the utterance state before the WebSocket send.  The next audio
      // callback can immediately begin collecting a new sentence while the
      // server processes this one.
      audioChunks.current = []
      isSpeaking.current = false
      recordingStartTime.current = Date.now()
      silenceStartTime.current = Date.now()
    }
    if (audioSocketRef.current?.readyState === WebSocket.OPEN && !isMuted) {
      // Stop local scheduled output at the same instant the new recording is
      // submitted. The server performs the matching tts_id cancellation before
      // ASR, so the next turn cannot be mixed with this old one.
      if (!bargeInSentForUtterance.current) interruptCurrentReplyForUserInput()
      audioSocketRef.current.send(wavBuffer)
      bargeInSentForUtterance.current = false
      console.log("录音已发送")
      toast({ title: "录音已发送", description: "正在等待回复..." })
    } else {
      toast({ title: "发送失败", description: "未连接到服务器或已静音", variant: "destructive" })
    }

    setIsRecording(keepListening)
  }

  const toggleContinuousListening = () => {
    if (isRecording) {
      continuousListeningEnabled.current = false
      stopRecording(false)
      toast({ title: "已暂停监听", description: "点击恢复监听后再继续对话" })
      return
    }

    continuousListeningEnabled.current = true
    void startRecording()
  }

  // Start the persistent microphone/VAD once after connecting.  Normal turns
  // keep this stream alive; this timer is only for initial connection/recovery.
  useEffect(() => {
    if (!isConnected || isMuted || isRecording || !continuousListeningEnabled.current) return
    const timer = window.setTimeout(() => {
      void startRecording()
    }, 80)
    return () => window.clearTimeout(timer)
  }, [isConnected, isMuted, isRecording])

  // Toggle mute
  const toggleMute = () => {
    isMutedRef.current = !isMuted
    if (webrtcVideoRef.current) webrtcVideoRef.current.muted = !isMuted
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

  const characterGallery = (
    <aside
      aria-label="选择角色"
      className="relative min-h-[480px] overflow-hidden border border-[#d8bf7c]/35 bg-[#0b1b20]/92 p-4 text-[#edf2ed] shadow-[0_26px_80px_rgba(4,10,12,0.38)] backdrop-blur-xl lg:sticky lg:top-0 lg:h-[100dvh] lg:min-h-0 lg:rounded-none lg:border-y-0 lg:border-l-0 lg:px-4 lg:py-6"
    >
      <div className="pointer-events-none absolute -right-20 -top-20 h-52 w-52 rounded-full bg-[#d9bd72]/10 blur-3xl" />
      <div className="relative mb-4 flex items-center gap-3 border-b border-[#d6c49d]/18 pb-4">
        <span className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl border border-[#e8cb83]/45 bg-[#d8b668]/12 text-[#f2d98f] shadow-inner shadow-[#f2d98f]/10">
          <Sparkles className="h-5 w-5" />
        </span>
        <div>
          <p className="text-[9px] font-medium uppercase tracking-[0.28em] text-[#baa977]">Character</p>
          <h2 className="mt-0.5 font-serif text-2xl tracking-[0.18em] text-[#f0d995]">人物馆</h2>
        </div>
      </div>

      <div className="relative space-y-3">
        {characters.map((item, index) => {
          const selected = item.id === displayedCharacterId
          const switchingToThis = item.id === pendingCharacterId
          const portraitTone = index === 0
            ? "from-[#c8ae66]/25 via-[#526445]/12 to-transparent"
            : index === 1
              ? "from-[#8580b2]/22 via-[#39425d]/12 to-transparent"
              : "from-[#b47c91]/22 via-[#5b3949]/12 to-transparent"
          const monogramTone = index === 0
            ? "border-[#d9c178]/45 bg-[#8b7b48]/18 text-[#ffe5a0]"
            : index === 1
              ? "border-[#aaa4d3]/40 bg-[#66628c]/18 text-[#ddd9ff]"
              : "border-[#d6a0b4]/40 bg-[#8e596d]/18 text-[#ffd8e6]"
          return (
            <button
              key={item.id}
              data-character-id={item.id}
              type="button"
              aria-pressed={selected}
              aria-busy={switchingToThis}
              disabled={!item.ready || isSwitchingCharacter}
              onClick={() => void selectCharacter(item)}
              className={`group relative flex min-h-[116px] w-full items-center overflow-hidden rounded-[22px] border p-4 text-left transition-all duration-300 ${selected ? "border-[#efd58d] bg-[#263b34]/96 shadow-[0_0_0_1px_rgba(239,213,141,0.24),0_18px_38px_rgba(0,0,0,0.22)]" : "border-[#d6c49d]/20 bg-[#102127]/80 shadow-[0_12px_28px_rgba(0,0,0,0.13)] hover:border-[#e5c980]/55 hover:bg-[#183139]/92"} disabled:cursor-wait`}
            >
              <span className={`pointer-events-none absolute inset-0 bg-gradient-to-br ${portraitTone}`} />
              <span className="pointer-events-none absolute -right-2 -top-5 font-serif text-[88px] leading-none text-white/[0.035]">{item.name.slice(0, 1)}</span>
              <span className="relative flex w-full items-center gap-4">
                <span className={`flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl border font-serif text-xl shadow-inner ${monogramTone}`}>{item.name.slice(0, 1)}</span>
                <span className="min-w-0 flex-1">
                  <span className="block font-serif text-xl tracking-[0.12em] text-[#f3e7c7]">{item.name}</span>
                  <span className="mt-1 block truncate text-[11px] tracking-[0.08em] text-[#c3b788]">{item.title}</span>
                  <span className={`mt-2 inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-[9px] ${selected ? "border-[#efd58d]/45 bg-[#efd58d]/12 text-[#ffe5a2]" : item.ready ? "border-[#8fb39a]/30 bg-[#6b9275]/10 text-[#bdd2c1]" : "border-white/15 bg-black/10 text-[#aeb7b1]"}`}>
                    {switchingToThis && <Loader2 className="h-2.5 w-2.5 animate-spin" />}
                    {item.ready ? (switchingToThis ? "切换中" : selected ? "当前人物" : "可选") : "待配"}
                  </span>
                </span>
                <span className={`shrink-0 text-xl transition-transform duration-300 ${selected ? "text-[#efd58d]" : "text-[#788a82] group-hover:translate-x-1 group-hover:text-[#d7c58d]"}`}>&rsaquo;</span>
              </span>
            </button>
          )
        })}
      </div>
    </aside>
  )

  return (
    <main
      className="relative min-h-screen bg-[#172028] p-4 text-[#edf2ed] sm:p-7 lg:h-[100dvh] lg:min-h-0 lg:overflow-hidden lg:py-0 lg:pl-0 lg:pr-10"
      style={{
        backgroundImage:
          "linear-gradient(118deg, rgba(13, 27, 28, 0.48) 0%, rgba(31, 44, 38, 0.24) 48%, rgba(20, 30, 29, 0.42) 100%), url('/images/su-shi-landscape.png')",
        backgroundPosition: "center",
        backgroundSize: "cover",
        backgroundAttachment: "fixed",
      }}
    >
      <div className="grid w-full items-start gap-6 lg:h-[100dvh] lg:grid-cols-[288px_minmax(0,1fr)] lg:items-stretch">
        {characterGallery}
        <div className="mx-auto w-full max-w-[1120px] lg:flex lg:h-[100dvh] lg:min-h-0 lg:items-stretch lg:py-3">
      <Card className="w-full overflow-hidden border-[#d6c49d]/35 bg-[#102127]/68 text-[#edf2ed] shadow-[0_32px_100px_rgba(5,12,14,0.38)] backdrop-blur-sm lg:flex lg:h-full lg:min-h-0 lg:flex-col">
        <CardHeader className="relative flex-row items-center justify-between border-b border-[#d6c49d]/25 bg-[#102127]/45 px-5 py-5 sm:px-8 lg:shrink-0 lg:px-6 lg:py-3">
          <div className="relative pl-4">
            <span className="absolute bottom-1 left-0 top-1 w-px bg-[#d6b66d]" />
            <CardTitle className="font-serif text-xl tracking-[0.24em] text-[#ebd69c] sm:text-2xl">{activeCharacter?.name || "苏轼"}</CardTitle>
          </div>
          <div aria-live="polite" className="flex items-center gap-2 rounded-full border border-[#d6c49d]/20 bg-[#16312e]/65 px-3 py-1.5 text-xs text-[#d5ddd4] shadow-inner shadow-black/10">
            <Circle className={`h-2.5 w-2.5 fill-current ${isConnected ? "text-emerald-400" : "text-[#8f9b9b]"}`} />
            {isSwitchingCharacter && <Loader2 className="h-3 w-3 animate-spin text-[#f0d995]" />}
            {isSwitchingCharacter ? "正在切换到" + (activeCharacter?.name || "目标角色") : isConnecting ? (isReconnecting ? "正在重连" : "正在连接") : isConnected ? "在线" : "未连接"}
          </div>
        </CardHeader>
        <CardContent className="space-y-4 p-4 sm:px-8 sm:pb-6 sm:pt-5 lg:flex lg:min-h-0 lg:flex-1 lg:flex-col lg:space-y-2 lg:px-4 lg:pb-3 lg:pt-3">
          {error && !isReconnecting && (
            <Alert variant="destructive">
              <AlertCircle className="h-4 w-4" />
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}

          <div className="lg:flex lg:min-h-0 lg:flex-1">
            <div className="min-w-0 space-y-4 lg:flex lg:min-h-0 lg:flex-1 lg:flex-col lg:space-y-2">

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

          <div className="mx-auto aspect-square w-[min(calc(100vh-176px),100%)] rounded-[30px] border border-[#e2d0a2]/65 bg-[linear-gradient(135deg,#eee5cf_0%,#bca878_50%,#eee5cf_100%)] p-[9px] shadow-[0_24px_65px_rgba(5,12,14,0.42)] lg:min-h-0 lg:w-auto lg:max-w-full lg:flex-1 lg:self-center">
            <div className="relative h-full w-full overflow-hidden rounded-[22px] border border-[#241f17]/35 bg-[#0b1516]">
            <video
              ref={webrtcVideoRef}
              aria-label="虚拟人 WebRTC 视频"
              autoPlay
              playsInline
              muted={isMuted}
              onPlaying={() => {
                hasPaintedVideoFrame.current = true
                setVideoStarted(true)
              }}
              className={`h-full w-full object-cover ${usingWebRTC ? "block" : "hidden"}`}
            />
            <output
              ref={rtcDiagnosticsRef}
              data-testid="rtc-debug-stats"
              aria-hidden="true"
              className="hidden"
            />
            <canvas
              ref={canvasRef}
              aria-label="虚拟人"
              className={`h-full w-full object-cover ${usingWebRTC ? "hidden" : "block"}`}
            />

            {!videoStarted && !isConnecting && (
              <div className="absolute inset-0 flex h-full w-full flex-col items-center justify-center gap-3 bg-[#0b1516] text-[#c5d0cb]">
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
                <p>{isReconnecting ? "正在自动重连…" : "正在连接服务…"}</p>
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
            <div className="mx-auto h-40 w-full max-w-[760px] shrink-0 rounded-2xl border border-[#d6c49d]/30 bg-[#102127]/85 p-3 shadow-xl shadow-black/20">
              <div className="mb-2 flex items-center justify-between text-xs text-[#b9c9c3]">
                <span className="tracking-[0.12em] text-[#ead7a8]">输出音频波形</span>
                <span>{audioData ? `最新 PCM：${audioData.length.toLocaleString()} samples` : "等待后端音频"}</span>
              </div>
              <AudioVisualizer audioData={audioData || new Float32Array(0)} />
            </div>
          )}

          <div className="mx-auto flex w-full max-w-[760px] shrink-0 flex-wrap gap-2 rounded-[18px] border border-[#d6c49d]/25 bg-[#0b1b20]/92 p-2.5 shadow-[0_18px_40px_rgba(4,10,12,0.28)] backdrop-blur-xl sm:flex-nowrap">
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
              variant="default"
              className="h-11 flex-[2] rounded-xl border border-[#7eafa1]/35 bg-[#2d7669] font-medium text-[#f4f6ee] shadow-[inset_0_1px_0_rgba(255,255,255,0.16)] hover:bg-[#398979]"
              onClick={toggleContinuousListening}
              disabled={!isConnected || isConnecting}
            >
              {isRecording ? <MicOff className="mr-2 h-4 w-4" /> : <Mic className="mr-2 h-4 w-4" />}
              {isRecording ? "暂停监听" : "恢复监听"}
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
          <div className="mx-auto max-w-[760px] shrink-0 rounded-xl border border-[#d6c49d]/15 bg-[#102127]/45 px-4 py-2.5 text-center text-xs leading-5 text-[#b7c1b8] lg:hidden">
            状态: {isConnected ? "已连接" : "未连接"}
            {isRecording ? " | 正在监听" : ""}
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
      </div>
    </main>
  )
}
