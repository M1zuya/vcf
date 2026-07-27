"use client"

import { useState } from "react"
import { Button } from "@/components/ui/button"
import { Input } from "@/components/ui/input"
import { Label } from "@/components/ui/label"
import { Checkbox } from "@/components/ui/checkbox"
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogTrigger, DialogFooter } from "@/components/ui/dialog"
import { SettingsIcon } from "lucide-react"

interface SettingsDialogProps {
  serverUrl: string
  setServerUrl: (url: string) => void
  token: string
  setToken: (token: string) => void
  isConnected: boolean
  config: ModelConfig
  setConfig: (config: ModelConfig) => void
}

export interface ModelConfig {
  avatar_id: string
  face: string
  audio: string
  outfile: string
  static: boolean
  fps: number
  pads: number[]
  face_det_batch_size: number
  musetalk_batch_size: number
  resize_factor: number
  crop: number[]
  box: number[]
  rotate: boolean
  nosmooth: boolean
  musetalk_host: string
  musetalk_port: string
}

export function SettingsDialog({
  serverUrl,
  setServerUrl,
  token,
  setToken,
  isConnected,
  config,
  setConfig,
}: SettingsDialogProps) {
  const [open, setOpen] = useState(false)
  const [localConfig, setLocalConfig] = useState<ModelConfig>(config)

  const handleSave = () => {
    setConfig(localConfig)
    setOpen(false)
  }

  const updatePadsValue = (index: number, value: string) => {
    const newPads = [...localConfig.pads]
    newPads[index] = Number.parseInt(value) || 0
    setLocalConfig({ ...localConfig, pads: newPads })
  }

  const updateCropValue = (index: number, value: string) => {
    const newCrop = [...localConfig.crop]
    newCrop[index] = Number.parseInt(value) || -1
    setLocalConfig({ ...localConfig, crop: newCrop })
  }

  const updateBoxValue = (index: number, value: string) => {
    const newBox = [...localConfig.box]
    newBox[index] = Number.parseInt(value) || -1
    setLocalConfig({ ...localConfig, box: newBox })
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button
          variant="outline"
          size="sm"
          disabled={isConnected}
          className="gap-2 border-[#c8ad70]/45 bg-[#163027]/90 text-[#f0dfaf] shadow-[0_8px_24px_rgba(0,0,0,0.22)] hover:border-[#efd48e]/75 hover:bg-[#214635] hover:text-[#fff5d4]"
        >
          <SettingsIcon className="h-4 w-4" />
          设置
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-2xl max-h-[90vh] overflow-y-auto">
        <DialogHeader>
          <DialogTitle>系统设置</DialogTitle>
        </DialogHeader>

        <div className="grid gap-6 py-4">
          <div className="grid gap-2">
            <h3 className="text-lg font-semibold">连接设置</h3>
            <div className="grid gap-2">
              <Label htmlFor="server-url">服务器地址</Label>
              <Input
                id="server-url"
                value={serverUrl}
                onChange={(e) => setServerUrl(e.target.value)}
                placeholder="ws://localhost:14001"
              />
              <p className="text-xs text-muted-foreground">WebSocket 服务器地址，视频服务器将自动使用端口 14002</p>
            </div>

            <div className="grid gap-2">
              <Label htmlFor="token">用户令牌</Label>
              <Input id="token" value={token} onChange={(e) => setToken(e.target.value)} placeholder="user-token" />
              <p className="text-xs text-muted-foreground">用于识别用户的唯一令牌</p>
            </div>

            <div className="border-t pt-4 mt-2">
              <h4 className="text-sm font-medium mb-2">MuseTalk 唇形服务器</h4>
              <div className="grid grid-cols-2 gap-2">
                <div className="grid gap-1">
                  <Label htmlFor="musetalk_host" className="text-xs">主机地址</Label>
                  <Input
                    id="musetalk_host"
                    value={localConfig.musetalk_host}
                    onChange={(e) => setLocalConfig({ ...localConfig, musetalk_host: e.target.value })}
                    placeholder="10.82.1.239"
                  />
                </div>
                <div className="grid gap-1">
                  <Label htmlFor="musetalk_port" className="text-xs">端口</Label>
                  <Input
                    id="musetalk_port"
                    value={localConfig.musetalk_port}
                    onChange={(e) => setLocalConfig({ ...localConfig, musetalk_port: e.target.value })}
                    placeholder="6597"
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="grid gap-2">
            <h3 className="text-lg font-semibold">模型设置</h3>

            <div className="grid gap-2">
              <Label htmlFor="avatar_id">MuseTalk Avatar ID</Label>
              <Input
                id="avatar_id"
                value={localConfig.avatar_id}
                onChange={(e) => setLocalConfig({ ...localConfig, avatar_id: e.target.value })}
                placeholder="sushi_musetalk"
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="face">人脸视频/图像路径</Label>
              <Input
                id="face"
                value={localConfig.face}
                onChange={(e) => setLocalConfig({ ...localConfig, face: e.target.value })}
                placeholder="/path/to/face.mp4"
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="audio">音频文件路径</Label>
              <Input
                id="audio"
                value={localConfig.audio}
                onChange={(e) => setLocalConfig({ ...localConfig, audio: e.target.value })}
                placeholder="/path/to/audio.wav"
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="outfile">输出文件路径</Label>
              <Input
                id="outfile"
                value={localConfig.outfile}
                onChange={(e) => setLocalConfig({ ...localConfig, outfile: e.target.value })}
                placeholder="results/result_voice.mp4"
              />
            </div>

            <div className="flex items-center space-x-2 pt-2">
              <Checkbox
                id="static"
                checked={localConfig.static}
                onCheckedChange={(checked) => setLocalConfig({ ...localConfig, static: checked === true })}
              />
              <Label htmlFor="static">静态模式（仅使用第一帧）</Label>
            </div>

            <div className="grid gap-2">
              <Label htmlFor="fps">帧率 (FPS)</Label>
              <Input
                id="fps"
                type="number"
                value={localConfig.fps}
                onChange={(e) => setLocalConfig({ ...localConfig, fps: Number.parseFloat(e.target.value) || 25 })}
                placeholder="25"
              />
            </div>

            <div className="grid gap-2">
              <Label>填充 (上, 下, 左, 右)</Label>
              <div className="grid grid-cols-4 gap-2">
                {["上", "下", "左", "右"].map((label, index) => (
                  <div key={`pad-${index}`}>
                    <Label htmlFor={`pad-${index}`} className="text-xs">
                      {label}
                    </Label>
                    <Input
                      id={`pad-${index}`}
                      type="number"
                      value={localConfig.pads[index]}
                      onChange={(e) => updatePadsValue(index, e.target.value)}
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="grid gap-2">
              <Label htmlFor="face_det_batch_size">人脸检测批处理大小</Label>
              <Input
                id="face_det_batch_size"
                type="number"
                value={localConfig.face_det_batch_size}
                onChange={(e) =>
                  setLocalConfig({ ...localConfig, face_det_batch_size: Number.parseInt(e.target.value) || 4 })
                }
                placeholder="4"
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="musetalk_batch_size">MuseTalk 批处理大小</Label>
              <Input
                id="musetalk_batch_size"
                type="number"
                value={localConfig.musetalk_batch_size}
                onChange={(e) =>
                  setLocalConfig({ ...localConfig, musetalk_batch_size: Number.parseInt(e.target.value) || 8 })
                }
                placeholder="8"
              />
            </div>

            <div className="grid gap-2">
              <Label htmlFor="resize_factor">缩放因子</Label>
              <Input
                id="resize_factor"
                type="number"
                value={localConfig.resize_factor}
                onChange={(e) =>
                  setLocalConfig({ ...localConfig, resize_factor: Number.parseInt(e.target.value) || 1 })
                }
                placeholder="1"
              />
            </div>

            <div className="grid gap-2">
              <Label>裁剪 (上, 下, 左, 右)</Label>
              <div className="grid grid-cols-4 gap-2">
                {["上", "下", "左", "右"].map((label, index) => (
                  <div key={`crop-${index}`}>
                    <Label htmlFor={`crop-${index}`} className="text-xs">
                      {label}
                    </Label>
                    <Input
                      id={`crop-${index}`}
                      type="number"
                      value={localConfig.crop[index]}
                      onChange={(e) => updateCropValue(index, e.target.value)}
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="grid gap-2">
              <Label>边界框 (上, 下, 左, 右)</Label>
              <div className="grid grid-cols-4 gap-2">
                {["上", "下", "左", "右"].map((label, index) => (
                  <div key={`box-${index}`}>
                    <Label htmlFor={`box-${index}`} className="text-xs">
                      {label}
                    </Label>
                    <Input
                      id={`box-${index}`}
                      type="number"
                      value={localConfig.box[index]}
                      onChange={(e) => updateBoxValue(index, e.target.value)}
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="flex items-center space-x-2 pt-2">
              <Checkbox
                id="rotate"
                checked={localConfig.rotate}
                onCheckedChange={(checked) => setLocalConfig({ ...localConfig, rotate: checked === true })}
              />
              <Label htmlFor="rotate">旋转视频（90度）</Label>
            </div>

            <div className="flex items-center space-x-2 pt-2">
              <Checkbox
                id="nosmooth"
                checked={localConfig.nosmooth}
                onCheckedChange={(checked) => setLocalConfig({ ...localConfig, nosmooth: checked === true })}
              />
              <Label htmlFor="nosmooth">禁用平滑处理</Label>
            </div>
          </div>
        </div>

        <DialogFooter>
          <Button variant="outline" onClick={() => setOpen(false)}>
            取消
          </Button>
          <Button onClick={handleSave}>保存设置</Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
