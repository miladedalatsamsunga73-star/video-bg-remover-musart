import { useEffect, useRef, useState, useCallback } from 'react'
import { FilesetResolver, ImageSegmenter } from '@mediapipe/tasks-vision'
import { Upload, Scissors, Play, Pause, Download, Loader2, CheckCircle2, Volume2, VolumeX, MessageCircle } from 'lucide-react'

const MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite'
const WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'

type Status = { kind: 'idle' | 'loading' | 'ready' | 'error'; text: string }
type Quality = 'high' | 'medium' | 'low'
type Mode = 'auto' | 'custom'

const QUALITY: Record<Quality, { label: string; bitrate: number }> = {
  high: { label: 'عالی (12 Mbps)', bitrate: 12_000_000 },
  medium: { label: 'خوب (6 Mbps)', bitrate: 6_000_000 },
  low: { label: 'سبک (3 Mbps)', bitrate: 3_000_000 },
}

const KEYWORD_MAP: [RegExp, string][] = [
  [/شخص|انسان|مرد|زن|بچه|کودک|آدم/, 'person'],
  [/ماشین|خودرو|اتومبیل/, 'car'],
  [/سگ|پرنده|گربه/, 'animal'],
  [/درخت|گیاه/, 'plant'],
  [/ساختمان|خانه/, 'building'],
  [/زمینه|بک.?گراند|پس.?زمینه/, 'background'],
]

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const segmenterRef = useRef<ImageSegmenter | null>(null)
  const clipsegRef = useRef<any>(null)
  const rafRef = useRef<number>(0)
  const rvfcRef = useRef<number>(0)
  const useRvfcRef = useRef(false)
  const recorderRef = useRef<MediaRecorder | null>(null)
  const chunksRef = useRef<Blob[]>([])
  const audioCtxRef = useRef<AudioContext | null>(null)
  const sourceRef = useRef<MediaElementAudioSourceNode | null>(null)
  const gainRef = useRef<GainNode | null>(null)
  const destRef = useRef<MediaStreamAudioDestinationNode | null>(null)
  const audioReadyRef = useRef(false)
  const exportingRef = useRef(false)

  const [videoUrl, setVideoUrl] = useState<string | null>(null)
  const [duration, setDuration] = useState(0)
  const [removeBg, setRemoveBg] = useState(true)
  const [startTime, setStartTime] = useState(0)
  const [endTime, setEndTime] = useState(0)
  const [speed, setSpeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [volume, setVolume] = useState(1)
  const [quality, setQuality] = useState<Quality>('high')
  const [mode, setMode] = useState<Mode>('auto')
  const [aiTarget, setAiTarget] = useState('person')
  const [aiAction, setAiAction] = useState<'remove-bg' | 'remove-target'>('remove-bg')
  const [openaiKey, setOpenaiKey] = useState(() => localStorage.getItem('openai_key') || '')
  const [segStatus, setSegStatus] = useState<Status>({ kind: 'loading', text: 'در حال بارگذاری مدل حذف پس‌زمینه...' })
  const [clipStatus, setClipStatus] = useState<Status>({ kind: 'idle', text: 'مدل سفارشی بارگذاری نشده' })
  const [exporting, setExporting] = useState(false)
  const [exportUrl, setExportUrl] = useState<string | null>(null)
  const [exportProgress, setExportProgress] = useState(0)
  const [bgProgress, setBgProgress] = useState(0)
  const [projectProgress, setProjectProgress] = useState(0)
  const [msg, setMsg] = useState('')
  const [aiChat, setAiChat] = useState<{ role: 'user' | 'ai'; text: string }[]>([])
  const [aiInput, setAiInput] = useState('')

  useEffect(() => {
    let cancelled = false
    ;(async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_URL)
        const seg = await ImageSegmenter.createFromOptions(vision, {
          baseOptions: { modelAssetPath: MODEL_URL, delegate: 'GPU' },
          runningMode: 'VIDEO',
          outputCategoryMask: true,
          outputConfidenceMasks: false,
        })
        if (cancelled) { seg.close(); return }
        segmenterRef.current = seg
        setSegStatus({ kind: 'ready', text: 'مدل آماده است' })
      } catch {
        try {
          const vision = await FilesetResolver.forVisionTasks(WASM_URL)
          const seg = await ImageSegmenter.createFromOptions(vision, {
            baseOptions: { modelAssetPath: MODEL_URL, delegate: 'CPU' },
            runningMode: 'VIDEO',
            outputCategoryMask: true,
            outputConfidenceMasks: false,
          })
          if (cancelled) { seg.close(); return }
          segmenterRef.current = seg
          setSegStatus({ kind: 'ready', text: 'مدل آماده است (CPU)' })
        } catch (e2) {
          if (!cancelled) setSegStatus({ kind: 'error', text: 'خطا در بارگذاری مدل: ' + (e2 as Error).message })
        }
      }
    })()
    return () => { cancelled = true }
  }, [])

  useEffect(() => {
    if (mode !== 'custom') return
    if (clipsegRef.current) return
    let cancelled = false
    setClipStatus({ kind: 'loading', text: 'در حال بارگذاری مدل سفارشی (CLIPSeg)...' })
    ;(async () => {
      try {
        // @ts-ignore
        const mod: any = await import(/* @vite-ignore */ 'https://esm.sh/@huggingface/transformers@3')
        const seg = await mod.pipeline('image-segmentation', 'Xenova/clipseg-rd64')
        if (cancelled) return
        clipsegRef.current = seg
        setClipStatus({ kind: 'ready', text: 'مدل سفارشی آماده است' })
      } catch (e) {
        if (!cancelled) setClipStatus({ kind: 'error', text: 'خطا CLIPSeg: ' + (e as Error).message })
      }
    })()
    return () => { cancelled = true }
  }, [mode])

  const ensureAudio = useCallback(() => {
    const v = videoRef.current
    if (!v || audioReadyRef.current) return
    try {
      const Ctx = window.AudioContext || (window as any).webkitAudioContext
      const ctx = new Ctx()
      const source = ctx.createMediaElementSource(v)
      const gain = ctx.createGain()
      gain.gain.value = volume
      const dest = ctx.createMediaStreamDestination()
      source.connect(gain)
      gain.connect(dest)
      gain.connect(ctx.destination)
      audioCtxRef.current = ctx
      sourceRef.current = source
      gainRef.current = gain
      destRef.current = dest
      audioReadyRef.current = true
    } catch {
      // ignore
    }
  }, [volume])

  useEffect(() => {
    if (gainRef.current) gainRef.current.gain.value = volume
  }, [volume])

  useEffect(() => {
    if (openaiKey) localStorage.setItem('openai_key', openaiKey)
  }, [openaiKey])

  const onFile = (f: File) => {
    if (videoUrl) URL.revokeObjectURL(videoUrl)
    if (exportUrl) URL.revokeObjectURL(exportUrl)
    const url = URL.createObjectURL(f)
    setVideoUrl(url)
    setExportUrl(null)
    setMsg('')
    setExportProgress(0)
    setBgProgress(0)
  }

  const translatePrompt = useCallback(async (text: string) => {
    if (openaiKey) {
      try {
        const r = await fetch('https://api.openai.com/v1/chat/completions', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${openaiKey}` },
          body: JSON.stringify({
            model: 'gpt-4o-mini',
            messages: [
              { role: 'system', content: 'You convert a Persian instruction about video background removal into JSON: {"target": english noun of object to segment, "action": "remove-bg" (keep target remove background) or "remove-target" (remove target keep rest)}. Reply JSON only.' },
              { role: 'user', content: text },
            ],
            temperature: 0,
          }),
        })
        const j = await r.json()
        const content = j.choices?.[0]?.message?.content || ''
        const m = content.match(/\{[\s\S]*\}/)
        if (m) {
          const parsed = JSON.parse(m[0])
          if (parsed.target) setAiTarget(parsed.target)
          if (parsed.action) setAiAction(parsed.action)
          return
        }
      } catch {
        // fall through
      }
    }
    let target = 'person'
    for (const [re, en] of KEYWORD_MAP) {
      if (re.test(text)) { target = en; break }
    }
    if (/حذف.*(شخص|انسان|ماشین|سگ|گربه|درخت)/.test(text) && !/پس.?زمینه|بک.?گراند/.test(text)) {
      setAiAction('remove-target')
    } else {
      setAiAction('remove-bg')
    }
    if (/پس.?زمینه|بک.?گراند/.test(text)) {
      setAiTarget('person')
      setAiAction('remove-bg')
    } else {
      setAiTarget(target)
    }
  }, [openaiKey])

  const handleAiSend = async () => {
    if (!aiInput.trim()) return
    const txt = aiInput.trim()
    setAiChat(c => [...c, { role: 'user', text: txt }])
    setAiInput('')
    await translatePrompt(txt)
    setAiChat(c => [...c, { role: 'ai', text: `هدف: ${aiTarget} | عملیات: ${aiAction === 'remove-bg' ? 'حذف پس‌زمینه (نگه داشتن هدف)' : 'حذف هدف (نگه داشتن بقیه)'}` }])
  }

  const drawFrame = useCallback((doCustom: boolean) => {
    const v = videoRef.current
    const c = canvasRef.current
    if (!v || !c) return
    if (v.videoWidth === 0) return
    if (c.width !== v.videoWidth || c.height !== v.videoHeight) {
      c.width = v.videoWidth
      c.height = v.videoHeight
    }
    const ctx = c.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, c.width, c.height)

    if (!removeBg || (!segmenterRef.current && mode === 'auto')) {
      ctx.drawImage(v, 0, 0, c.width, c.height)
      return
    }

    if (mode === 'auto') {
      try {
        const res = segmenterRef.current!.segmentForVideo(v, performance.now())
        const mask = res.categoryMask
        if (mask) {
          const mw = mask.width
          const mh = mask.height
          const mData = mask.getAsUint8Array()
          const mc = document.createElement('canvas')
          mc.width = mw
          mc.height = mh
          const mctx = mc.getContext('2d')!
          const mImg = mctx.createImageData(mw, mh)
          for (let i = 0; i < mw * mh; i++) {
            const val = mData[i] > 0 ? 255 : 0
            mImg.data[i * 4] = val
            mImg.data[i * 4 + 1] = val
            mImg.data[i * 4 + 2] = val
            mImg.data[i * 4 + 3] = 255
          }
          mctx.putImageData(mImg, 0, 0)
          ctx.drawImage(v, 0, 0, c.width, c.height)
          ctx.save()
          ctx.filter = 'blur(1.5px)'
          ctx.globalCompositeOperation = 'destination-in'
          ctx.drawImage(mc, 0, 0, c.width, c.height)
          ctx.restore()
          ctx.globalCompositeOperation = 'source-over'
          mask.close()
        } else {
          ctx.drawImage(v, 0, 0, c.width, c.height)
        }
        res.close?.()
      } catch {
        ctx.drawImage(v, 0, 0, c.width, c.height)
      }
      return
    }

    if (!doCustom || !clipsegRef.current) {
      ctx.drawImage(v, 0, 0, c.width, c.height)
      return
    }
    ;(async () => {
      try {
        const tmp = document.createElement('canvas')
        tmp.width = v.videoWidth
        tmp.height = v.videoHeight
        const tctx = tmp.getContext('2d')!
        tctx.drawImage(v, 0, 0, tmp.width, tmp.height)
        const dataUrl = tmp.toDataURL('image/png')
        const seg = clipsegRef.current
        let result: any = null
        try {
          result = await seg(dataUrl, [aiTarget])
        } catch {
          result = await seg(dataUrl, { candidate_labels: [aiTarget] })
        }
        const item = Array.isArray(result) ? result[0] : result
        const maskRaw = item?.mask
        if (maskRaw) {
          ctx.drawImage(v, 0, 0, c.width, c.height)
          const mc = document.createElement('canvas')
          mc.width = c.width
          mc.height = c.height
          let maskCanvas: HTMLCanvasElement | null = null
          if (typeof maskRaw.toCanvas === 'function') {
            maskCanvas = maskRaw.toCanvas() as HTMLCanvasElement
          } else if (maskRaw.data) {
            const mw = maskRaw.width || 352
            const mh = maskRaw.height || 352
            const t = document.createElement('canvas')
            t.width = mw; t.height = mh
            const tc = t.getContext('2d')!
            const img = tc.createImageData(mw, mh)
            const d = maskRaw.data
            for (let i = 0; i < mw * mh; i++) {
              const val = (d[i] > 0.5 ? 255 : 0)
              img.data[i*4] = val; img.data[i*4+1] = val; img.data[i*4+2] = val; img.data[i*4+3] = 255
            }
            tc.putImageData(img, 0, 0)
            maskCanvas = t
          }
          if (maskCanvas) {
            ctx.save()
            ctx.filter = 'blur(1.5px)'
            ctx.globalCompositeOperation = aiAction === 'remove-bg' ? 'destination-in' : 'destination-out'
            ctx.drawImage(maskCanvas, 0, 0, c.width, c.height)
            ctx.restore()
            ctx.globalCompositeOperation = 'source-over'
          }
        } else {
          ctx.drawImage(v, 0, 0, c.width, c.height)
        }
      } catch {
        ctx.drawImage(v, 0, 0, c.width, c.height)
      }
    })()
  }, [removeBg, mode, aiTarget, aiAction])

  useEffect(() => {
    if (!videoUrl) return
    const v = videoRef.current
    if (!v) return
    useRvfcRef.current = 'requestVideoFrameCallback' in v
    let active = true
    const step = () => {
      if (!active) return
      drawFrame(false)
      if (useRvfcRef.current && v) {
        rvfcRef.current = v.requestVideoFrameCallback(step)
      } else {
        rafRef.current = requestAnimationFrame(step)
      }
    }
    step()
    return () => {
      active = false
      if (rvfcRef.current && v) try { v.cancelVideoFrameCallback(rvfcRef.current) } catch {}
      if (rafRef.current) cancelAnimationFrame(rafRef.current)
    }
  }, [videoUrl, drawFrame])

  const onLoadedMetadata = () => {
    const v = videoRef.current
    if (!v) return
    setDuration(v.duration)
    setStartTime(0)
    setEndTime(v.duration)
  }

  const togglePlay = () => {
    const v = videoRef.current
    if (!v) return
    ensureAudio()
    if (audioCtxRef.current?.state === 'suspended') audioCtxRef.current.resume()
    if (v.paused) { v.playbackRate = speed; v.play(); setPlaying(true) }
    else { v.pause(); setPlaying(false) }
  }

  useEffect(() => {
    if (videoRef.current) videoRef.current.playbackRate = speed
  }, [speed])

  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    const onTime = () => {
      if (v.currentTime < startTime) v.currentTime = startTime
      if (v.currentTime >= endTime && endTime > 0) {
        v.pause(); setPlaying(false); v.currentTime = startTime
      }
    }
    v.addEventListener('timeupdate', onTime)
    return () => v.removeEventListener('timeupdate', onTime)
  }, [startTime, endTime])

  useEffect(() => {
    if (!videoUrl) { setProjectProgress(0); return }
    if (segStatus.kind !== 'ready') { setProjectProgress(10); return }
    if (exporting) { setProjectProgress(Math.round(50 + exportProgress * 0.4)); return }
    if (exportUrl) { setProjectProgress(95); return }
    setProjectProgress(50)
  }, [videoUrl, segStatus.kind, exporting, exportProgress, exportUrl])

  const exportVideo = async () => {
    const v = videoRef.current
    const c = canvasRef.current
    if (!v || !c) return
    setExporting(true)
    exportingRef.current = true
    setExportProgress(0)
    setBgProgress(0)
    setExportUrl(null)
    chunksRef.current = []
    ensureAudio()
    if (audioCtxRef.current?.state === 'suspended') await audioCtxRef.current.resume()

    const mimeCandidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm']
    let mime = ''
    for (const m of mimeCandidates) {
      if (MediaRecorder.isTypeSupported(m)) { mime = m; break }
    }
    if (!mime) { setMsg('مرورگر از WebM پشتیبانی نمی‌کند'); setExporting(false); exportingRef.current = false; return }

    v.pause()
    v.currentTime = startTime
    v.playbackRate = speed
    await new Promise<void>(resolve => {
      const h = () => { v.removeEventListener('seeked', h); resolve() }
      v.addEventListener('seeked', h)
    })

    const q = QUALITY[quality]
    const canvasStream = c.captureStream(30)
    const stream = new MediaStream(canvasStream.getVideoTracks())
    if (destRef.current) {
      destRef.current.stream.getAudioTracks().forEach(t => stream.addTrack(t))
    }

    const recorder = new MediaRecorder(stream, { mimeType: mime, videoBitsPerSecond: q.bitrate })
    recorderRef.current = recorder
    recorder.ondataavailable = (e) => { if (e.data && e.data.size > 0) chunksRef.current.push(e.data) }
    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: 'video/webm' })
      const url = URL.createObjectURL(blob)
      setExportUrl(url)
      setExporting(false)
      exportingRef.current = false
      setBgProgress(100)
      setMsg('خروجی آماده است')
    }

    recorder.start(100)
    v.play()
    setPlaying(true)

    const total = (endTime - startTime) / speed
    const tick = setInterval(() => {
      const elapsed = (v.currentTime - startTime) / speed
      const p = Math.min(100, Math.max(0, (elapsed / total) * 100))
      setExportProgress(p)
      setBgProgress(p)
      drawFrame(true)
    }, 100)

    const onTime = () => {
      if (v.currentTime >= endTime - 0.05) {
        v.pause()
        setPlaying(false)
        clearInterval(tick)
        setTimeout(() => recorder.stop(), 500)
        v.removeEventListener('timeupdate', onTime)
      }
    }
    v.addEventListener('timeupdate', onTime)
  }

  const downloadExport = () => {
    if (!exportUrl) return
    const a = document.createElement('a')
    a.href = exportUrl
    a.download = 'musart-video.webm'
    a.click()
    setProjectProgress(100)
  }

  const toggleMute = () => setVolume(v => (v === 0 ? 1 : 0))

  return (
    <div className="app">
      <header className="header">
        <h1>حذف پس‌زمینه ویدئو — خروجی WebM برای Musart</h1>
        <span className={`status ${segStatus.kind}`}>{segStatus.text}</span>
      </header>

      <div className="progress-row">
        <div className="progress-label">پیشرفت پروژه: {projectProgress}%</div>
        <div className="progress"><div className="bar" style={{ width: `${projectProgress}%` }} /></div>
      </div>

      <main className="main">
        <section className="controls">
          <div className="card">
            <h2>۱. بارگذاری ویدئو</h2>
            <label className="upload">
              <Upload size={18} /> انتخاب فایل (MP4/MOV)
              <input type="file" accept="video/mp4,video/quicktime,video/*" onChange={(e) => e.target.files?.[0] && onFile(e.target.files[0])} />
            </label>
            {videoUrl && <div className="info">مدت: {duration.toFixed(2)}s</div>}
          </div>

          <div className="card">
            <h2>۲. حذف پس‌زمینه (هوشمند / سفارشی)</h2>
            <label className="toggle">
              <input type="checkbox" checked={removeBg} onChange={(e) => setRemoveBg(e.target.checked)} />
              <span>حذف پس‌زمینه</span>
            </label>
            <div className="field">
              <label>حالت</label>
              <select value={mode} onChange={(e) => setMode(e.target.value as Mode)} className="select">
                <option value="auto">خودکار هوشمند (شخص)</option>
                <option value="custom">سفارشی با AI (توضیح فارسی)</option>
              </select>
            </div>
            {mode === 'custom' && (
              <>
                <div className={`status ${clipStatus.kind}`} style={{ marginBottom: 8 }}>{clipStatus.text}</div>
                <div className="field">
                  <label>هدف (انگلیسی)</label>
                  <input type="text" value={aiTarget} onChange={(e) => setAiTarget(e.target.value)} placeholder="person, car, dog..." />
                </div>
                <div className="field">
                  <label>عملیات</label>
                  <select value={aiAction} onChange={(e) => setAiAction(e.target.value as any)} className="select">
                    <option value="remove-bg">حذف پس‌زمینه (نگه داشتن هدف)</option>
                    <option value="remove-target">حذف هدف (نگه داشتن بقیه)</option>
                  </select>
                </div>
                <div className="field">
                  <label>کلید OpenAI (اختیاری، برای ترجمه فارسی)</label>
                  <input type="password" value={openaiKey} onChange={(e) => setOpenaiKey(e.target.value)} placeholder="sk-..." />
                </div>
              </>
            )}
            {exporting && (
              <div className="info">حذف پس‌زمینه: {Math.round(bgProgress)}%</div>
            )}
          </div>

          <div className="card">
            <h2>۳. دستیار AI (فارسی)</h2>
            <div className="chat-box">
              {aiChat.map((m, i) => (
                <div key={i} className={`chat-msg ${m.role}`}>{m.text}</div>
              ))}
            </div>
            <div className="row">
              <input type="text" value={aiInput} onChange={(e) => setAiInput(e.target.value)} placeholder="مثلاً: پس‌زمینه را حذف کن و فقط شخص بماند" onKeyDown={(e) => e.key === 'Enter' && handleAiSend()} />
              <button onClick={handleAiSend} className="btn"><MessageCircle size={16} /> ارسال</button>
            </div>
          </div>

          <div className="card">
            <h2>۴. کنترل زمان و صدا</h2>
            <div className="field">
              <label>شروع (s)</label>
              <input type="number" step="0.1" min={0} max={duration} value={startTime} onChange={(e) => setStartTime(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>پایان (s)</label>
              <input type="number" step="0.1" min={0} max={duration} value={endTime} onChange={(e) => setEndTime(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>سرعت پخش: {speed.toFixed(2)}x</label>
              <input type="range" min={0.25} max={2} step={0.25} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} />
            </div>
            <div className="field">
              <label>حجم صدا: {Math.round(volume * 100)}%</label>
              <div className="row">
                <button onClick={toggleMute} className="btn icon">{volume === 0 ? <VolumeX size={16} /> : <Volume2 size={16} />}</button>
                <input type="range" min={0} max={1} step={0.05} value={volume} onChange={(e) => setVolume(Number(e.target.value))} />
              </div>
            </div>
            <div className="row">
              <button onClick={togglePlay} className="btn">
                {playing ? <Pause size={16} /> : <Play size={16} />} {playing ? 'توقف' : 'پخش پیش‌نمایش'}
              </button>
            </div>
          </div>

          <div className="card">
            <h2>۵. کیفیت خروجی</h2>
            <div className="field">
              <label>انتخاب کیفیت</label>
              <select value={quality} onChange={(e) => setQuality(e.target.value as Quality)} className="select">
                <option value="high">{QUALITY.high.label}</option>
                <option value="medium">{QUALITY.medium.label}</option>
                <option value="low">{QUALITY.low.label}</option>
              </select>
            </div>
          </div>

          <div className="card">
            <h2>۶. خروجی و دانلود</h2>
            <button onClick={exportVideo} disabled={exporting || !videoUrl || segStatus.kind !== 'ready'} className="btn primary">
              {exporting ? <Loader2 size={16} className="spin" /> : <Scissors size={16} />} {exporting ? 'در حال پردازش...' : 'ساخت WebM (VP9 + Alpha)'}
            </button>
            {exporting && (
              <div>
                <div className="info">پیشرفت خروجی: {Math.round(exportProgress)}%</div>
                <div className="progress"><div className="bar" style={{ width: `${exportProgress}%` }} /></div>
              </div>
            )}
            {exportUrl && (
              <div className="success">
                <CheckCircle2 size={16} /> خروجی آماده
                <button onClick={downloadExport} className="btn"><Download size={16} /> دانلود</button>
              </div>
            )}
            {msg && <div className="msg">{msg}</div>}
          </div>
        </section>

        <section className="preview">
          <div className="preview-box">
            <video ref={videoRef} src={videoUrl ?? undefined} onLoadedMetadata={onLoadedMetadata} playsInline crossOrigin="anonymous" style={{ display: 'none' }} />
            <canvas ref={canvasRef} />
            {!videoUrl && <div className="placeholder">ویدئویی انتخاب نشده</div>}
          </div>
          {mode === 'custom' && (
            <div className="info" style={{ marginTop: 8 }}>
              حالت سفارشی: پیش‌نمایش اصلی نمایش داده می‌شود؛ خروجی با AI پردازش می‌شود (ممکن است کند باشد).
            </div>
          )}
          {exportUrl && (
            <div className="export-preview">
              <h3>پیش‌نمایش خروجی</h3>
              <video src={exportUrl} controls playsInline />
            </div>
          )}
        </section>
      </main>
    </div>
  )
}
