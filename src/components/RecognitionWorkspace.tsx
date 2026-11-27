import {useCallback, useEffect, useRef, useState} from 'react';
import {
  AlertTriangle,
  Check,
  Copy,
  Eraser,
  FileImage,
  History,
  Loader2,
  Moon,
  Pen,
  RotateCcw,
  Scan,
  Sun,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import type {DigitPrediction, HistoryEntry, PredictionResponse} from '../types/prediction';

interface RecognitionWorkspaceProps {
  isDark: boolean;
  onToggleTheme: () => void;
  sampleDigits: Record<string, number[]>;
}

const CANVAS_SIZE = 280;
const MAX_UPLOAD_DIM = 720;

export default function RecognitionWorkspace({
  isDark,
  onToggleTheme,
  sampleDigits,
}: RecognitionWorkspaceProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const isDrawingRef = useRef(false);
  const lastPointRef = useRef<{x: number; y: number} | null>(null);

  const [inputMode, setInputMode] = useState<'draw' | 'upload'>('draw');
  const [tool, setTool] = useState<'draw' | 'erase'>('draw');
  const [brushSize, setBrushSize] = useState<number>(18);
  const [hasInk, setHasInk] = useState(false);

  // Image upload state
  const [uploadedPngUrl, setUploadedPngUrl] = useState<string | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string>('');
  const [uploadedDims, setUploadedDims] = useState<{width: number; height: number} | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [uploadDetectMode, setUploadDetectMode] = useState<'multi' | 'single'>('multi');
  const [uploadSensitivity, setUploadSensitivity] = useState<'standard' | 'high'>('standard');
  const [uploadPolarity, setUploadPolarity] = useState<'auto' | 'light-bg' | 'dark-bg'>('auto');

  // Prediction state
  const [isPredicting, setIsPredicting] = useState(false);
  const [result, setResult] = useState<PredictionResponse | null>(null);
  const [selectedDigitIndex, setSelectedDigitIndex] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [activeSample, setActiveSample] = useState<number | null>(null);
  const [copiedNumber, setCopiedNumber] = useState(false);

  const initBlankCanvas = useCallback((darkTheme: boolean) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.fillStyle = darkTheme ? '#0B1120' : '#FFFFFF';
    ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  }, []);

  useEffect(() => {
    initBlankCanvas(isDark);
  }, []);

  // Preserve drawing when toggling Light/Dark mode
  const prevDarkRef = useRef(isDark);
  useEffect(() => {
    if (prevDarkRef.current === isDark) return;
    prevDarkRef.current = isDark;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE);
    const data = imgData.data;
    const bgTarget = isDark ? [11, 17, 32] : [255, 255, 255];
    const inkTarget = isDark ? [248, 250, 252] : [15, 23, 42];

    for (let i = 0; i < data.length; i += 4) {
      const lum = (0.299 * data[i] + 0.587 * data[i + 1] + 0.114 * data[i + 2]) / 255;
      const inkWeight = isDark ? Math.max(0, Math.min(1, 1 - lum)) : Math.max(0, Math.min(1, lum));
      data[i] = Math.round(bgTarget[0] + (inkTarget[0] - bgTarget[0]) * inkWeight);
      data[i + 1] = Math.round(bgTarget[1] + (inkTarget[1] - bgTarget[1]) * inkWeight);
      data[i + 2] = Math.round(bgTarget[2] + (inkTarget[2] - bgTarget[2]) * inkWeight);
      data[i + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [isDark]);

  // Determine active digit inspection view (single or selected digit from multi-digit image)
  const activeDigitDetail: DigitPrediction | null =
    result?.digits && result.digits.length > 0
      ? result.digits[Math.min(selectedDigitIndex, result.digits.length - 1)]
      : null;

  const activePreviewPixels =
    activeDigitDetail?.processed_preview ?? result?.processed_preview;

  const activeProbabilities =
    activeDigitDetail?.probabilities ?? result?.probabilities ?? new Array(10).fill(0);

  const activeInspectedDigit =
    activeDigitDetail?.digit ?? result?.predicted_digit;

  // Render 28x28 normalized tensor onto mini inspection canvas
  useEffect(() => {
    const preview = previewCanvasRef.current;
    if (!preview) return;
    const ctx = preview.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = isDark ? '#0B1120' : '#FFFFFF';
    ctx.fillRect(0, 0, 28, 28);

    if (!activePreviewPixels || activePreviewPixels.length !== 784) return;

    const imgData = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const intensity = Math.max(0, Math.min(1, activePreviewPixels[i]));
      const idx = i * 4;
      if (isDark) {
        imgData.data[idx] = Math.round(11 + intensity * (59 - 11));
        imgData.data[idx + 1] = Math.round(17 + intensity * (130 - 17));
        imgData.data[idx + 2] = Math.round(32 + intensity * (246 - 32));
      } else {
        imgData.data[idx] = Math.round(255 - intensity * (255 - 15));
        imgData.data[idx + 1] = Math.round(255 - intensity * (255 - 23));
        imgData.data[idx + 2] = Math.round(255 - intensity * (255 - 42));
      }
      imgData.data[idx + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [activePreviewPixels, isDark]);

  const getCanvasPoint = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return {x: 0, y: 0};
    const rect = canvas.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * CANVAS_SIZE,
      y: ((e.clientY - rect.top) / rect.height) * CANVAS_SIZE,
    };
  };

  const drawSegment = (from: {x: number; y: number}, to: {x: number; y: number}) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const strokeColor =
      tool === 'erase'
        ? isDark
          ? '#0B1120'
          : '#FFFFFF'
        : isDark
          ? '#F8FAFC'
          : '#0F172A';

    ctx.strokeStyle = strokeColor;
    ctx.fillStyle = strokeColor;
    ctx.lineWidth = tool === 'erase' ? brushSize * 1.4 : brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    ctx.beginPath();
    ctx.moveTo(from.x, from.y);
    ctx.lineTo(to.x, to.y);
    ctx.stroke();

    ctx.beginPath();
    ctx.arc(to.x, to.y, (tool === 'erase' ? brushSize * 1.4 : brushSize) / 2, 0, Math.PI * 2);
    ctx.fill();
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    isDrawingRef.current = true;
    setActiveSample(null);
    const pt = getCanvasPoint(e);
    lastPointRef.current = pt;
    drawSegment(pt, pt);
    if (tool === 'draw') {
      setHasInk(true);
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!isDrawingRef.current || !lastPointRef.current) return;
    const pt = getCanvasPoint(e);
    drawSegment(lastPointRef.current, pt);
    lastPointRef.current = pt;
    if (tool === 'draw') {
      setHasInk(true);
    }
  };

  const handlePointerUp = () => {
    isDrawingRef.current = false;
    lastPointRef.current = null;
  };

  const handleClearCanvas = () => {
    initBlankCanvas(isDark);
    setHasInk(false);
    setActiveSample(null);
    setErrorMsg(null);
  };

  const handleClearUpload = () => {
    setUploadedPngUrl(null);
    setUploadedFileName('');
    setUploadedDims(null);
    setErrorMsg(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleResetAll = () => {
    initBlankCanvas(isDark);
    setHasInk(false);
    setActiveSample(null);
    handleClearUpload();
    setResult(null);
    setSelectedDigitIndex(0);
    setErrorMsg(null);
    setTool('draw');
    setUploadDetectMode('multi');
    setUploadSensitivity('standard');
    setUploadPolarity('auto');
  };

  const predictImage = async (
    imageDataUrl: string,
    mode: 'single' | 'multi',
    source: 'canvas' | 'upload' = mode === 'multi' ? 'upload' : 'canvas',
    opts?: {
      sensitivity?: 'standard' | 'high';
      invert?: 'auto' | 'light-bg' | 'dark-bg';
    }
  ) => {
    setIsPredicting(true);
    setErrorMsg(null);
    setSelectedDigitIndex(0);

    try {
      const response = await fetch('/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          image: imageDataUrl,
          mode,
          sensitivity: opts?.sensitivity ?? uploadSensitivity,
          invert: opts?.invert ?? uploadPolarity,
        }),
      });

      const data = (await response.json()) as PredictionResponse;
      if (!response.ok) {
        setErrorMsg(data.error || 'Prediction service encountered an error.');
        return;
      }

      setResult(data);

      if (data.detected && typeof data.confidence === 'number') {
        const label =
          data.recognized_number ||
          (typeof data.predicted_digit === 'number' ? String(data.predicted_digit) : '?');
        const entry: HistoryEntry = {
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
          label,
          digit: data.predicted_digit ?? Number(label[0] ?? 0),
          confidence: data.confidence,
          probabilities: data.probabilities,
          previewPixels: data.processed_preview ?? [],
          digits: data.digits,
          imageDimensions: data.image_dimensions,
          thumbnailUrl: imageDataUrl,
          timestamp: new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
          }),
          inferenceMs: data.inference_ms ?? 0,
          source,
        };
        setHistory((prev) => [entry, ...prev].slice(0, 8));
      }
    } catch {
      setErrorMsg('Unable to reach the CNN prediction endpoint. Please verify the server is running.');
    } finally {
      setIsPredicting(false);
    }
  };

  const runCanvasPrediction = async () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    await predictImage(canvas.toDataURL('image/png'), 'single', 'canvas');
  };

  const runUploadPrediction = async (override?: {
    url?: string;
    mode?: 'multi' | 'single';
    sensitivity?: 'standard' | 'high';
    invert?: 'auto' | 'light-bg' | 'dark-bg';
  }) => {
    const targetUrl = override?.url ?? uploadedPngUrl;
    if (!targetUrl) return;
    const mode = override?.mode ?? uploadDetectMode;
    await predictImage(targetUrl, mode, 'upload', {
      sensitivity: override?.sensitivity ?? uploadSensitivity,
      invert: override?.invert ?? uploadPolarity,
    });
  };

  const processUploadedFile = useCallback(
    async (file: File) => {
      if (!file.type.startsWith('image/')) {
        setErrorMsg('Unsupported file type. Please upload an image file (PNG, JPG, WEBP, BMP, or SVG).');
        return;
      }

      setErrorMsg(null);
      setInputMode('upload');

      try {
        const objectUrl = URL.createObjectURL(file);
        const img = new Image();
        await new Promise<void>((resolve, reject) => {
          img.onload = () => resolve();
          img.onerror = () => reject(new Error('Could not decode image file.'));
          img.src = objectUrl;
        });

        const origW = img.naturalWidth || img.width;
        const origH = img.naturalHeight || img.height;
        if (origW < 4 || origH < 4) {
          URL.revokeObjectURL(objectUrl);
          setErrorMsg('Image dimensions are too small to recognize digits.');
          return;
        }

        // Normalize image onto offscreen canvas as PNG (preserving aspect ratio, capped at MAX_UPLOAD_DIM)
        const scale = Math.min(1, MAX_UPLOAD_DIM / Math.max(origW, origH));
        const targetW = Math.max(16, Math.round(origW * scale));
        const targetH = Math.max(16, Math.round(origH * scale));

        const offscreen = document.createElement('canvas');
        offscreen.width = targetW;
        offscreen.height = targetH;
        const ctx = offscreen.getContext('2d');
        if (!ctx) {
          URL.revokeObjectURL(objectUrl);
          throw new Error('Canvas 2D context unavailable.');
        }

        // Composite transparent images (like SVGs or transparent PNGs) over crisp white paper
        ctx.fillStyle = '#FFFFFF';
        ctx.fillRect(0, 0, targetW, targetH);
        ctx.drawImage(img, 0, 0, targetW, targetH);
        URL.revokeObjectURL(objectUrl);

        const pngDataUrl = offscreen.toDataURL('image/png');
        setUploadedPngUrl(pngDataUrl);
        setUploadedFileName(file.name);
        setUploadedDims({width: targetW, height: targetH});

        await predictImage(pngDataUrl, uploadDetectMode, 'upload', {
          sensitivity: uploadSensitivity,
          invert: uploadPolarity,
        });
      } catch (err) {
        setErrorMsg(err instanceof Error ? err.message : 'Unable to read the selected image file.');
      }
    },
    [uploadDetectMode, uploadSensitivity, uploadPolarity]
  );

  // Support pasting an image from clipboard while Upload mode is active
  useEffect(() => {
    const onPaste = (e: ClipboardEvent) => {
      if (inputMode !== 'upload') return;
      const items = e.clipboardData?.items;
      if (!items) return;
      for (let i = 0; i < items.length; i++) {
        if (items[i].type.startsWith('image/')) {
          const blob = items[i].getAsFile();
          if (blob) {
            e.preventDefault();
            void processUploadedFile(blob);
            break;
          }
        }
      }
    };
    window.addEventListener('paste', onPaste);
    return () => window.removeEventListener('paste', onPaste);
  }, [inputMode, processUploadedFile]);

  const handleLoadSampleDigit = async (digit: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    setInputMode('draw');
    setTool('draw');
    setActiveSample(digit);
    setErrorMsg(null);
    initBlankCanvas(isDark);

    const sample = sampleDigits[String(digit)];
    if (sample && sample.length === 784) {
      const offscreen = document.createElement('canvas');
      offscreen.width = 28;
      offscreen.height = 28;
      const offCtx = offscreen.getContext('2d');
      if (offCtx) {
        const imgData = offCtx.createImageData(28, 28);
        for (let i = 0; i < 784; i++) {
          const val = Math.max(0, Math.min(1, sample[i]));
          const idx = i * 4;
          if (isDark) {
            imgData.data[idx] = Math.round(11 + val * (248 - 11));
            imgData.data[idx + 1] = Math.round(17 + val * (250 - 17));
            imgData.data[idx + 2] = Math.round(32 + val * (252 - 32));
          } else {
            imgData.data[idx] = Math.round(255 - val * (255 - 15));
            imgData.data[idx + 1] = Math.round(255 - val * (255 - 23));
            imgData.data[idx + 2] = Math.round(255 - val * (255 - 42));
          }
          imgData.data[idx + 3] = 255;
        }
        offCtx.putImageData(imgData, 0, 0);

        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(offscreen, 14, 14, CANVAS_SIZE - 28, CANVAS_SIZE - 28);
        ctx.restore();
      }
    } else {
      ctx.fillStyle = isDark ? '#F8FAFC' : '#0F172A';
      ctx.font = 'bold 200px "Plus Jakarta Sans", sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(String(digit), CANVAS_SIZE / 2, CANVAS_SIZE / 2 + 8);
    }

    setHasInk(true);
    await predictImage(canvas.toDataURL('image/png'), 'single');
  };

  // Build synthetic multi-digit image from MNIST test samples to demonstrate file upload recognition
  const handleLoadSampleMultiImage = async (digitsStr: string) => {
    const tileW = 96;
    const padX = 24;
    const width = digitsStr.length * tileW + padX * 2;
    const height = 148;

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, width, height);

    for (let idx = 0; idx < digitsStr.length; idx++) {
      const ch = digitsStr[idx];
      const sample = sampleDigits[ch];
      const xPos = padX + idx * tileW + 8;
      const yPos = 24;

      if (sample && sample.length === 784) {
        const off = document.createElement('canvas');
        off.width = 28;
        off.height = 28;
        const offCtx = off.getContext('2d');
        if (offCtx) {
          const imgData = offCtx.createImageData(28, 28);
          for (let i = 0; i < 784; i++) {
            const val = Math.max(0, Math.min(1, sample[i]));
            const p = i * 4;
            imgData.data[p] = Math.round(255 - val * 240);
            imgData.data[p + 1] = Math.round(255 - val * 232);
            imgData.data[p + 2] = Math.round(255 - val * 213);
            imgData.data[p + 3] = 255;
          }
          offCtx.putImageData(imgData, 0, 0);
          ctx.imageSmoothingEnabled = true;
          ctx.imageSmoothingQuality = 'high';
          ctx.drawImage(off, xPos, yPos, 84, 100);
        }
      } else {
        ctx.fillStyle = '#0F172A';
        ctx.font = 'bold 88px "Plus Jakarta Sans", sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(ch, xPos + 42, height / 2);
      }
    }

    const pngUrl = canvas.toDataURL('image/png');
    setUploadedPngUrl(pngUrl);
    setUploadedFileName(`sample_${digitsStr}.png`);
    setUploadedDims({width, height});
    await predictImage(pngUrl, 'multi');
  };

  const handleSelectHistory = (entry: HistoryEntry) => {
    setSelectedDigitIndex(0);
    setResult({
      detected: true,
      predicted_digit: entry.digit,
      recognized_number: entry.label,
      confidence: entry.confidence,
      probabilities: entry.probabilities,
      processed_preview: entry.previewPixels,
      digits: entry.digits,
      image_dimensions: entry.imageDimensions,
      inference_ms: entry.inferenceMs,
    });
    if (entry.source === 'upload') {
      setInputMode('upload');
      setUploadedPngUrl(entry.thumbnailUrl);
      setUploadedFileName(`history_${entry.label}.png`);
      setUploadedDims(entry.imageDimensions ?? null);
    }
  };

  const handleCopyRecognizedNumber = async () => {
    const val =
      result?.recognized_number ??
      (typeof result?.predicted_digit === 'number' ? String(result.predicted_digit) : '');
    if (!val) return;
    try {
      await navigator.clipboard.writeText(val);
      setCopiedNumber(true);
      setTimeout(() => setCopiedNumber(false), 1500);
    } catch {
      setCopiedNumber(false);
    }
  };

  const recognizedDisplay =
    result?.recognized_number ??
    (typeof result?.predicted_digit === 'number' ? String(result.predicted_digit) : '');
  const detectedDigitsList = result?.digits ?? [];
  const isMultiDigitResult = detectedDigitsList.length > 1;

  return (
    <section
      id="recognition"
      className="py-16 lg:py-24 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        {/* Section Header + Toolbar */}
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-6 pb-8 border-b border-slate-200 dark:border-slate-800">
          <div className="max-w-2xl">
            <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-white text-balance">
              Interactive Digit Recognition
            </h2>
            <p className="mt-2.5 text-base text-slate-600 dark:text-slate-300">
              Draw a digit on the canvas or upload an image file containing single or multi-digit numbers to run CNN inference.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={onToggleTheme}
              aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              {isDark ? (
                <>
                  <Sun className="w-3.5 h-3.5 text-amber-500" />
                  <span>Light Canvas</span>
                </>
              ) : (
                <>
                  <Moon className="w-3.5 h-3.5 text-purple-600" />
                  <span>Dark Canvas</span>
                </>
              )}
            </button>

            <button
              type="button"
              onClick={handleResetAll}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Reset Workspace</span>
            </button>
          </div>
        </div>

        {/* Main 2-column Asymmetric Workspace */}
        <div className="mt-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Draw Canvas OR Upload Image File */}
          <div className="lg:col-span-5 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-5 sm:p-6 shadow-sm">
            {/* Input Mode Tabs: Draw Digit vs Upload Image */}
            <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-xl mb-5">
              <button
                type="button"
                onClick={() => {
                  setInputMode('draw');
                  setErrorMsg(null);
                }}
                className={`inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold rounded-lg transition-all cursor-pointer whitespace-nowrap ${
                  inputMode === 'draw'
                    ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Pen className="w-3.5 h-3.5" />
                <span>Draw Digit</span>
              </button>
              <button
                type="button"
                onClick={() => {
                  setInputMode('upload');
                  setErrorMsg(null);
                }}
                className={`inline-flex items-center justify-center gap-2 px-3 py-2 text-xs font-semibold rounded-lg transition-all cursor-pointer whitespace-nowrap ${
                  inputMode === 'upload'
                    ? 'bg-white dark:bg-slate-900 text-purple-600 dark:text-purple-400 shadow-sm'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                }`}
              >
                <Upload className="w-3.5 h-3.5" />
                <span>Upload Image</span>
              </button>
            </div>

            {inputMode === 'draw' ? (
              <>
                {/* Tool Switch & Clear */}
                <div className="flex flex-wrap items-center justify-between gap-4 pb-5 border-b border-slate-100 dark:border-slate-800">
                  <div className="inline-flex items-center gap-1 p-1 bg-slate-100 dark:bg-slate-800 rounded-lg">
                    <button
                      type="button"
                      onClick={() => setTool('draw')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        tool === 'draw'
                          ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                          : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                      }`}
                    >
                      <Pen className="w-3.5 h-3.5" />
                      <span>Draw</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setTool('erase')}
                      className={`inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        tool === 'erase'
                          ? 'bg-white dark:bg-slate-900 text-purple-600 dark:text-purple-400 shadow-sm'
                          : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white'
                      }`}
                    >
                      <Eraser className="w-3.5 h-3.5" />
                      <span>Eraser</span>
                    </button>
                  </div>

                  <button
                    type="button"
                    onClick={handleClearCanvas}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-600 dark:text-slate-300 hover:text-rose-600 dark:hover:text-rose-400 rounded-lg border border-slate-200 dark:border-slate-700 hover:border-rose-300 dark:hover:border-rose-700 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    <span>Clear</span>
                  </button>
                </div>

                {/* Brush Size Control */}
                <div className="mt-4 flex items-center justify-between gap-4">
                  <label
                    htmlFor="brush-size-slider"
                    className="text-xs font-medium text-slate-600 dark:text-slate-300 whitespace-nowrap"
                  >
                    Brush Size
                  </label>
                  <input
                    id="brush-size-slider"
                    type="range"
                    min={10}
                    max={34}
                    step={2}
                    value={brushSize}
                    onChange={(e) => setBrushSize(Number(e.target.value))}
                    className="w-full accent-blue-600 cursor-pointer"
                  />
                  <span className="font-mono tabular-nums text-xs font-semibold text-slate-800 dark:text-slate-200 w-10 text-right">
                    {brushSize}px
                  </span>
                </div>

                {/* Drawing Canvas Container */}
                <div className="mt-5 relative flex flex-col items-center">
                  <div className="relative w-full max-w-[300px] aspect-square rounded-xl border-2 border-slate-200 dark:border-slate-700 overflow-hidden shadow-inner bg-white dark:bg-[#0B1120]">
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 flex items-center justify-center opacity-20 dark:opacity-15"
                    >
                      <div className="w-full h-px bg-slate-300 dark:bg-slate-600" />
                    </div>
                    <div
                      aria-hidden="true"
                      className="pointer-events-none absolute inset-0 flex items-center justify-center opacity-20 dark:opacity-15"
                    >
                      <div className="h-full w-px bg-slate-300 dark:bg-slate-600" />
                    </div>

                    <canvas
                      ref={canvasRef}
                      width={CANVAS_SIZE}
                      height={CANVAS_SIZE}
                      onPointerDown={handlePointerDown}
                      onPointerMove={handlePointerMove}
                      onPointerUp={handlePointerUp}
                      onPointerCancel={handlePointerUp}
                      aria-label="Handwritten digit drawing canvas"
                      className="w-full h-full touch-none cursor-crosshair block"
                    />
                  </div>

                  {!hasInk && (
                    <p className="mt-2.5 text-xs text-slate-500 dark:text-slate-400 text-center">
                      Draw a single digit centered inside the guide crosshairs.
                    </p>
                  )}
                </div>

                {/* Primary Predict Button */}
                <button
                  type="button"
                  onClick={runCanvasPrediction}
                  disabled={isPredicting}
                  className="mt-5 w-full inline-flex items-center justify-center gap-2 px-5 py-3 text-sm font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 disabled:opacity-60 rounded-xl shadow-sm transition-all duration-150 cursor-pointer"
                >
                  {isPredicting ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      <span>Analyzing 28×28 Tensor...</span>
                    </>
                  ) : (
                    <>
                      <Scan className="w-4 h-4" />
                      <span>Recognize Digit</span>
                    </>
                  )}
                </button>

                {/* Sample Digits (0-9) */}
                <div className="mt-6 pt-5 border-t border-slate-100 dark:border-slate-800">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                      Test with Sample Digits
                    </span>
                    <span className="text-xs text-slate-400 dark:text-slate-500 font-mono">
                      MNIST 0–9
                    </span>
                  </div>
                  <div className="grid grid-cols-5 gap-2">
                    {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map((digit) => (
                      <button
                        key={digit}
                        type="button"
                        onClick={() => handleLoadSampleDigit(digit)}
                        disabled={isPredicting}
                        className={`h-10 rounded-lg font-mono text-sm font-semibold border transition-all duration-150 cursor-pointer ${
                          activeSample === digit
                            ? 'bg-blue-600 text-white border-blue-600 shadow-sm'
                            : 'bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 border-slate-200 dark:border-slate-700 hover:border-blue-400 dark:hover:border-blue-500 hover:text-blue-600 dark:hover:text-blue-400'
                        }`}
                      >
                        {digit}
                      </button>
                    ))}
                  </div>
                </div>
              </>
            ) : (
              <>
                {/* Hidden File Input */}
                <input
                  ref={fileInputRef}
                  type="file"
                  accept="image/*"
                  aria-label="Upload image file containing numbers"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      void processUploadedFile(file);
                    }
                  }}
                  className="hidden"
                />

                {!uploadedPngUrl ? (
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragging(true);
                    }}
                    onDragLeave={() => setIsDragging(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragging(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) {
                        void processUploadedFile(file);
                      }
                    }}
                    onClick={() => fileInputRef.current?.click()}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        fileInputRef.current?.click();
                      }
                    }}
                    className={`rounded-xl border-2 border-dashed p-8 text-center transition-colors cursor-pointer ${
                      isDragging
                        ? 'border-blue-500 bg-blue-50/70 dark:bg-blue-950/30'
                        : 'border-slate-300 dark:border-slate-700 hover:border-blue-400 dark:hover:border-blue-500 bg-slate-50/70 dark:bg-slate-800/40'
                    }`}
                  >
                    <div className="mx-auto w-12 h-12 rounded-xl bg-gradient-to-br from-blue-500/10 to-purple-500/10 border border-blue-500/20 flex items-center justify-center text-blue-600 dark:text-blue-400">
                      <FileImage className="w-6 h-6" />
                    </div>
                    <p className="mt-4 text-sm font-semibold text-slate-900 dark:text-white">
                      Drop an image here or click to browse
                    </p>
                    <p className="mt-1.5 text-xs text-slate-500 dark:text-slate-400 leading-relaxed">
                      Supports PNG, JPG, WEBP, BMP, or SVG containing single or multi-digit numbers. You can also paste from clipboard (Ctrl+V).
                    </p>
                    <span className="mt-4 inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-600 rounded-lg">
                      <Upload className="w-3.5 h-3.5" />
                      <span>Select Image File</span>
                    </span>
                  </div>
                ) : (
                  <div>
                    <div className="flex items-center justify-between gap-3 pb-3 border-b border-slate-100 dark:border-slate-800">
                      <div className="min-w-0">
                        <p className="text-xs font-semibold text-slate-900 dark:text-white truncate">
                          {uploadedFileName}
                        </p>
                        {uploadedDims && (
                          <p className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                            {uploadedDims.width} × {uploadedDims.height} px
                          </p>
                        )}
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <button
                          type="button"
                          onClick={() => fileInputRef.current?.click()}
                          className="px-2.5 py-1.5 text-xs font-medium text-slate-700 dark:text-slate-200 border border-slate-200 dark:border-slate-700 rounded-lg hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors cursor-pointer"
                        >
                          Replace
                        </button>
                        <button
                          type="button"
                          onClick={handleClearUpload}
                          aria-label="Remove uploaded image"
                          className="p-1.5 text-slate-500 hover:text-rose-600 dark:text-slate-400 dark:hover:text-rose-400 border border-slate-200 dark:border-slate-700 rounded-lg transition-colors cursor-pointer"
                        >
                          <X className="w-4 h-4" />
                        </button>
                      </div>
                    </div>

                    {/* Preview image with detected bounding box overlays */}
                    <div className="mt-4 relative rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-100 dark:bg-slate-950 overflow-hidden flex items-center justify-center">
                      <div className="relative inline-block max-w-full">
                        <img
                          src={uploadedPngUrl}
                          alt="Uploaded image for digit recognition"
                          className="max-h-[280px] w-auto block object-contain"
                        />

                        {result?.detected &&
                          result.image_dimensions &&
                          detectedDigitsList.map((d) => {
                            const leftPct = (d.bbox.x / result.image_dimensions!.width) * 100;
                            const topPct = (d.bbox.y / result.image_dimensions!.height) * 100;
                            const widthPct = (d.bbox.width / result.image_dimensions!.width) * 100;
                            const heightPct = (d.bbox.height / result.image_dimensions!.height) * 100;
                            const isSelected = d.index === selectedDigitIndex;

                            return (
                              <button
                                key={d.index}
                                type="button"
                                onClick={() => setSelectedDigitIndex(d.index)}
                                title={`Digit ${d.digit} (${d.confidence.toFixed(1)}%)`}
                                style={{
                                  left: `${leftPct}%`,
                                  top: `${topPct}%`,
                                  width: `${widthPct}%`,
                                  height: `${heightPct}%`,
                                }}
                                className={`absolute border-2 rounded-sm transition-colors cursor-pointer ${
                                  isSelected
                                    ? 'border-blue-600 bg-blue-500/15 z-10'
                                    : 'border-purple-500/80 hover:border-blue-500 bg-purple-500/5'
                                }`}
                              >
                                <span
                                  className={`absolute -top-5 left-0 px-1 rounded text-[10px] font-mono font-bold leading-4 text-white whitespace-nowrap ${
                                    isSelected ? 'bg-blue-600' : 'bg-purple-600'
                                  }`}
                                >
                                  {d.digit}
                                </span>
                              </button>
                            );
                          })}
                      </div>
                    </div>

                    {/* Fine-Tuning Controls for Real Photos & Tricky Images */}
                    <div className="mt-4 grid grid-cols-1 sm:grid-cols-3 gap-2.5 text-xs">
                      <div>
                        <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
                          Layout
                        </span>
                        <div className="grid grid-cols-2 gap-1 p-0.5 bg-slate-100 dark:bg-slate-800 rounded-lg">
                          <button
                            type="button"
                            onClick={() => {
                              setUploadDetectMode('multi');
                              void runUploadPrediction({mode: 'multi'});
                            }}
                            className={`py-1 px-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                              uploadDetectMode === 'multi'
                                ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                                : 'text-slate-600 dark:text-slate-300'
                            }`}
                          >
                            Multi
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setUploadDetectMode('single');
                              void runUploadPrediction({mode: 'single'});
                            }}
                            className={`py-1 px-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                              uploadDetectMode === 'single'
                                ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                                : 'text-slate-600 dark:text-slate-300'
                            }`}
                          >
                            Single
                          </button>
                        </div>
                      </div>

                      <div>
                        <span className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1">
                          Contrast
                        </span>
                        <div className="grid grid-cols-2 gap-1 p-0.5 bg-slate-100 dark:bg-slate-800 rounded-lg">
                          <button
                            type="button"
                            onClick={() => {
                              setUploadSensitivity('standard');
                              void runUploadPrediction({sensitivity: 'standard'});
                            }}
                            className={`py-1 px-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                              uploadSensitivity === 'standard'
                                ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                                : 'text-slate-600 dark:text-slate-300'
                            }`}
                          >
                            Normal
                          </button>
                          <button
                            type="button"
                            onClick={() => {
                              setUploadSensitivity('high');
                              void runUploadPrediction({sensitivity: 'high'});
                            }}
                            className={`py-1 px-1.5 rounded-md font-medium transition-colors cursor-pointer ${
                              uploadSensitivity === 'high'
                                ? 'bg-white dark:bg-slate-900 text-blue-600 dark:text-blue-400 shadow-sm'
                                : 'text-slate-600 dark:text-slate-300'
                            }`}
                          >
                            High
                          </button>
                        </div>
                      </div>

                      <div>
                        <label
                          htmlFor="upload-polarity-select"
                          className="block text-[11px] font-medium text-slate-500 dark:text-slate-400 mb-1"
                        >
                          Ink Polarity
                        </label>
                        <select
                          id="upload-polarity-select"
                          value={uploadPolarity}
                          onChange={(e) => {
                            const next = e.target.value as 'auto' | 'light-bg' | 'dark-bg';
                            setUploadPolarity(next);
                            void runUploadPrediction({invert: next});
                          }}
                          className="w-full h-[30px] px-2 rounded-lg border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 text-xs font-medium cursor-pointer"
                        >
                          <option value="auto">Auto</option>
                          <option value="light-bg">Dark Ink</option>
                          <option value="dark-bg">Light Ink</option>
                        </select>
                      </div>
                    </div>

                    <button
                      type="button"
                      onClick={() => void runUploadPrediction()}
                      disabled={isPredicting}
                      className="mt-4 w-full inline-flex items-center justify-center gap-2 px-5 py-3 text-sm font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 disabled:opacity-60 rounded-xl shadow-sm transition-all duration-150 cursor-pointer"
                    >
                      {isPredicting ? (
                        <>
                          <Loader2 className="w-4 h-4 animate-spin" />
                          <span>Segmenting &amp; Recognizing Digits...</span>
                        </>
                      ) : (
                        <>
                          <Scan className="w-4 h-4" />
                          <span>Recognize Numbers in Image</span>
                        </>
                      )}
                    </button>
                  </div>
                )}

                {/* Sample Multi-Digit Images */}
                <div className="mt-6 pt-5 border-t border-slate-100 dark:border-slate-800">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-medium text-slate-600 dark:text-slate-300">
                      Test with Sample Number Images
                    </span>
                    <span className="text-xs text-slate-400 dark:text-slate-500 font-mono">
                      Multi-Digit
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-2">
                    {['482', '2026', '75'].map((numStr) => (
                      <button
                        key={numStr}
                        type="button"
                        onClick={() => void handleLoadSampleMultiImage(numStr)}
                        disabled={isPredicting}
                        className="h-10 rounded-lg font-mono text-xs font-semibold border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 text-slate-700 dark:text-slate-200 hover:border-blue-400 dark:hover:border-blue-500 hover:text-blue-600 dark:hover:text-blue-400 transition-all duration-150 cursor-pointer"
                      >
                        {numStr}
                      </button>
                    ))}
                  </div>
                </div>
              </>
            )}
          </div>

          {/* Right Column: Prediction Output, Probability Chart, and History */}
          <div className="lg:col-span-7 flex flex-col gap-6">
            {/* Prediction Result Card */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm">
              <div className="flex flex-wrap items-center justify-between gap-2 pb-4 border-b border-slate-100 dark:border-slate-800">
                <h3 className="font-display text-lg font-semibold text-slate-900 dark:text-white">
                  Prediction Result
                </h3>
                {result?.detected && typeof result.inference_ms === 'number' && (
                  <span className="font-mono tabular-nums text-xs text-slate-500 dark:text-slate-400">
                    Inference: {result.inference_ms.toFixed(1)} ms
                  </span>
                )}
              </div>

              {errorMsg && (
                <div
                  role="alert"
                  className="mt-5 flex items-start gap-3 p-4 rounded-xl border border-rose-200 dark:border-rose-800 bg-rose-50 dark:bg-rose-950/40 text-rose-800 dark:text-rose-200 text-sm"
                >
                  <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-rose-600 dark:text-rose-400" />
                  <div>
                    <p className="font-semibold">Error</p>
                    <p className="mt-0.5">{errorMsg}</p>
                  </div>
                </div>
              )}

              {isPredicting ? (
                <div className="py-12 flex flex-col items-center justify-center text-center">
                  <Loader2 className="w-8 h-8 text-blue-600 dark:text-blue-400 animate-spin" />
                  <p className="mt-3 text-sm font-medium text-slate-600 dark:text-slate-300">
                    Running Convolutional Neural Network inference...
                  </p>
                </div>
              ) : !result ? (
                <div className="py-10 flex flex-col items-center justify-center text-center">
                  <div className="w-14 h-14 rounded-xl bg-slate-100 dark:bg-slate-800 border border-slate-200 dark:border-slate-700 flex items-center justify-center text-slate-400 dark:text-slate-500 font-mono text-2xl font-bold">
                    ?
                  </div>
                  <p className="mt-4 text-sm font-medium text-slate-700 dark:text-slate-200">
                    Ready for recognition
                  </p>
                  <p className="mt-1 text-xs text-slate-500 dark:text-slate-400 max-w-sm">
                    Draw a digit, pick an MNIST sample, or upload an image file to view CNN predictions and confidence scores.
                  </p>
                </div>
              ) : !result.detected ? (
                <div
                  role="status"
                  className="mt-5 flex items-start gap-3 p-4 rounded-xl border border-amber-200 dark:border-amber-800 bg-amber-50 dark:bg-amber-950/40 text-amber-900 dark:text-amber-200 text-sm"
                >
                  <AlertTriangle className="w-5 h-5 shrink-0 mt-0.5 text-amber-600 dark:text-amber-400" />
                  <div>
                    <p className="font-semibold">No Readable Digits Detected</p>
                    <p className="mt-1 text-amber-800 dark:text-amber-300">
                      {result.message ||
                        'Please provide a clearer image or draw a single digit inside the canvas.'}
                    </p>
                  </div>
                </div>
              ) : (
                <>
                  <div className="mt-6 grid grid-cols-1 sm:grid-cols-3 gap-6 items-center">
                    {/* Prominent Predicted Number */}
                    <div className="flex items-center gap-5 sm:col-span-2">
                      <div
                        className={`h-24 rounded-2xl bg-gradient-to-br from-blue-600 to-purple-600 text-white flex items-center justify-center shadow-sm shrink-0 px-4 ${
                          recognizedDisplay.length > 2 ? 'min-w-[6rem]' : 'w-24'
                        }`}
                      >
                        <span
                          className={`font-display font-extrabold tabular-nums tracking-tight ${
                            recognizedDisplay.length > 4
                              ? 'text-3xl'
                              : recognizedDisplay.length > 2
                                ? 'text-4xl'
                                : 'text-5xl'
                          }`}
                        >
                          {recognizedDisplay}
                        </span>
                      </div>
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
                            {isMultiDigitResult
                              ? `Recognized Number (${detectedDigitsList.length} digits)`
                              : 'Predicted Digit'}
                          </p>
                          <button
                            type="button"
                            onClick={handleCopyRecognizedNumber}
                            aria-label="Copy recognized number"
                            className="inline-flex items-center gap-1 px-2 py-0.5 text-[11px] font-medium text-slate-600 dark:text-slate-300 border border-slate-200 dark:border-slate-700 rounded hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors cursor-pointer"
                          >
                            {copiedNumber ? (
                              <>
                                <Check className="w-3 h-3 text-emerald-600" />
                                <span>Copied</span>
                              </>
                            ) : (
                              <>
                                <Copy className="w-3 h-3" />
                                <span>Copy</span>
                              </>
                            )}
                          </button>
                        </div>
                        <p className="mt-1 font-mono tabular-nums text-3xl font-bold text-slate-900 dark:text-white">
                          {result.confidence?.toFixed(2)}%
                        </p>
                        <p className="mt-1 text-xs font-medium text-emerald-700 dark:text-emerald-400">
                          ● {isMultiDigitResult ? 'Mean Confidence Across Digits' : 'High Confidence Match'}
                        </p>
                      </div>
                    </div>

                    {/* Preprocessed 28x28 Tensor Preview */}
                    <div className="flex flex-col items-start sm:items-end">
                      <div className="p-2 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800">
                        <canvas
                          ref={previewCanvasRef}
                          width={28}
                          height={28}
                          aria-label="Preprocessed 28 by 28 grayscale tensor sent to CNN"
                          className="w-20 h-20 rounded border border-slate-200 dark:border-slate-700 block [image-rendering:pixelated]"
                        />
                      </div>
                      <span className="mt-1.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                        {isMultiDigitResult
                          ? `Digit #${selectedDigitIndex + 1} (28×28)`
                          : '28×28 Normalized Input'}
                      </span>
                    </div>
                  </div>

                  {/* Multi-Digit Breakdown Selector */}
                  {isMultiDigitResult && (
                    <div className="mt-6 pt-5 border-t border-slate-100 dark:border-slate-800">
                      <div className="flex items-center justify-between mb-3">
                        <span className="text-xs font-semibold text-slate-700 dark:text-slate-200">
                          Per-Digit Inspection (click any digit)
                        </span>
                        <span className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
                          Left-to-right order
                        </span>
                      </div>
                      <div className="flex flex-wrap gap-2">
                        {detectedDigitsList.map((item) => {
                          const selected = item.index === selectedDigitIndex;
                          return (
                            <button
                              key={item.index}
                              type="button"
                              onClick={() => setSelectedDigitIndex(item.index)}
                              className={`px-3 py-2 rounded-xl border text-left transition-all cursor-pointer ${
                                selected
                                  ? 'border-blue-600 bg-blue-50 dark:bg-blue-950/50 text-blue-700 dark:text-blue-300 shadow-sm'
                                  : 'border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800/60 text-slate-700 dark:text-slate-200 hover:border-blue-400'
                              }`}
                            >
                              <div className="font-display text-lg font-bold leading-none">
                                {item.digit}
                              </div>
                              <div className="mt-1 font-mono tabular-nums text-[10px] opacity-80">
                                {item.confidence.toFixed(1)}%
                              </div>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  )}
                </>
              )}

              {/* Visual Probability Distribution Chart */}
              <div className="mt-8 pt-6 border-t border-slate-100 dark:border-slate-800">
                <div className="flex items-center justify-between mb-4">
                  <h4 className="text-sm font-semibold text-slate-900 dark:text-white">
                    {isMultiDigitResult && activeDigitDetail
                      ? `Class Probability Distribution — Digit #${selectedDigitIndex + 1} (“${activeDigitDetail.digit}”)`
                      : 'Class Probability Distribution (0–9)'}
                  </h4>
                  <span className="font-mono text-xs text-slate-500 dark:text-slate-400">
                    Softmax %
                  </span>
                </div>

                <div className="space-y-2.5">
                  {activeProbabilities.map((prob, digit) => {
                    const isWinner =
                      result?.detected && activeInspectedDigit === digit;
                    return (
                      <div key={digit} className="flex items-center gap-3">
                        <span
                          className={`w-5 font-mono tabular-nums text-xs font-semibold text-right ${
                            isWinner
                              ? 'text-blue-600 dark:text-blue-400'
                              : 'text-slate-500 dark:text-slate-400'
                          }`}
                        >
                          {digit}
                        </span>
                        <div className="flex-1 h-2.5 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-300 ${
                              isWinner
                                ? 'bg-gradient-to-r from-blue-600 to-purple-600'
                                : 'bg-slate-300 dark:bg-slate-600'
                            }`}
                            style={{width: `${Math.max(0, Math.min(100, prob))}%`}}
                          />
                        </div>
                        <span
                          className={`w-14 font-mono tabular-nums text-xs text-right ${
                            isWinner
                              ? 'font-bold text-slate-900 dark:text-white'
                              : 'text-slate-500 dark:text-slate-400'
                          }`}
                        >
                          {prob.toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Prediction History Card */}
            <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-6 shadow-sm">
              <div className="flex items-center justify-between gap-4 pb-4 border-b border-slate-100 dark:border-slate-800">
                <div className="flex items-center gap-2">
                  <History className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                  <h3 className="font-display text-base font-semibold text-slate-900 dark:text-white">
                    Prediction History
                  </h3>
                </div>
                {history.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setHistory([])}
                    className="text-xs font-medium text-slate-500 dark:text-slate-400 hover:text-rose-600 dark:hover:text-rose-400 transition-colors cursor-pointer"
                  >
                    Clear History
                  </button>
                )}
              </div>

              {history.length === 0 ? (
                <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">
                  No predictions recorded yet. Drawn digits and uploaded images will appear here for quick comparison.
                </p>
              ) : (
                <div className="mt-4 grid grid-cols-2 sm:grid-cols-4 gap-3">
                  {history.map((item) => (
                    <button
                      key={item.id}
                      type="button"
                      onClick={() => handleSelectHistory(item)}
                      className="flex items-center gap-3 p-2.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-800/60 hover:border-blue-400 dark:hover:border-blue-600 transition-colors text-left cursor-pointer"
                    >
                      <img
                        src={item.thumbnailUrl}
                        alt={`Recognized ${item.label}`}
                        className="w-10 h-10 rounded-lg border border-slate-200 dark:border-slate-700 object-cover shrink-0 bg-white"
                      />
                      <div className="min-w-0">
                        <p className="font-display text-base font-bold text-slate-900 dark:text-white leading-none truncate">
                          {item.label}
                        </p>
                        <p className="mt-1 font-mono tabular-nums text-[11px] text-blue-600 dark:text-blue-400">
                          {item.confidence.toFixed(1)}%
                        </p>
                        <p className="font-mono tabular-nums text-[10px] text-slate-400 dark:text-slate-500 truncate">
                          {item.source === 'upload' ? 'Image · ' : ''}
                          {item.timestamp}
                        </p>
                      </div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
