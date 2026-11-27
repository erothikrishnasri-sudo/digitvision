import express from 'express';
import fs from 'fs';
import path from 'path';
import {fileURLToPath} from 'url';
import * as tf from '@tensorflow/tfjs';
import {setWasmPaths} from '@tensorflow/tfjs-backend-wasm';
import {PNG} from 'pngjs';
import dotenv from 'dotenv';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

interface ModelMetadata {
  architecture: string;
  dataset: string;
  trainSamples: number;
  testSamples: number;
  epochs: number;
  testAccuracy: number;
  testLoss: number;
  totalParams: number;
  trainedAt: string;
}

interface SavedCNNPayload {
  metadata: ModelMetadata;
  modelTopology: Record<string, unknown>;
  weightSpecs: tf.io.WeightsManifestEntry[];
  weightDataBase64: string;
  sampleDigits: Record<string, number[]>;
}

interface ComponentBox {
  id: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  area: number;
}

let cnnModel: tf.LayersModel | null = null;
let modelPayload: SavedCNNPayload | null = null;

async function loadTrainedCNN(): Promise<void> {
  const wasmDir = path.resolve(__dirname, 'node_modules/@tensorflow/tfjs-backend-wasm/dist/') + '/';
  if (fs.existsSync(wasmDir)) {
    setWasmPaths(wasmDir);
    await tf.setBackend('wasm');
    await tf.ready();
  }
  const modelPath = path.resolve(__dirname, 'model', 'digit_cnn_model.json');
  if (!fs.existsSync(modelPath)) {
    throw new Error(`Trained CNN model not found at ${modelPath}`);
  }
  const raw = fs.readFileSync(modelPath, 'utf-8');
  const parsed = JSON.parse(raw) as SavedCNNPayload;
  const weightBuffer = Buffer.from(parsed.weightDataBase64, 'base64');
  const weightArrayBuffer = weightBuffer.buffer.slice(
    weightBuffer.byteOffset,
    weightBuffer.byteOffset + weightBuffer.byteLength
  );

  cnnModel = await tf.loadLayersModel(
    tf.io.fromMemory({
      modelTopology: parsed.modelTopology,
      weightSpecs: parsed.weightSpecs,
      weightData: weightArrayBuffer,
    })
  );
  modelPayload = parsed;

  const warmup = tf.zeros([1, 28, 28, 1]);
  const out = cnnModel.predict(warmup) as tf.Tensor;
  await out.data();
  warmup.dispose();
  out.dispose();
  console.log(
    `Loaded trained MNIST CNN (${parsed.metadata.testAccuracy}% test accuracy, ${parsed.metadata.totalParams} params)`
  );
}

interface DecodedInk {
  width: number;
  height: number;
  ink: Float32Array;
}

// Fast O(W*H) integral-image local mean for shadow/gradient removal on real photos
function computeLocalMean(src: Float32Array, width: number, height: number, radius: number): Float32Array {
  const w1 = width + 1;
  const integral = new Float64Array(w1 * (height + 1));

  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const rowOff = y * width;
    const intCurr = (y + 1) * w1;
    const intPrev = y * w1;
    for (let x = 0; x < width; x++) {
      rowSum += src[rowOff + x];
      integral[intCurr + x + 1] = integral[intPrev + x + 1] + rowSum;
    }
  }

  const out = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    for (let x = 0; x < width; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      const area = (x1 - x0 + 1) * (y1 - y0 + 1);
      const sum =
        integral[(y1 + 1) * w1 + (x1 + 1)] -
        integral[y0 * w1 + (x1 + 1)] -
        integral[(y1 + 1) * w1 + x0] +
        integral[y0 * w1 + x0];
      out[y * width + x] = sum / area;
    }
  }
  return out;
}

function otsuThreshold(values: Float32Array, minVal = 0.12, maxVal = 0.52): number {
  const hist = new Int32Array(256);
  const total = values.length;
  for (let i = 0; i < total; i++) {
    hist[Math.min(255, Math.max(0, Math.floor(values[i] * 255)))]++;
  }
  let sum = 0;
  for (let t = 0; t < 256; t++) sum += t * hist[t];
  let sumB = 0;
  let wB = 0;
  let maxVar = 0;
  let bestT = 38;
  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxVar) {
      maxVar = between;
      bestT = t;
    }
  }
  return Math.max(minVal, Math.min(maxVal, bestT / 255));
}

function decodePngToInkMap(
  base64DataUrl: string,
  adaptiveMode: boolean,
  invertOverride: 'auto' | 'light-bg' | 'dark-bg' = 'auto',
  sensitivity: 'standard' | 'high' = 'standard'
): DecodedInk {
  const cleanBase64 = base64DataUrl.includes(',')
    ? base64DataUrl.split(',', 2)[1]
    : base64DataUrl;

  if (!cleanBase64 || cleanBase64.length < 32) {
    throw new Error('Invalid or empty image payload.');
  }

  const buffer = Buffer.from(cleanBase64, 'base64');
  const png = PNG.sync.read(buffer);
  const {width, height, data} = png;

  if (width < 8 || height < 8) {
    throw new Error('Image dimensions are too small.');
  }

  const total = width * height;
  const luminance = new Float32Array(total);
  const alpha = new Float32Array(total);

  for (let i = 0; i < total; i++) {
    const idx = i * 4;
    const r = data[idx];
    const g = data[idx + 1];
    const b = data[idx + 2];
    const a = data[idx + 3] / 255;
    alpha[i] = a;
    luminance[i] = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  }

  // Estimate global background polarity from border pixels
  const borderAlphas: number[] = [];
  const borderLums: number[] = [];
  const stepX = Math.max(1, Math.floor(width / 28));
  const stepY = Math.max(1, Math.floor(height / 28));
  for (let x = 0; x < width; x += stepX) {
    borderAlphas.push(alpha[x], alpha[(height - 1) * width + x]);
    borderLums.push(luminance[x], luminance[(height - 1) * width + x]);
  }
  for (let y = 0; y < height; y += stepY) {
    borderAlphas.push(alpha[y * width], alpha[y * width + width - 1]);
    borderLums.push(luminance[y * width], luminance[y * width + width - 1]);
  }
  borderLums.sort((a, b) => a - b);
  const avgBorderAlpha = borderAlphas.reduce((a, b) => a + b, 0) / borderAlphas.length;
  const medianBorderLum = borderLums[Math.floor(borderLums.length / 2)];

  const isTransparentBg = avgBorderAlpha < 0.2;
  const isLightBg =
    invertOverride === 'light-bg'
      ? true
      : invertOverride === 'dark-bg'
        ? false
        : medianBorderLum >= 0.48;

  const rawInk = new Float32Array(total);

  if (isTransparentBg) {
    for (let i = 0; i < total; i++) rawInk[i] = alpha[i];
  } else if (adaptiveMode) {
    // Local adaptive background subtraction eliminates shadows and uneven lighting without global shadow leakage
    const radius = Math.max(18, Math.round(Math.min(width, height) * 0.32));
    const localBg = computeLocalMean(luminance, width, height, radius);

    for (let i = 0; i < total; i++) {
      let diff = 0;
      if (isLightBg) {
        // Ink is sharply darker than its local neighborhood
        const localDiff = Math.max(0, localBg[i] - luminance[i]) / Math.max(0.22, localBg[i]);
        diff = localDiff * alpha[i];
      } else {
        const localDiff = Math.max(0, luminance[i] - localBg[i]) / Math.max(0.22, 1 - localBg[i]);
        diff = localDiff * alpha[i];
      }
      rawInk[i] = Math.max(0, Math.min(1, diff));
    }
  } else {
    for (let i = 0; i < total; i++) {
      let val = 0;
      if (isLightBg) {
        const bgRef = Math.max(0.55, medianBorderLum);
        val = Math.max(0, (bgRef - luminance[i]) / bgRef) * alpha[i];
      } else {
        const bgRef = Math.min(0.45, medianBorderLum);
        val = Math.max(0, (luminance[i] - bgRef) / (1 - bgRef)) * alpha[i];
      }
      rawInk[i] = Math.max(0, Math.min(1, val));
    }
  }

  let threshold = 0.08;
  if (adaptiveMode) {
    const baseOtsu = otsuThreshold(rawInk, 0.16, 0.52);
    threshold = sensitivity === 'high' ? Math.max(0.10, baseOtsu * 0.7) : baseOtsu;
  }

  const ink = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    if (rawInk[i] > threshold) {
      ink[i] = Math.min(1, (rawInk[i] - threshold * 0.45) / (1 - threshold * 0.45));
    }
  }

  return {width, height, ink};
}

// Gentle 3x3 max-pool dilation when crop strokes are thin compared to MNIST (~12% stroke width)
function normalizeStrokeThickness(
  crop: Float32Array,
  cropW: number,
  cropH: number
): Float32Array {
  let active = 0;
  for (let i = 0; i < crop.length; i++) {
    if (crop[i] > 0.25) active++;
  }
  const fillRatio = active / (cropW * cropH);
  const maxDim = Math.max(cropW, cropH);

  // If stroke is thin relative to crop size, apply weighted 3x3 dilation passes
  let passes = 0;
  if (maxDim >= 36 && fillRatio < 0.18) passes = 1;
  if (maxDim >= 75 && fillRatio < 0.13) passes = 2;

  if (passes === 0) return crop;

  let current = crop;
  for (let p = 0; p < passes; p++) {
    const next = new Float32Array(cropW * cropH);
    for (let y = 0; y < cropH; y++) {
      for (let x = 0; x < cropW; x++) {
        let maxN = current[y * cropW + x];
        for (let dy = -1; dy <= 1; dy++) {
          const ny = y + dy;
          if (ny < 0 || ny >= cropH) continue;
          for (let dx = -1; dx <= 1; dx++) {
            const nx = x + dx;
            if (nx < 0 || nx >= cropW) continue;
            const neighbor = current[ny * cropW + nx] * (dx === 0 || dy === 0 ? 0.92 : 0.72);
            if (neighbor > maxN) maxN = neighbor;
          }
        }
        next[y * cropW + x] = maxN;
      }
    }
    current = next;
  }
  return current;
}

function cropMaskedRegionToMnist28x28(
  ink: Float32Array,
  width: number,
  height: number,
  minX: number,
  minY: number,
  maxX: number,
  maxY: number,
  componentMap?: Int32Array,
  allowedIds?: Set<number>,
  boxTargetSize = 20,
  shiftOffsetX = 0,
  shiftOffsetY = 0
): Float32Array | null {
  const cropW = maxX - minX + 1;
  const cropH = maxY - minY + 1;
  if (cropW < 3 || cropH < 3) return null;

  // Extract strictly the isolated digit mask (zero bleeding from adjacent slanted digits)
  const localCrop = new Float32Array(cropW * cropH);
  for (let y = 0; y < cropH; y++) {
    for (let x = 0; x < cropW; x++) {
      const globalIdx = (minY + y) * width + (minX + x);
      if (componentMap && allowedIds && !allowedIds.has(componentMap[globalIdx])) {
        continue;
      }
      localCrop[y * cropW + x] = ink[globalIdx];
    }
  }

  const thickened = normalizeStrokeThickness(localCrop, cropW, cropH);

  let targetW = boxTargetSize;
  let targetH = boxTargetSize;
  if (cropH > cropW) {
    targetH = boxTargetSize;
    targetW = Math.max(1, Math.round((cropW * boxTargetSize) / cropH));
  } else {
    targetW = boxTargetSize;
    targetH = Math.max(1, Math.round((cropH * boxTargetSize) / cropW));
  }

  const resized = new Float32Array(targetW * targetH);
  const scaleX = cropW / targetW;
  const scaleY = cropH / targetH;

  for (let ty = 0; ty < targetH; ty++) {
    const srcY = (ty + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(cropH - 1, Math.floor(srcY)));
    const y1 = Math.max(0, Math.min(cropH - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, srcY - y0));

    for (let tx = 0; tx < targetW; tx++) {
      const srcX = (tx + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.min(cropW - 1, Math.floor(srcX)));
      const x1 = Math.max(0, Math.min(cropW - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, srcX - x0));

      const v00 = thickened[y0 * cropW + x0];
      const v01 = thickened[y0 * cropW + x1];
      const v10 = thickened[y1 * cropW + x0];
      const v11 = thickened[y1 * cropW + x1];

      const top = v00 + (v01 - v00) * fx;
      const bottom = v10 + (v11 - v10) * fx;
      resized[ty * targetW + tx] = Math.max(0, Math.min(1, top + (bottom - top) * fy));
    }
  }

  // Percentile contrast normalization (95th percentile -> 1.0) so antialiased strokes stay crisp
  const nonZero: number[] = [];
  for (let i = 0; i < resized.length; i++) {
    if (resized[i] > 0.05) nonZero.push(resized[i]);
  }
  if (nonZero.length === 0) return null;
  nonZero.sort((a, b) => a - b);
  const p92 = nonZero[Math.min(nonZero.length - 1, Math.floor(nonZero.length * 0.92))];
  if (p92 > 0.05) {
    for (let i = 0; i < resized.length; i++) {
      resized[i] = Math.min(1, resized[i] / p92);
    }
  }

  const pre28 = new Float32Array(784);
  const offsetX = Math.floor((28 - targetW) / 2);
  const offsetY = Math.floor((28 - targetH) / 2);

  let mass = 0;
  let sumX = 0;
  let sumY = 0;

  for (let ty = 0; ty < targetH; ty++) {
    for (let tx = 0; tx < targetW; tx++) {
      const val = resized[ty * targetW + tx];
      const px = offsetX + tx;
      const py = offsetY + ty;
      if (px >= 0 && px < 28 && py >= 0 && py < 28) {
        pre28[py * 28 + px] = val;
        mass += val;
        sumX += px * val;
        sumY += py * val;
      }
    }
  }

  if (mass <= 0.5) return null;

  const cx = sumX / mass;
  const cy = sumY / mass;
  const shiftX = Math.round(13.5 - cx) + shiftOffsetX;
  const shiftY = Math.round(13.5 - cy) + shiftOffsetY;

  const centered28 = new Float32Array(784);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const srcX = x - shiftX;
      const srcY = y - shiftY;
      if (srcX >= 0 && srcX < 28 && srcY >= 0 && srcY < 28) {
        centered28[y * 28 + x] = pre28[srcY * 28 + srcX];
      }
    }
  }

  return centered28;
}

// Predict a list of 28x28 digits using 3-scale / shift Test-Time Augmentation for high accuracy
async function predictWithTTA(
  model: tf.LayersModel,
  buildVariants: (idx: number) => Float32Array[]
): Promise<{probs: number[]; primaryPreview: Float32Array}[]> {
  const count = buildVariants.length;
  // Wait: helper receives total count separately
  void count;
  return [];
}

async function predictBatchWithTTA(
  model: tf.LayersModel,
  variantsPerDigit: Float32Array[][]
): Promise<number[][]> {
  const nDigits = variantsPerDigit.length;
  const kVariants = variantsPerDigit[0].length;
  const totalTensors = nDigits * kVariants;
  const batchData = new Float32Array(totalTensors * 784);

  let ptr = 0;
  for (let d = 0; d < nDigits; d++) {
    for (let v = 0; v < kVariants; v++) {
      batchData.set(variantsPerDigit[d][v], ptr * 784);
      ptr++;
    }
  }

  const tensor = tf.tensor4d(batchData, [totalTensors, 28, 28, 1]);
  const pred = model.predict(tensor) as tf.Tensor;
  const flatProbs = Array.from(await pred.data());
  tensor.dispose();
  pred.dispose();

  const averaged: number[][] = [];
  for (let d = 0; d < nDigits; d++) {
    const avg = new Array(10).fill(0);
    // Weight canonical centered tensor (v=0) higher (0.52) and shifted/scaled variants (0.12 each)
    const weights = kVariants === 5 ? [0.52, 0.12, 0.12, 0.12, 0.12] : new Array(kVariants).fill(1 / kVariants);
    for (let v = 0; v < kVariants; v++) {
      const base = (d * kVariants + v) * 10;
      for (let c = 0; c < 10; c++) {
        avg[c] += flatProbs[base + c] * weights[v];
      }
    }
    averaged.push(avg);
  }
  return averaged;
}

interface PreprocessSingleResult {
  valid: boolean;
  message: string;
  pixels28x28: Float32Array;
}

function preprocessSingleCanvasPng(base64DataUrl: string): PreprocessSingleResult {
  const {width, height, ink} = decodePngToInkMap(base64DataUrl, false);

  let activePixels = 0;
  let minX = width;
  let maxX = -1;
  let minY = height;
  let maxY = -1;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const val = ink[y * width + x];
      if (val > 0.08) {
        if (val > 0.15) activePixels++;
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (activePixels < 15 || maxX < minX || maxY < minY) {
    return {
      valid: false,
      message: 'No digit detected. Draw a digit clearly on the canvas before running recognition.',
      pixels28x28: new Float32Array(784),
    };
  }

  const centered28 = cropMaskedRegionToMnist28x28(ink, width, height, minX, minY, maxX, maxY);
  if (!centered28) {
    return {
      valid: false,
      message: 'Drawing is too faint or unclear. Please draw a bolder stroke.',
      pixels28x28: new Float32Array(784),
    };
  }

  return {
    valid: true,
    message: 'OK',
    pixels28x28: centered28,
  };
}

interface MultiDigitSegment {
  bbox: {x: number; y: number; width: number; height: number};
  variants: Float32Array[];
}

interface PreprocessMultiResult {
  valid: boolean;
  message: string;
  width: number;
  height: number;
  segments: MultiDigitSegment[];
}

interface MergedRegion {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  area: number;
  componentIds: Set<number>;
}

function splitTouchingWideRegion(
  ink: Float32Array,
  width: number,
  componentMap: Int32Array,
  region: MergedRegion
): MergedRegion[] {
  const rw = region.maxX - region.minX + 1;
  const rh = region.maxY - region.minY + 1;

  // Only split unusually wide components (aspect ratio > 1.32 and wide enough)
  if (rw / Math.max(1, rh) <= 1.32 || rw < 24) {
    return [region];
  }

  const colSum = new Float32Array(rw);
  let maxCol = 0;
  for (let x = 0; x < rw; x++) {
    let s = 0;
    for (let y = region.minY; y <= region.maxY; y++) {
      const idx = y * width + (region.minX + x);
      if (region.componentIds.has(componentMap[idx])) {
        s += ink[idx];
      }
    }
    colSum[x] = s;
    if (s > maxCol) maxCol = s;
  }

  // Look for a deep ink valley in the middle [25%..75%] of the component
  const startX = Math.floor(rw * 0.25);
  const endX = Math.ceil(rw * 0.75);
  let minVal = Infinity;
  let splitLocalX = -1;

  for (let x = startX; x <= endX; x++) {
    if (colSum[x] < minVal) {
      minVal = colSum[x];
      splitLocalX = x;
    }
  }

  if (splitLocalX <= 2 || splitLocalX >= rw - 3 || minVal > maxCol * 0.22) {
    return [region];
  }

  const splitGlobalX = region.minX + splitLocalX;
  const left: MergedRegion = {
    minX: region.minX,
    minY: region.minY,
    maxX: splitGlobalX - 1,
    maxY: region.maxY,
    area: Math.floor(region.area / 2),
    componentIds: region.componentIds,
  };
  const right: MergedRegion = {
    minX: splitGlobalX + 1,
    minY: region.minY,
    maxX: region.maxX,
    maxY: region.maxY,
    area: Math.floor(region.area / 2),
    componentIds: region.componentIds,
  };

  return [
    ...splitTouchingWideRegion(ink, width, componentMap, left),
    ...splitTouchingWideRegion(ink, width, componentMap, right),
  ];
}

function preprocessMultiDigitImage(
  base64DataUrl: string,
  invertOverride: 'auto' | 'light-bg' | 'dark-bg' = 'auto',
  sensitivity: 'standard' | 'high' = 'standard'
): PreprocessMultiResult {
  const {width, height, ink} = decodePngToInkMap(
    base64DataUrl,
    true,
    invertOverride,
    sensitivity
  );
  const total = width * height;
  const componentMap = new Int32Array(total); // 0 = unvisited/bg, >0 = component ID
  const rawBoxes: ComponentBox[] = [];
  const queue = new Int32Array(total);
  const minArea = Math.max(8, Math.floor(total * 0.00012));
  let nextCompId = 1;

  for (let startIdx = 0; startIdx < total; startIdx++) {
    if (componentMap[startIdx] !== 0 || ink[startIdx] <= 0.12) continue;

    const compId = nextCompId++;
    let head = 0;
    let tail = 0;
    queue[tail++] = startIdx;
    componentMap[startIdx] = compId;

    let minX = width;
    let maxX = -1;
    let minY = height;
    let maxY = -1;
    let area = 0;

    while (head < tail) {
      const curr = queue[head++];
      const cy = Math.floor(curr / width);
      const cx = curr - cy * width;
      area++;
      if (cx < minX) minX = cx;
      if (cx > maxX) maxX = cx;
      if (cy < minY) minY = cy;
      if (cy > maxY) maxY = cy;

      for (let dy = -1; dy <= 1; dy++) {
        const ny = cy + dy;
        if (ny < 0 || ny >= height) continue;
        for (let dx = -1; dx <= 1; dx++) {
          if (dx === 0 && dy === 0) continue;
          const nx = cx + dx;
          if (nx < 0 || nx >= width) continue;
          const nIdx = ny * width + nx;
          if (componentMap[nIdx] === 0 && ink[nIdx] > 0.12) {
            componentMap[nIdx] = compId;
            queue[tail++] = nIdx;
          }
        }
      }
    }

    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const isOuterBorder = bw > width * 0.9 && bh > height * 0.9 && area < total * 0.25;
    const isRuledLine = bw > bh * 4.2 && bh <= Math.max(6, height * 0.025);

    if (area >= minArea && bh >= 6 && bw >= 3 && !isOuterBorder && !isRuledLine) {
      rawBoxes.push({id: compId, minX, minY, maxX, maxY, area});
    }
  }

  if (rawBoxes.length === 0) {
    return {
      valid: false,
      message:
        'No readable digits detected in the uploaded image. Try enabling High Sensitivity or checking image contrast.',
      width,
      height,
      segments: [],
    };
  }

  // Merge vertically aligned broken fragments (e.g. detached top bar on '5' or '7')
  rawBoxes.sort((a, b) => a.minX - b.minX);
  const merged: MergedRegion[] = [];
  for (const box of rawBoxes) {
    const bw = box.maxX - box.minX + 1;
    const bh = box.maxY - box.minY + 1;
    let combined = false;

    for (const existing of merged) {
      const ew = existing.maxX - existing.minX + 1;
      const eh = existing.maxY - existing.minY + 1;
      const overlapX = Math.max(
        0,
        Math.min(existing.maxX, box.maxX) - Math.max(existing.minX, box.minX) + 1
      );
      const minW = Math.min(bw, ew);
      const gapY = Math.max(0, Math.max(box.minY - existing.maxY, existing.minY - box.maxY));
      if (overlapX >= minW * 0.45 && gapY <= Math.max(bh, eh) * 0.55) {
        existing.minX = Math.min(existing.minX, box.minX);
        existing.minY = Math.min(existing.minY, box.minY);
        existing.maxX = Math.max(existing.maxX, box.maxX);
        existing.maxY = Math.max(existing.maxY, box.maxY);
        existing.area += box.area;
        existing.componentIds.add(box.id);
        combined = true;
        break;
      }
    }

    if (!combined) {
      merged.push({
        minX: box.minX,
        minY: box.minY,
        maxX: box.maxX,
        maxY: box.maxY,
        area: box.area,
        componentIds: new Set([box.id]),
      });
    }
  }

  // Split any touching multi-digit components along vertical valleys
  const splitRegions: MergedRegion[] = [];
  for (const region of merged) {
    splitRegions.push(...splitTouchingWideRegion(ink, width, componentMap, region));
  }

  // Sort in natural reading order: top-to-bottom rows, left-to-right within row
  splitRegions.sort((a, b) => {
    const aMidY = (a.minY + a.maxY) / 2;
    const bMidY = (b.minY + b.maxY) / 2;
    const rowTol = Math.min(a.maxY - a.minY + 1, b.maxY - b.minY + 1) * 0.65;
    if (Math.abs(aMidY - bMidY) > rowTol) {
      return aMidY - bMidY;
    }
    return a.minX - b.minX;
  });

  const capped = splitRegions.slice(0, 24);
  const segments: MultiDigitSegment[] = [];

  for (const box of capped) {
    // Tighten vertical bounds for split sub-regions
    let tightMinY = box.maxY;
    let tightMaxY = box.minY;
    let tightMinX = box.maxX;
    let tightMaxX = box.minX;
    for (let y = box.minY; y <= box.maxY; y++) {
      for (let x = box.minX; x <= box.maxX; x++) {
        const idx = y * width + x;
        if (box.componentIds.has(componentMap[idx]) && ink[idx] > 0.12) {
          if (y < tightMinY) tightMinY = y;
          if (y > tightMaxY) tightMaxY = y;
          if (x < tightMinX) tightMinX = x;
          if (x > tightMaxX) tightMaxX = x;
        }
      }
    }
    if (tightMaxX < tightMinX || tightMaxY < tightMinY) continue;

    // Generate 5 TTA variants per digit: canonical 20px + 18px scale + micro-shifts
    const v0 = cropMaskedRegionToMnist28x28(
      ink,
      width,
      height,
      tightMinX,
      tightMinY,
      tightMaxX,
      tightMaxY,
      componentMap,
      box.componentIds,
      20,
      0,
      0
    );
    if (!v0) continue;

    const v1 =
      cropMaskedRegionToMnist28x28(
        ink,
        width,
        height,
        tightMinX,
        tightMinY,
        tightMaxX,
        tightMaxY,
        componentMap,
        box.componentIds,
        18,
        0,
        0
      ) ?? v0;
    const v2 =
      cropMaskedRegionToMnist28x28(
        ink,
        width,
        height,
        tightMinX,
        tightMinY,
        tightMaxX,
        tightMaxY,
        componentMap,
        box.componentIds,
        20,
        -1,
        0
      ) ?? v0;
    const v3 =
      cropMaskedRegionToMnist28x28(
        ink,
        width,
        height,
        tightMinX,
        tightMinY,
        tightMaxX,
        tightMaxY,
        componentMap,
        box.componentIds,
        20,
        1,
        0
      ) ?? v0;
    const v4 =
      cropMaskedRegionToMnist28x28(
        ink,
        width,
        height,
        tightMinX,
        tightMinY,
        tightMaxX,
        tightMaxY,
        componentMap,
        box.componentIds,
        21,
        0,
        0
      ) ?? v0;

    segments.push({
      bbox: {
        x: tightMinX,
        y: tightMinY,
        width: tightMaxX - tightMinX + 1,
        height: tightMaxY - tightMinY + 1,
      },
      variants: [v0, v1, v2, v3, v4],
    });
  }

  if (segments.length === 0) {
    return {
      valid: false,
      message: 'Could not isolate digits from the uploaded image. Try cropping closer to the numbers.',
      width,
      height,
      segments: [],
    };
  }

  return {
    valid: true,
    message: 'OK',
    width,
    height,
    segments,
  };
}

async function startServer() {
  await loadTrainedCNN();

  const app = express();
  app.use(express.json({limit: '10mb'}));

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      modelLoaded: cnnModel !== null,
    });
  });

  app.get('/api/model-info', (_req, res) => {
    if (!modelPayload) {
      res.status(503).json({error: 'Model not initialized'});
      return;
    }
    res.json({
      metadata: modelPayload.metadata,
      sampleDigits: modelPayload.sampleDigits,
    });
  });

  app.post('/predict', async (req, res) => {
    const start = performance.now();
    try {
      if (!cnnModel) {
        res.status(503).json({
          detected: false,
          error: 'CNN model is still loading. Please try again shortly.',
        });
        return;
      }

      const image = req.body?.image;
      const mode = req.body?.mode === 'multi' ? 'multi' : 'single';
      const invertOverride =
        req.body?.invert === 'light-bg' || req.body?.invert === 'dark-bg'
          ? req.body.invert
          : 'auto';
      const sensitivity = req.body?.sensitivity === 'high' ? 'high' : 'standard';

      if (typeof image !== 'string' || !image.trim()) {
        res.status(400).json({
          detected: false,
          error: "Missing or invalid 'image' base64 string in request body.",
        });
        return;
      }

      if (mode === 'multi') {
        const multiPrep = preprocessMultiDigitImage(image, invertOverride, sensitivity);
        if (!multiPrep.valid) {
          res.status(200).json({
            detected: false,
            message: multiPrep.message,
            probabilities: new Array(10).fill(0),
            image_dimensions: {width: multiPrep.width, height: multiPrep.height},
          });
          return;
        }

        const averagedBatch = await predictBatchWithTTA(
          cnnModel,
          multiPrep.segments.map((s) => s.variants)
        );

        const digits = multiPrep.segments.map((seg, idx) => {
          const probs = averagedBatch[idx];
          let bestDigit = 0;
          let bestProb = -1;
          for (let d = 0; d < 10; d++) {
            if (probs[d] > bestProb) {
              bestProb = probs[d];
              bestDigit = d;
            }
          }
          return {
            index: idx,
            digit: bestDigit,
            confidence: Number((bestProb * 100).toFixed(2)),
            probabilities: probs.map((p) => Number((p * 100).toFixed(2))),
            processed_preview: Array.from(seg.variants[0]).map((v) => Number(v.toFixed(3))),
            bbox: seg.bbox,
          };
        });

        const recognizedNumber = digits.map((d) => String(d.digit)).join('');
        const avgConfidence = Number(
          (digits.reduce((acc, d) => acc + d.confidence, 0) / digits.length).toFixed(2)
        );
        const elapsedMs = Number((performance.now() - start).toFixed(2));

        res.status(200).json({
          detected: true,
          predicted_digit: digits[0].digit,
          recognized_number: recognizedNumber,
          confidence: avgConfidence,
          probabilities: digits[0].probabilities,
          processed_preview: digits[0].processed_preview,
          digits,
          image_dimensions: {width: multiPrep.width, height: multiPrep.height},
          inference_ms: elapsedMs,
        });
        return;
      }

      // Single-digit canvas mode
      const prep = preprocessSingleCanvasPng(image);
      if (!prep.valid) {
        res.status(200).json({
          detected: false,
          message: prep.message,
          probabilities: new Array(10).fill(0),
          processed_preview: Array.from(prep.pixels28x28),
        });
        return;
      }

      const inputTensor = tf.tensor4d(prep.pixels28x28, [1, 28, 28, 1]);
      const predictionTensor = cnnModel.predict(inputTensor) as tf.Tensor;
      const probArray = Array.from(await predictionTensor.data());
      inputTensor.dispose();
      predictionTensor.dispose();

      let bestDigit = 0;
      let bestProb = -1;
      for (let i = 0; i < 10; i++) {
        if (probArray[i] > bestProb) {
          bestProb = probArray[i];
          bestDigit = i;
        }
      }

      const confidencePct = Number((bestProb * 100).toFixed(2));
      const probabilitiesPct = probArray.map((p) => Number((p * 100).toFixed(2)));
      const elapsedMs = Number((performance.now() - start).toFixed(2));

      if (confidencePct < 35) {
        res.status(200).json({
          detected: false,
          message:
            'Drawing is unclear or ambiguous. Try redrawing a single digit centered inside the canvas.',
          predicted_digit: bestDigit,
          confidence: confidencePct,
          probabilities: probabilitiesPct,
          processed_preview: Array.from(prep.pixels28x28).map((v) => Number(v.toFixed(3))),
          inference_ms: elapsedMs,
        });
        return;
      }

      res.status(200).json({
        detected: true,
        predicted_digit: bestDigit,
        recognized_number: String(bestDigit),
        confidence: confidencePct,
        probabilities: probabilitiesPct,
        processed_preview: Array.from(prep.pixels28x28).map((v) => Number(v.toFixed(3))),
        inference_ms: elapsedMs,
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Unknown image error';
      res.status(400).json({
        detected: false,
        error: `Unable to process image: ${msg}`,
      });
    }
  });

  const isProd = process.env.NODE_ENV === 'production';
  if (!isProd) {
    const {createServer: createViteServer} = await import('vite');
    const vite = await createViteServer({
      server: {middlewareMode: true},
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`Server listening on http://0.0.0.0:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Fatal server startup error:', err);
  process.exit(1);
});
