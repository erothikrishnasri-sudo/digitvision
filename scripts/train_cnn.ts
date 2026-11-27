import * as tf from '@tensorflow/tfjs';
import fs from 'fs';
import path from 'path';
import mnist from 'mnist';

function heInit(size: number, fanIn: number): Float32Array {
  const std = Math.sqrt(2 / fanIn);
  const arr = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const u1 = Math.max(1e-7, Math.random());
    const u2 = Math.random();
    arr[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
  }
  return arr;
}

class AdamParam {
  w: Float32Array;
  g: Float32Array;
  m: Float32Array;
  v: Float32Array;
  constructor(w: Float32Array) {
    this.w = w;
    this.g = new Float32Array(w.length);
    this.m = new Float32Array(w.length);
    this.v = new Float32Array(w.length);
  }
  step(lr: number, t: number, beta1 = 0.9, beta2 = 0.999, eps = 1e-8) {
    const b1Corr = 1 - Math.pow(beta1, t);
    const b2Corr = 1 - Math.pow(beta2, t);
    const {w, g, m, v} = this;
    for (let i = 0; i < w.length; i++) {
      const grad = g[i];
      m[i] = beta1 * m[i] + (1 - beta1) * grad;
      v[i] = beta2 * v[i] + (1 - beta2) * grad * grad;
      const mHat = m[i] / b1Corr;
      const vHat = v[i] / b2Corr;
      w[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
      g[i] = 0;
    }
  }
}

// Fast on-the-fly affine + stroke-thickness augmentation for 28x28 digit
function augmentDigit(src: number[], out: Float32Array): void {
  const angle = ((Math.random() - 0.5) * 20 * Math.PI) / 180; // +-10 deg
  const scale = 0.88 + Math.random() * 0.24; // 0.88x .. 1.12x
  const tx = (Math.random() - 0.5) * 3.0; // +-1.5px
  const ty = (Math.random() - 0.5) * 3.0;
  const cosA = Math.cos(-angle) / scale;
  const sinA = Math.sin(-angle) / scale;

  for (let y = 0; y < 28; y++) {
    const dy = y - 13.5 - ty;
    for (let x = 0; x < 28; x++) {
      const dx = x - 13.5 - tx;
      const sx = dx * cosA - dy * sinA + 13.5;
      const sy = dx * sinA + dy * cosA + 13.5;
      if (sx < 0 || sx >= 27 || sy < 0 || sy >= 27) {
        out[y * 28 + x] = 0;
        continue;
      }
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      const v00 = src[y0 * 28 + x0];
      const v01 = src[y0 * 28 + x0 + 1];
      const v10 = src[(y0 + 1) * 28 + x0];
      const v11 = src[(y0 + 1) * 28 + x0 + 1];
      out[y * 28 + x] = (v00 + (v01 - v00) * fx) * (1 - fy) + (v10 + (v11 - v10) * fx) * fy;
    }
  }

  // Random mild gamma/thickness jitter (simulates thin pens vs thick markers)
  const gamma = 0.72 + Math.random() * 0.65; // <1 thickens, >1 thins
  for (let i = 0; i < 784; i++) {
    if (out[i] > 0) {
      out[i] = Math.pow(out[i], gamma);
    }
  }
}

async function trainAndSaveCNN() {
  console.log('Loading MNIST dataset (8,000 train / 1,756 test)...');
  const set = mnist.set(8000, 1756);
  const trainSet = set.training;
  const testSet = set.test;

  const C1 = 10;
  const C2 = 20;
  const FLAT = 5 * 5 * C2; // 500
  const H1 = 80;
  const OUT = 10;

  const wConv1 = new AdamParam(heInit(3 * 3 * 1 * C1, 9));
  const bConv1 = new AdamParam(new Float32Array(C1));

  const wConv2 = new AdamParam(heInit(3 * 3 * C1 * C2, 9 * C1));
  const bConv2 = new AdamParam(new Float32Array(C2));

  const wDense1 = new AdamParam(heInit(FLAT * H1, FLAT));
  const bDense1 = new AdamParam(new Float32Array(H1));

  const wDense2 = new AdamParam(heInit(H1 * OUT, H1));
  const bDense2 = new AdamParam(new Float32Array(OUT));

  const params = [wConv1, bConv1, wConv2, bConv2, wDense1, bDense1, wDense2, bDense2];

  const augBuf = new Float32Array(784);
  const conv1Out = new Float32Array(26 * 26 * C1);
  const pool1Out = new Float32Array(13 * 13 * C1);
  const pool1Idx = new Int32Array(13 * 13 * C1);
  const conv2Out = new Float32Array(11 * 11 * C2);
  const pool2Out = new Float32Array(5 * 5 * C2);
  const pool2Idx = new Int32Array(5 * 5 * C2);
  const dense1Out = new Float32Array(H1);
  const dropMask = new Float32Array(H1);
  const logits = new Float32Array(OUT);
  const probs = new Float32Array(OUT);

  const dDense1 = new Float32Array(H1);
  const dPool2 = new Float32Array(FLAT);
  const dConv2 = new Float32Array(11 * 11 * C2);
  const dPool1 = new Float32Array(13 * 13 * C1);
  const dConv1 = new Float32Array(26 * 26 * C1);

  function forwardSample(x: ArrayLike<number>, training: boolean) {
    const w1 = wConv1.w;
    const b1 = bConv1.w;
    for (let y = 0; y < 26; y++) {
      for (let xx = 0; xx < 26; xx++) {
        const outBase = (y * 26 + xx) * C1;
        for (let f = 0; f < C1; f++) {
          let sum = b1[f];
          for (let ky = 0; ky < 3; ky++) {
            const rowBase = (y + ky) * 28 + xx;
            const kBase = ky * 3 * C1 + f;
            sum += x[rowBase] * w1[kBase];
            sum += x[rowBase + 1] * w1[kBase + C1];
            sum += x[rowBase + 2] * w1[kBase + 2 * C1];
          }
          conv1Out[outBase + f] = sum > 0 ? sum : 0;
        }
      }
    }

    for (let y = 0; y < 13; y++) {
      for (let xx = 0; xx < 13; xx++) {
        const pBase = (y * 13 + xx) * C1;
        const i00 = (y * 2 * 26 + xx * 2) * C1;
        const i01 = i00 + C1;
        const i10 = ((y * 2 + 1) * 26 + xx * 2) * C1;
        const i11 = i10 + C1;
        for (let f = 0; f < C1; f++) {
          let maxV = conv1Out[i00 + f];
          let maxI = i00 + f;
          if (conv1Out[i01 + f] > maxV) {
            maxV = conv1Out[i01 + f];
            maxI = i01 + f;
          }
          if (conv1Out[i10 + f] > maxV) {
            maxV = conv1Out[i10 + f];
            maxI = i10 + f;
          }
          if (conv1Out[i11 + f] > maxV) {
            maxV = conv1Out[i11 + f];
            maxI = i11 + f;
          }
          pool1Out[pBase + f] = maxV;
          pool1Idx[pBase + f] = maxI;
        }
      }
    }

    const w2 = wConv2.w;
    const b2 = bConv2.w;
    for (let y = 0; y < 11; y++) {
      for (let xx = 0; xx < 11; xx++) {
        const outBase = (y * 11 + xx) * C2;
        for (let f = 0; f < C2; f++) {
          let sum = b2[f];
          for (let ky = 0; ky < 3; ky++) {
            for (let kx = 0; kx < 3; kx++) {
              const pIdx = ((y + ky) * 13 + (xx + kx)) * C1;
              const kIdx = (ky * 3 + kx) * C1 * C2 + f;
              for (let c = 0; c < C1; c++) {
                sum += pool1Out[pIdx + c] * w2[kIdx + c * C2];
              }
            }
          }
          conv2Out[outBase + f] = sum > 0 ? sum : 0;
        }
      }
    }

    for (let y = 0; y < 5; y++) {
      for (let xx = 0; xx < 5; xx++) {
        const pBase = (y * 5 + xx) * C2;
        const i00 = (y * 2 * 11 + xx * 2) * C2;
        const i01 = i00 + C2;
        const i10 = ((y * 2 + 1) * 11 + xx * 2) * C2;
        const i11 = i10 + C2;
        for (let f = 0; f < C2; f++) {
          let maxV = conv2Out[i00 + f];
          let maxI = i00 + f;
          if (conv2Out[i01 + f] > maxV) {
            maxV = conv2Out[i01 + f];
            maxI = i01 + f;
          }
          if (conv2Out[i10 + f] > maxV) {
            maxV = conv2Out[i10 + f];
            maxI = i10 + f;
          }
          if (conv2Out[i11 + f] > maxV) {
            maxV = conv2Out[i11 + f];
            maxI = i11 + f;
          }
          pool2Out[pBase + f] = maxV;
          pool2Idx[pBase + f] = maxI;
        }
      }
    }

    const wd1 = wDense1.w;
    const bd1 = bDense1.w;
    for (let h = 0; h < H1; h++) {
      let sum = bd1[h];
      for (let i = 0; i < FLAT; i++) {
        sum += pool2Out[i] * wd1[i * H1 + h];
      }
      let val = sum > 0 ? sum : 0;
      if (training) {
        const keep = Math.random() >= 0.2 ? 1.25 : 0;
        dropMask[h] = keep;
        val *= keep;
      } else {
        dropMask[h] = 1;
      }
      dense1Out[h] = val;
    }

    const wd2 = wDense2.w;
    const bd2 = bDense2.w;
    let maxLogit = -Infinity;
    for (let o = 0; o < OUT; o++) {
      let sum = bd2[o];
      for (let h = 0; h < H1; h++) {
        sum += dense1Out[h] * wd2[h * OUT + o];
      }
      logits[o] = sum;
      if (sum > maxLogit) maxLogit = sum;
    }
    let expSum = 0;
    for (let o = 0; o < OUT; o++) {
      const e = Math.exp(logits[o] - maxLogit);
      probs[o] = e;
      expSum += e;
    }
    for (let o = 0; o < OUT; o++) {
      probs[o] /= expSum;
    }
  }

  function backwardSample(x: ArrayLike<number>, targetIdx: number) {
    dDense1.fill(0);
    const wd2 = wDense2.w;
    const gWd2 = wDense2.g;
    const gBd2 = bDense2.g;
    for (let o = 0; o < OUT; o++) {
      const dLogit = probs[o] - (o === targetIdx ? 1 : 0);
      gBd2[o] += dLogit;
      for (let h = 0; h < H1; h++) {
        gWd2[h * OUT + o] += dense1Out[h] * dLogit;
        dDense1[h] += wd2[h * OUT + o] * dLogit;
      }
    }

    dPool2.fill(0);
    const wd1 = wDense1.w;
    const gWd1 = wDense1.g;
    const gBd1 = bDense1.g;
    for (let h = 0; h < H1; h++) {
      if (dense1Out[h] <= 0) continue;
      const dH = dDense1[h] * dropMask[h];
      gBd1[h] += dH;
      for (let i = 0; i < FLAT; i++) {
        gWd1[i * H1 + h] += pool2Out[i] * dH;
        dPool2[i] += wd1[i * H1 + h] * dH;
      }
    }

    dConv2.fill(0);
    for (let i = 0; i < FLAT; i++) {
      dConv2[pool2Idx[i]] += dPool2[i];
    }

    dPool1.fill(0);
    const w2 = wConv2.w;
    const gW2 = wConv2.g;
    const gB2 = bConv2.g;
    for (let y = 0; y < 11; y++) {
      for (let xx = 0; xx < 11; xx++) {
        const outBase = (y * 11 + xx) * C2;
        for (let f = 0; f < C2; f++) {
          if (conv2Out[outBase + f] <= 0) continue;
          const dVal = dConv2[outBase + f];
          if (dVal === 0) continue;
          gB2[f] += dVal;
          for (let ky = 0; ky < 3; ky++) {
            for (let kx = 0; kx < 3; kx++) {
              const pIdx = ((y + ky) * 13 + (xx + kx)) * C1;
              const kIdx = (ky * 3 + kx) * C1 * C2 + f;
              for (let c = 0; c < C1; c++) {
                gW2[kIdx + c * C2] += pool1Out[pIdx + c] * dVal;
                dPool1[pIdx + c] += w2[kIdx + c * C2] * dVal;
              }
            }
          }
        }
      }
    }

    dConv1.fill(0);
    for (let i = 0; i < 13 * 13 * C1; i++) {
      dConv1[pool1Idx[i]] += dPool1[i];
    }

    const gW1 = wConv1.g;
    const gB1 = bConv1.g;
    for (let y = 0; y < 26; y++) {
      for (let xx = 0; xx < 26; xx++) {
        const outBase = (y * 26 + xx) * C1;
        for (let f = 0; f < C1; f++) {
          if (conv1Out[outBase + f] <= 0) continue;
          const dVal = dConv1[outBase + f];
          if (dVal === 0) continue;
          gB1[f] += dVal;
          for (let ky = 0; ky < 3; ky++) {
            const rowBase = (y + ky) * 28 + xx;
            const kBase = ky * 3 * C1 + f;
            gW1[kBase] += x[rowBase] * dVal;
            gW1[kBase + C1] += x[rowBase + 1] * dVal;
            gW1[kBase + 2 * C1] += x[rowBase + 2] * dVal;
          }
        }
      }
    }
  }

  function evaluateDataset(samples: {input: number[]; output: number[]}[]) {
    let correct = 0;
    let lossSum = 0;
    for (let i = 0; i < samples.length; i++) {
      forwardSample(samples[i].input, false);
      let target = 0;
      for (let o = 0; o < 10; o++) {
        if (samples[i].output[o] === 1) {
          target = o;
          break;
        }
      }
      let pred = 0;
      let maxP = -1;
      for (let o = 0; o < 10; o++) {
        if (probs[o] > maxP) {
          maxP = probs[o];
          pred = o;
        }
      }
      if (pred === target) correct++;
      lossSum -= Math.log(Math.max(1e-7, probs[target]));
    }
    return {
      acc: correct / samples.length,
      loss: lossSum / samples.length,
    };
  }

  const epochs = 9;
  const batchSize = 64;
  let adamStep = 0;
  const indices = Array.from({length: trainSet.length}, (_, i) => i);
  const startTime = Date.now();

  console.log(`Training augmented 4-layer CNN (${C1}->${C2}->${H1}) for ${epochs} epochs...`);
  for (let epoch = 0; epoch < epochs; epoch++) {
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      const tmp = indices[i];
      indices[i] = indices[j];
      indices[j] = tmp;
    }

    let trainCorrect = 0;

    for (let start = 0; start < indices.length; start += batchSize) {
      const end = Math.min(indices.length, start + batchSize);
      const count = end - start;
      for (let k = start; k < end; k++) {
        const sample = trainSet[indices[k]];
        let target = 0;
        for (let o = 0; o < 10; o++) {
          if (sample.output[o] === 1) {
            target = o;
            break;
          }
        }
        // 55% augmented (rotation/shift/scale/stroke-gamma) + 45% canonical MNIST
        let inputVec: ArrayLike<number> = sample.input;
        if (Math.random() < 0.55) {
          augmentDigit(sample.input, augBuf);
          inputVec = augBuf;
        }
        forwardSample(inputVec, true);
        let pred = 0;
        for (let o = 1; o < 10; o++) {
          if (probs[o] > probs[pred]) pred = o;
        }
        if (pred === target) trainCorrect++;
        backwardSample(inputVec, target);
      }

      const inv = 1 / count;
      for (const p of params) {
        for (let i = 0; i < p.g.length; i++) p.g[i] *= inv;
      }
      adamStep++;
      const lr = epoch < 4 ? 0.0018 : epoch < 7 ? 0.001 : 0.0005;
      for (const p of params) {
        p.step(lr, adamStep);
      }
    }

    const val = evaluateDataset(testSet);
    console.log(
      `Epoch ${epoch + 1}/${epochs} — train_acc: ${((trainCorrect / trainSet.length) * 100).toFixed(2)}% — val_acc: ${(val.acc * 100).toFixed(2)}% — val_loss: ${val.loss.toFixed(4)}`
    );
  }

  const finalEval = evaluateDataset(testSet);
  console.log(
    `Training complete in ${((Date.now() - startTime) / 1000).toFixed(1)}s | Test Accuracy: ${(finalEval.acc * 100).toFixed(2)}%`
  );

  const tfModel = tf.sequential();
  tfModel.add(
    tf.layers.conv2d({
      inputShape: [28, 28, 1],
      filters: C1,
      kernelSize: 3,
      activation: 'relu',
      padding: 'valid',
    })
  );
  tfModel.add(tf.layers.maxPooling2d({poolSize: [2, 2], strides: [2, 2]}));
  tfModel.add(
    tf.layers.conv2d({
      filters: C2,
      kernelSize: 3,
      activation: 'relu',
      padding: 'valid',
    })
  );
  tfModel.add(tf.layers.maxPooling2d({poolSize: [2, 2], strides: [2, 2]}));
  tfModel.add(tf.layers.flatten());
  tfModel.add(tf.layers.dense({units: H1, activation: 'relu'}));
  tfModel.add(tf.layers.dense({units: OUT, activation: 'softmax'}));

  tfModel.layers[0].setWeights([
    tf.tensor4d(wConv1.w, [3, 3, 1, C1]),
    tf.tensor1d(bConv1.w),
  ]);
  tfModel.layers[2].setWeights([
    tf.tensor4d(wConv2.w, [3, 3, C1, C2]),
    tf.tensor1d(bConv2.w),
  ]);
  tfModel.layers[5].setWeights([
    tf.tensor2d(wDense1.w, [FLAT, H1]),
    tf.tensor1d(bDense1.w),
  ]);
  tfModel.layers[6].setWeights([
    tf.tensor2d(wDense2.w, [H1, OUT]),
    tf.tensor1d(bDense2.w),
  ]);

  const modelDir = path.resolve(process.cwd(), 'model');
  fs.mkdirSync(modelDir, {recursive: true});

  let savedArtifacts: tf.io.ModelArtifacts | null = null;
  await tfModel.save(
    tf.io.withSaveHandler(async (artifacts) => {
      savedArtifacts = artifacts;
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'JSON',
          weightDataBytes: artifacts.weightData ? (artifacts.weightData as ArrayBuffer).byteLength : 0,
        },
      };
    })
  );

  if (!savedArtifacts) {
    throw new Error('Failed to save model artifacts');
  }

  const artifacts = savedArtifacts as tf.io.ModelArtifacts;
  const weightBuffer = Buffer.from(artifacts.weightData as ArrayBuffer);

  // Pick cleanest highest-confidence canonical test samples for 0-9
  const sampleDigits: Record<string, number[]> = {};
  for (let d = 0; d <= 9; d++) {
    let bestScore = -1;
    let bestInput: number[] | null = null;
    for (const item of testSet) {
      if (item.output[d] !== 1) continue;
      forwardSample(item.input, false);
      if (probs[d] > bestScore) {
        bestScore = probs[d];
        bestInput = item.input;
      }
    }
    if (bestInput) {
      sampleDigits[String(d)] = bestInput.map((v) => Number(v.toFixed(3)));
    }
  }

  const payload = {
    metadata: {
      architecture:
        `Conv2D(${C1}, 3x3) -> MaxPool(2x2) -> Conv2D(${C2}, 3x3) -> MaxPool(2x2) -> Flatten -> Dense(${H1}, ReLU) -> Dense(10, Softmax)`,
      dataset: 'MNIST Handwritten Digits (Augmented)',
      trainSamples: trainSet.length,
      testSamples: testSet.length,
      epochs,
      testAccuracy: Number((finalEval.acc * 100).toFixed(2)),
      testLoss: Number(finalEval.loss.toFixed(4)),
      totalParams: tfModel.countParams(),
      trainedAt: new Date().toISOString(),
    },
    modelTopology: artifacts.modelTopology,
    weightSpecs: artifacts.weightSpecs,
    weightDataBase64: weightBuffer.toString('base64'),
    sampleDigits,
  };

  const outPath = path.join(modelDir, 'digit_cnn_model.json');
  fs.writeFileSync(outPath, JSON.stringify(payload));
  console.log(`Saved augmented CNN model to ${outPath} (${(fs.statSync(outPath).size / 1024).toFixed(1)} KB)`);
}

trainAndSaveCNN().catch((err) => {
  console.error('Training error:', err);
  process.exit(1);
});
