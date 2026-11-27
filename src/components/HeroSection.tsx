import {useState} from 'react';
import {ArrowRight, Code2, Moon, Sun} from 'lucide-react';
import type {ModelMetadata} from '../types/prediction';

interface HeroSectionProps {
  onGetStarted: () => void;
  onViewSetup: () => void;
  isDark: boolean;
  onToggleTheme: () => void;
  modelMetadata: ModelMetadata | null;
}

export default function HeroSection({
  onGetStarted,
  onViewSetup,
  isDark,
  onToggleTheme,
  modelMetadata,
}: HeroSectionProps) {
  const [imgError, setImgError] = useState(false);

  return (
    <section
      id="home"
      className="relative overflow-hidden border-b border-slate-200 dark:border-slate-800 bg-gradient-to-b from-white via-slate-50 to-slate-100/70 dark:from-slate-950 dark:via-slate-950 dark:to-slate-900/60"
    >
      {/* Subtle light blue & purple radial accents */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -top-32 right-0 w-[560px] h-[560px] rounded-full bg-gradient-to-br from-blue-500/10 via-purple-500/10 to-transparent blur-3xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-24 -left-24 w-[420px] h-[420px] rounded-full bg-gradient-to-tr from-purple-500/10 via-blue-500/5 to-transparent blur-3xl"
      />

      <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 pt-12 pb-14 lg:pt-16 lg:pb-20">
        {/* Utility bar with theme switcher */}
        <div className="flex flex-wrap items-center justify-between gap-4 pb-8 border-b border-slate-200/80 dark:border-slate-800/80">
          <div className="flex items-center gap-2 text-xs sm:text-sm text-slate-600 dark:text-slate-400">
            <span>MNIST Benchmark</span>
            <span aria-hidden="true">·</span>
            <span>Convolutional Neural Network</span>
            <span aria-hidden="true">·</span>
            <span>28 × 28 Grayscale Tensor</span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={isDark ? 'Switch to light mode' : 'Switch to dark mode'}
            className="inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 text-xs font-medium text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-slate-800 transition-colors cursor-pointer whitespace-nowrap shrink-0"
          >
            {isDark ? (
              <>
                <Sun className="w-3.5 h-3.5 text-amber-500" />
                <span>Light Mode</span>
              </>
            ) : (
              <>
                <Moon className="w-3.5 h-3.5 text-purple-600" />
                <span>Dark Mode</span>
              </>
            )}
          </button>
        </div>

        {/* Main 2-column hero split */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-stretch pt-10 lg:pt-12">
          <div className="lg:col-span-7 flex flex-col justify-center">
            <h1 className="font-display text-4xl sm:text-5xl lg:text-[3.5rem] font-extrabold tracking-tight text-slate-900 dark:text-white leading-[1.1] text-balance">
              Handwritten Digit{' '}
              <span className="bg-gradient-to-r from-blue-600 via-indigo-600 to-purple-600 dark:from-blue-400 dark:via-indigo-400 dark:to-purple-400 bg-clip-text text-transparent">
                Recognition System
              </span>
            </h1>

            <p className="mt-5 text-base sm:text-lg text-slate-600 dark:text-slate-300 leading-relaxed max-w-2xl">
              Transform your handwritten digits into intelligent predictions using AI and Deep Learning.
              Draw any numeral from 0 to 9 on the interactive canvas to inspect real-time 28×28 preprocessing
              and Convolutional Neural Network classification.
            </p>

            <div className="mt-8 flex flex-wrap items-center gap-4">
              <button
                type="button"
                onClick={onGetStarted}
                className="inline-flex items-center justify-center gap-2 px-6 py-3 text-sm sm:text-base font-semibold text-white bg-gradient-to-r from-blue-600 to-purple-600 hover:from-blue-700 hover:to-purple-700 rounded-xl shadow-sm hover:shadow transition-all duration-150 cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
              >
                <span>Get Started</span>
                <ArrowRight className="w-4 h-4" />
              </button>

              <button
                type="button"
                onClick={onViewSetup}
                className="inline-flex items-center justify-center gap-2 px-5 py-3 text-sm sm:text-base font-medium text-slate-700 dark:text-slate-200 bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700 hover:border-blue-400 dark:hover:border-blue-500 hover:bg-slate-50 dark:hover:bg-slate-800 rounded-xl transition-all duration-150 cursor-pointer whitespace-nowrap shrink-0"
              >
                <Code2 className="w-4 h-4 text-blue-600 dark:text-blue-400" />
                <span>Flask &amp; CNN Source</span>
              </button>
            </div>
          </div>

          <div className="lg:col-span-5 flex">
            <div className="w-full rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden shadow-sm">
              {!imgError ? (
                <img
                  src="/src/assets/images/hero_digit_cnn_1795761783421.jpg"
                  alt="Convolutional Neural Network feature map layers classifying a handwritten digit 7"
                  referrerPolicy="no-referrer"
                  onError={() => setImgError(true)}
                  className="w-full h-full min-h-[260px] object-cover"
                />
              ) : (
                <div className="w-full h-full min-h-[260px] flex flex-col items-center justify-center p-8 bg-gradient-to-br from-blue-50 via-white to-purple-50 dark:from-slate-900 dark:via-slate-900 dark:to-indigo-950 text-center">
                  <div className="font-mono text-4xl font-bold text-blue-600 dark:text-blue-400 mb-2">
                    28 × 28 → CNN
                  </div>
                  <p className="text-sm text-slate-600 dark:text-slate-400">
                    Convolutional Neural Network Feature Extraction Pipeline
                  </p>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* Full-width 4-column benchmark strip */}
        <div className="mt-12 grid grid-cols-2 lg:grid-cols-4 gap-4 sm:gap-6 pt-8 border-t border-slate-200 dark:border-slate-800">
          <div>
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Training Dataset</p>
            <p className="mt-1 font-mono tabular-nums text-xl sm:text-2xl font-bold text-slate-900 dark:text-white">
              {modelMetadata ? modelMetadata.trainSamples.toLocaleString() : '8,000'} samples
            </p>
          </div>
          <div>
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Test Accuracy</p>
            <p className="mt-1 font-mono tabular-nums text-xl sm:text-2xl font-bold text-blue-600 dark:text-blue-400">
              {modelMetadata ? `${modelMetadata.testAccuracy.toFixed(2)}%` : '98.10%'}
            </p>
          </div>
          <div>
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Input Tensor</p>
            <p className="mt-1 font-mono tabular-nums text-xl sm:text-2xl font-bold text-slate-900 dark:text-white">
              28 × 28 × 1
            </p>
          </div>
          <div>
            <p className="text-xs font-medium text-slate-500 dark:text-slate-400">Model Parameters</p>
            <p className="mt-1 font-mono tabular-nums text-xl sm:text-2xl font-bold text-purple-600 dark:text-purple-400">
              {modelMetadata ? modelMetadata.totalParams.toLocaleString() : '107,082'}
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
