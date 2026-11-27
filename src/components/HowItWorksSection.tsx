import {Cpu, Image as ImageIcon, PencilLine, Sparkles} from 'lucide-react';

const STEPS = [
  {
    step: '01.',
    title: 'Draw a Handwritten Digit',
    description:
      'Sketch any numeral from 0 to 9 on the interactive HTML5 canvas using your mouse, touchscreen, or one-click MNIST sample buttons.',
    icon: PencilLine,
  },
  {
    step: '02.',
    title: 'Preprocess to 28×28 Matrix',
    description:
      'The backend crops the drawn bounding box, scales proportionally into a 20×20 frame, centers by center-of-mass, and normalizes pixel values to [0, 1].',
    icon: ImageIcon,
  },
  {
    step: '03.',
    title: 'CNN Feature Extraction',
    description:
      'Convolutional filters detect local strokes, curves, and loops while MaxPooling layers preserve spatial hierarchy and Dropout prevents overfitting.',
    icon: Cpu,
  },
  {
    step: '04.',
    title: 'Softmax Digit Prediction',
    description:
      'Dense layers compute calibrated probabilities across all 10 classes (0–9) and return the predicted digit and confidence distribution in JSON.',
    icon: Sparkles,
  },
];

export default function HowItWorksSection() {
  return (
    <section
      id="how-it-works"
      className="py-16 lg:py-24 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="max-w-2xl">
          <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-white text-balance">
            How It Works
          </h2>
          <p className="mt-3 text-base text-slate-600 dark:text-slate-300 leading-relaxed">
            Every canvas stroke passes through a standardized four-stage computer vision and deep learning pipeline.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          {STEPS.map((item) => {
            const Icon = item.icon;
            return (
              <article
                key={item.step}
                className="group rounded-2xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-900/70 p-6 transition-all duration-150 hover:border-blue-300 dark:hover:border-blue-700 hover:bg-white dark:hover:bg-slate-900"
              >
                <div className="flex items-center justify-between mb-4">
                  <span className="font-mono tabular-nums text-sm font-semibold text-blue-600 dark:text-blue-400">
                    {item.step}
                  </span>
                  <div className="w-9 h-9 rounded-lg bg-gradient-to-br from-blue-500/10 to-purple-500/10 border border-blue-500/15 dark:border-blue-400/20 flex items-center justify-center text-blue-600 dark:text-blue-400">
                    <Icon className="w-4 h-4" />
                  </div>
                </div>
                <h3 className="font-display text-lg font-semibold text-slate-900 dark:text-white">
                  {item.title}
                </h3>
                <p className="mt-2 text-sm text-slate-600 dark:text-slate-300 leading-relaxed">
                  {item.description}
                </p>
              </article>
            );
          })}
        </div>
      </div>
    </section>
  );
}
