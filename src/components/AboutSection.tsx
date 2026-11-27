import {useState} from 'react';
import {Building2, FileText, Landmark, Mail} from 'lucide-react';

const APPLICATIONS = [
  {
    title: 'Bank Cheque Processing',
    description:
      'Automatically reads handwritten courtesy amounts and account numbers on cheques to speed up clearing workflows.',
    icon: Landmark,
  },
  {
    title: 'Postal Services',
    description:
      'Extracts handwritten ZIP and postal codes on envelopes for high-speed automated mail routing and sorting.',
    icon: Mail,
  },
  {
    title: 'Document Digitization',
    description:
      'Converts legacy paper ledgers, archival logs, and handwritten forms into structured searchable digital archives.',
    icon: FileText,
  },
  {
    title: 'Automated Data Entry',
    description:
      'Eliminates manual transcription bottlenecks in healthcare intake forms, university exams, and tax filings.',
    icon: Building2,
  },
];

export default function AboutSection() {
  const [imgError, setImgError] = useState(false);

  return (
    <section
      id="about"
      className="py-16 lg:py-24 border-b border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-stretch">
          {/* Left Visual Column */}
          <div className="lg:col-span-5 flex">
            <div className="w-full rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 overflow-hidden shadow-sm">
              {!imgError ? (
                <img
                  src="/src/assets/images/about_ocr_applications_1795761782529.jpg"
                  alt="Optical digit recognition scanning handwritten numbers on bank cheques, postal mail, and archival records"
                  referrerPolicy="no-referrer"
                  onError={() => setImgError(true)}
                  className="w-full h-full min-h-[280px] object-cover"
                />
              ) : (
                <div className="w-full h-full min-h-[280px] flex flex-col items-center justify-center p-8 bg-gradient-to-br from-blue-50 via-white to-purple-50 dark:from-slate-900 dark:via-slate-900 dark:to-purple-950 text-center">
                  <p className="font-display text-2xl font-bold text-slate-900 dark:text-white">
                    Optical Digit Intelligence
                  </p>
                  <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
                    Cheques · Postal Codes · Archival Ledgers · Automated Forms
                  </p>
                </div>
              )}
            </div>
          </div>

          {/* Right Explanatory Content */}
          <div className="lg:col-span-7 flex flex-col justify-center">
            <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-white text-balance">
              About Handwritten Digit Recognition
            </h2>

            <div className="mt-5 space-y-4 text-sm sm:text-base text-slate-600 dark:text-slate-300 leading-relaxed">
              <p>
                <strong className="font-semibold text-slate-900 dark:text-white">
                  What it is:
                </strong>{' '}
                Handwritten digit recognition is a core computer vision task where machines interpret human penmanship and classify handwritten numerals (0–9) from raw pixel grids despite variations in stroke thickness, slant, and style.
              </p>
              <p>
                <strong className="font-semibold text-slate-900 dark:text-white">
                  How AI &amp; CNNs solve it:
                </strong>{' '}
                Unlike traditional rule-based heuristics or flat pixel classifiers, Convolutional Neural Networks (CNNs) apply learnable 2D filters across the 28×28 image. Early convolutional layers detect edges and curves, MaxPooling layers build spatial shift-invariance, Dropout layers prevent overfitting, and Dense Softmax layers map combined features to calibrated digit probabilities.
              </p>
            </div>

            {/* Real-World Applications */}
            <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 gap-4">
              {APPLICATIONS.map((app) => {
                const Icon = app.icon;
                return (
                  <div
                    key={app.title}
                    className="rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900 p-4"
                  >
                    <div className="flex items-center gap-2.5">
                      <div className="w-8 h-8 rounded-lg bg-blue-50 dark:bg-blue-950/60 text-blue-600 dark:text-blue-400 flex items-center justify-center shrink-0">
                        <Icon className="w-4 h-4" />
                      </div>
                      <h3 className="font-display text-sm font-semibold text-slate-900 dark:text-white">
                        {app.title}
                      </h3>
                    </div>
                    <p className="mt-2 text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                      {app.description}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
