import {useState} from 'react';
import {Check, Copy, Terminal} from 'lucide-react';
import {
  FLASK_APP_PY,
  FOLDER_STRUCTURE,
  LOCAL_COMMANDS,
  REQUIREMENTS_TXT,
  TRAIN_MODEL_PY,
} from '../data/flaskSources';

type TabKey = 'commands' | 'app' | 'train' | 'structure' | 'requirements';

const TABS: {key: TabKey; label: string; content: string}[] = [
  {key: 'commands', label: 'Run Locally', content: LOCAL_COMMANDS},
  {key: 'app', label: 'app.py (Flask)', content: FLASK_APP_PY},
  {key: 'train', label: 'train_model.py (CNN)', content: TRAIN_MODEL_PY},
  {key: 'requirements', label: 'requirements.txt', content: REQUIREMENTS_TXT},
  {key: 'structure', label: 'Folder Structure', content: FOLDER_STRUCTURE},
];

export default function FlaskSetupSection() {
  const [activeTab, setActiveTab] = useState<TabKey>('commands');
  const [copied, setCopied] = useState(false);

  const currentTab = TABS.find((t) => t.key === activeTab) ?? TABS[0];

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(currentTab.content);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <section
      id="setup"
      className="py-16 lg:py-24 border-b border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950"
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
          <div className="max-w-2xl">
            <h2 className="font-display text-3xl sm:text-4xl font-bold tracking-tight text-slate-900 dark:text-white text-balance">
              Python, Flask &amp; Keras Implementation
            </h2>
            <p className="mt-2.5 text-base text-slate-600 dark:text-slate-300">
              Complete source code, Keras CNN training pipeline (<code className="font-mono text-sm text-blue-600 dark:text-blue-400">digit_model.keras</code>), folder structure, and commands to run locally.
            </p>
          </div>
          <div className="flex items-center gap-2 text-xs font-mono text-slate-500 dark:text-slate-400">
            <Terminal className="w-4 h-4 text-blue-600 dark:text-blue-400" />
            <span>flask_backend/</span>
          </div>
        </div>

        <div className="mt-8 rounded-2xl border border-slate-200 dark:border-slate-800 bg-slate-950 text-slate-100 overflow-hidden shadow-sm">
          {/* Tab Header */}
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-slate-800 bg-slate-900">
            <div className="flex flex-wrap items-center gap-1.5">
              {TABS.map((tab) => (
                <button
                  key={tab.key}
                  type="button"
                  onClick={() => {
                    setActiveTab(tab.key);
                    setCopied(false);
                  }}
                  className={`px-3 py-1.5 text-xs font-mono rounded-lg transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                    activeTab === tab.key
                      ? 'bg-blue-600 text-white font-semibold'
                      : 'text-slate-300 hover:text-white hover:bg-slate-800'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-slate-200 transition-colors cursor-pointer whitespace-nowrap shrink-0"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>Copy</span>
                </>
              )}
            </button>
          </div>

          {/* Code Display */}
          <pre className="p-5 overflow-x-auto text-xs sm:text-sm font-mono leading-relaxed text-slate-200 max-h-[440px]">
            <code>{currentTab.content}</code>
          </pre>
        </div>
      </div>
    </section>
  );
}
