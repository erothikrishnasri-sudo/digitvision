interface FooterProps {
  onNavigate: (sectionId: string) => void;
}

export default function Footer({onNavigate}: FooterProps) {
  return (
    <footer className="bg-slate-50 dark:bg-slate-950 py-10">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6 pb-8 border-b border-slate-200 dark:border-slate-800">
          <div>
            <p className="font-display text-base font-bold text-slate-900 dark:text-white">
              Handwritten Digit Recognition System
            </p>
            <p className="mt-1 text-xs text-slate-500 dark:text-slate-400">
              AI &amp; Deep Learning Academic Demonstration · MNIST Convolutional Neural Network
            </p>
          </div>

          <nav aria-label="Footer navigation" className="flex flex-wrap items-center gap-6 text-xs font-medium text-slate-600 dark:text-slate-300">
            <a
              href="#home"
              onClick={(e) => {
                e.preventDefault();
                onNavigate('home');
              }}
              className="hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
            >
              Home
            </a>
            <a
              href="#recognition"
              onClick={(e) => {
                e.preventDefault();
                onNavigate('recognition');
              }}
              className="hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
            >
              Recognition
            </a>
            <a
              href="#how-it-works"
              onClick={(e) => {
                e.preventDefault();
                onNavigate('how-it-works');
              }}
              className="hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
            >
              How It Works
            </a>
            <a
              href="#about"
              onClick={(e) => {
                e.preventDefault();
                onNavigate('about');
              }}
              className="hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
            >
              About
            </a>
            <a
              href="#setup"
              onClick={(e) => {
                e.preventDefault();
                onNavigate('setup');
              }}
              className="hover:text-blue-600 dark:hover:text-blue-400 transition-colors"
            >
              Source &amp; Setup
            </a>
          </nav>
        </div>

        <div className="pt-6 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-slate-500 dark:text-slate-400">
          <p>
            Technologies: HTML5 · CSS3 · JavaScript · React · Tailwind CSS · Python · Flask · TensorFlow / Keras · CNN · MNIST · NumPy · OpenCV
          </p>
          <p className="shrink-0">2026 DigitVision ML Project</p>
        </div>
      </div>
    </footer>
  );
}
