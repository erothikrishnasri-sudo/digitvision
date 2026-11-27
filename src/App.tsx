import {useCallback, useEffect, useState} from 'react';
import Navbar from './components/Navbar';
import HeroSection from './components/HeroSection';
import RecognitionWorkspace from './components/RecognitionWorkspace';
import HowItWorksSection from './components/HowItWorksSection';
import AboutSection from './components/AboutSection';
import FlaskSetupSection from './components/FlaskSetupSection';
import Footer from './components/Footer';
import type {ModelMetadata} from './types/prediction';

export default function App() {
  const [isDark, setIsDark] = useState<boolean>(() => {
    if (typeof window === 'undefined') return false;
    return localStorage.getItem('digitvision-theme') === 'dark';
  });
  const [modelMetadata, setModelMetadata] = useState<ModelMetadata | null>(null);
  const [sampleDigits, setSampleDigits] = useState<Record<string, number[]>>({});

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
      localStorage.setItem('digitvision-theme', 'dark');
    } else {
      root.classList.remove('dark');
      localStorage.setItem('digitvision-theme', 'light');
    }
  }, [isDark]);

  useEffect(() => {
    let active = true;
    fetch('/api/model-info')
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (!active || !data) return;
        if (data.metadata) setModelMetadata(data.metadata);
        if (data.sampleDigits) setSampleDigits(data.sampleDigits);
      })
      .catch(() => {
        // Non-blocking metadata fetch
      });
    return () => {
      active = false;
    };
  }, []);

  const scrollToSection = useCallback((sectionId: string) => {
    const el = document.getElementById(sectionId);
    if (el) {
      el.scrollIntoView({behavior: 'smooth', block: 'start'});
    }
  }, []);

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900 dark:bg-slate-950 dark:text-slate-100 transition-colors duration-150">
      <Navbar onNavigate={scrollToSection} />

      <main className="flex-1">
        <HeroSection
          onGetStarted={() => scrollToSection('recognition')}
          onViewSetup={() => scrollToSection('setup')}
          isDark={isDark}
          onToggleTheme={() => setIsDark((prev) => !prev)}
          modelMetadata={modelMetadata}
        />

        <RecognitionWorkspace
          isDark={isDark}
          onToggleTheme={() => setIsDark((prev) => !prev)}
          sampleDigits={sampleDigits}
        />

        <HowItWorksSection />

        <AboutSection />

        <FlaskSetupSection />
      </main>

      <Footer onNavigate={scrollToSection} />
    </div>
  );
}
