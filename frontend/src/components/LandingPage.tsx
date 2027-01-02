import React from 'react';
import { ArrowRight, CheckCircle2, Cpu, Download, FileCheck2, Scale, Sparkles } from 'lucide-react';
import type { CorpusStatsResponse } from '../api/client';

interface Props {
  stats: CorpusStatsResponse | null;
  onGetStarted: (mode: 'signup' | 'login') => void;
}

export const LandingPage: React.FC<Props> = ({ stats, onGetStarted }) => {
  const judgmentsCount = stats ? stats.total_judgments.toLocaleString() : '12,000+';
  const sectionsCount = stats ? stats.total_statute_sections.toLocaleString() : '1,867+';
  const years = stats?.years_covered || '2012–2026';

  return (
    <div className="landing-wrap">
      {/* Constitutional Pine Hero Band (NyaayAI #16352F + Adalat minimal clarity) */}
      <section className="hero-pine-band">
        <div className="hero-pine-inner">
          <div className="brand-eyebrow">
            <span className="brand-eyebrow-dot" />
            Indian Legal Research · Supreme Court &amp; BNS / IPC Archive
          </div>

          <h1 className="hero-serif-title">
            Every Indian court case, section &amp; downloadable ruling — grounded, never guessed.
          </h1>

          <p className="hero-lead">
            Describe any legal problem in plain words. Switch cleanly between{' '}
            <strong>NyayaSetu Local AI</strong> — backed by {judgmentsCount} real Supreme Court judgments
            and downloadable PDFs — and <strong>Gemini</strong> to compare verified court dossiers side by side.
          </p>

          <div className="hero-cta-row">
            <button className="btn-hud btn-saffron hero-cta-btn" onClick={() => onGetStarted('signup')}>
              Sign Up Free <ArrowRight size={16} />
            </button>
            <button className="btn-hud btn-pine-ghost hero-cta-btn" onClick={() => onGetStarted('login')}>
              Log In
            </button>
          </div>
        </div>
      </section>

      {/* Crisp Institutional Stat Strip (Adalat clean 0-shadow metric row) */}
      <section className="landing-section">
        <div className="landing-stats-grid">
          <div className="landing-stat-card">
            <div className="landing-stat-value">{judgmentsCount}+</div>
            <div className="landing-stat-label">Verified Supreme Court Judgments</div>
          </div>
          <div className="landing-stat-card">
            <div className="landing-stat-value">{years}</div>
            <div className="landing-stat-label">Judicial Years &amp; Appeal Chains</div>
          </div>
          <div className="landing-stat-card">
            <div className="landing-stat-value">{sectionsCount}</div>
            <div className="landing-stat-label">BNS / BNSS / BSA &amp; Legacy IPC Sections</div>
          </div>
          <div className="landing-stat-card">
            <div className="landing-stat-value">PDF &amp; TXT</div>
            <div className="landing-stat-label">1-Click Official Case Paper Downloads</div>
          </div>
        </div>
      </section>

      {/* Why NyayaSetu AI Beats Cloud Chatbots */}
      <section className="landing-section">
        <div className="section-head-block">
          <span className="voice-pill">
            <span className="voice-dot dot-marigold" /> Built to outperform generic cloud AI on sources
          </span>
          <h2 className="section-serif-heading">Two engines on one clean workspace.</h2>
          <p className="section-sub-copy">
            No complex menus or cluttered dashboards — sign up once, pick <strong>NyayaSetu AI</strong> or{' '}
            <strong>Gemini</strong>, enter your issue, and inspect complete court dossiers.
          </p>
        </div>

        <div className="split-2">
          <div className="hud-card hud-card-accent-neem">
            <span className="mono-tag tag-neem">
              <Cpu size={14} /> NYAYASETU LOCAL AI (OUR MODEL)
            </span>
            <h3 className="card-heading">Verified Court Dossiers &amp; Downloadable Papers</h3>
            <ul className="feature-check-list">
              <li>
                <CheckCircle2 size={16} /> Searches {judgmentsCount} indexed Supreme Court judgments + Constitution &amp; BNS/IPC Bare Acts.
              </li>
              <li>
                <CheckCircle2 size={16} /> Extracts exact Case / File Numbers, Judges, Petitioners, Opponents &amp; Counsel names.
              </li>
              <li>
                <CheckCircle2 size={16} /> Shows Lower-Court Forwardings (District → High Court → Supreme Court) &amp; years elapsed.
              </li>
              <li>
                <CheckCircle2 size={16} /> Provides instant <strong>PDF &amp; TXT download</strong> of every full judgment paper.
              </li>
            </ul>
          </div>

          <div className="hud-card hud-card-accent-cyan">
            <span className="mono-tag tag-cyan">
              <Sparkles size={14} /> GEMINI (CLOUD COMPARISON)
            </span>
            <h3 className="card-heading">General Cloud Reasoning Benchmark</h3>
            <ul className="feature-check-list">
              <li>
                <Scale size={16} /> Queries Google Gemini directly on the exact same Indian legal problem.
              </li>
              <li>
                <FileCheck2 size={16} /> Summarizes principles quickly without an indexed local Supreme Court file repository.
              </li>
              <li>
                <Download size={16} /> Contrast Gemini side-by-side against NyayaSetu&apos;s verifiable downloadable court sources.
              </li>
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
};
