import React, { useEffect, useState } from 'react';
import { LogOut, Scale } from 'lucide-react';
import { api, type CorpusStatsResponse, type UserPublic } from './api/client';
import { LandingPage } from './components/LandingPage';
import { AuthPage } from './components/AuthPage';
import { CaseFinderPage } from './components/CaseFinderPage';

export const App: React.FC = () => {
  const [user, setUser] = useState<UserPublic | null>(() => api.getStoredUser());
  const [authView, setAuthView] = useState<'landing' | 'signup' | 'login'>('landing');
  const [stats, setStats] = useState<CorpusStatsResponse | null>(null);

  useEffect(() => {
    api
      .getCorpusStats()
      .then(setStats)
      .catch(() => {
        // fallback stats displayed on landing page if backend still booting
      });
  }, []);

  const logout = () => {
    api.setTokens(null);
    setUser(null);
    setAuthView('landing');
  };

  return (
    <div className="hud-grid-bg" style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
      <header className="pine-header-band">
        <div className="pine-header-inner">
          <div
            className="brand-lockup"
            style={{ cursor: 'pointer' }}
            onClick={() => {
              if (!user) setAuthView('landing');
            }}
          >
            <div className="brand-orb">
              <Scale size={21} />
            </div>
            <div>
              <h1 className="brand-title">NyayaSetu</h1>
              <p className="brand-sub">Indian Court Case Finder · NyayaSetu Local AI &amp; Gemini</p>
            </div>
          </div>

          <div className="topbar-user-actions">
            {user ? (
              <>
                <span className="pine-pill-meta">{user.full_name}</span>
                <button className="btn-hud btn-saffron" onClick={logout}>
                  <LogOut size={15} /> Log Out
                </button>
              </>
            ) : (
              <>
                <button className="btn-hud btn-pine-ghost" onClick={() => setAuthView('login')}>
                  Log In
                </button>
                <button className="btn-hud btn-saffron" onClick={() => setAuthView('signup')}>
                  Sign Up
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      {!user && authView === 'landing' ? (
        <main style={{ flex: 1 }}>
          <LandingPage stats={stats} onGetStarted={(mode) => setAuthView(mode)} />
        </main>
      ) : !user ? (
        <main className="hud-shell" style={{ flex: 1, width: '100%' }}>
          <AuthPage
            initialMode={authView === 'login' ? 'login' : 'signup'}
            onSuccess={(u) => setUser(u)}
            onBack={() => setAuthView('landing')}
          />
        </main>
      ) : (
        <main className="hud-shell" style={{ flex: 1, width: '100%' }}>
          <CaseFinderPage stats={stats} />
        </main>
      )}

      <footer className="nyaya-footer">
        <div className="nyaya-footer-inner">
          <span>
            <strong style={{ color: 'var(--cream)' }}>NyayaSetu</strong> · Grounded Indian Legal Research
          </span>
          <span>
            {stats
              ? `${stats.total_judgments.toLocaleString()} Supreme Court Cases · ${stats.years_covered}`
              : 'Supreme Court Judgments & Indian Bare Acts'}
          </span>
        </div>
      </footer>
    </div>
  );
};

export default App;
