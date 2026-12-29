import React, { useState } from 'react';
import { Scale, Mic, ScanText, BookOpen, Cpu, Shield, LogOut, KeyRound } from 'lucide-react';
import { api, type UserPublic } from './api/client';
import { MootArenaTab } from './components/MootArenaTab';
import { ScannerAndVideoTab } from './components/ScannerAndVideoTab';
import { StatuteRagTab } from './components/StatuteRagTab';
import { TransformersAndFinetuneTab } from './components/TransformersAndFinetuneTab';
import { FacultyAdminTab } from './components/FacultyAdminTab';

type TabId = 'arena' | 'scanner' | 'rag' | 'models' | 'rbac';

const DEMO_USERS = [
  { label: 'Student Demo', email: 'student@nyayasetu.in', password: 'Student@2026', cls: 'btn-cyan' },
  { label: 'Faculty Demo', email: 'faculty@nyayasetu.in', password: 'Faculty@2026', cls: 'btn-marigold' },
  { label: 'Admin Demo', email: 'admin@nyayasetu.in', password: 'Admin@2026', cls: 'btn-neem' },
];

export const App: React.FC = () => {
  const [user, setUser] = useState<UserPublic | null>(() => api.getStoredUser());
  const [email, setEmail] = useState('student@nyayasetu.in');
  const [password, setPassword] = useState('Student@2026');
  const [authError, setAuthError] = useState<string | null>(null);
  const [authLoading, setAuthLoading] = useState(false);
  const [activeTab, setActiveTab] = useState<TabId>('arena');

  const doLogin = async (uEmail: string, uPass: string) => {
    setAuthLoading(true);
    setAuthError(null);
    try {
      const pair = await api.login(uEmail, uPass);
      setUser(pair.user);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Login failed');
    } finally {
      setAuthLoading(false);
    }
  };

  const logout = () => {
    api.setTokens(null);
    setUser(null);
  };

  return (
    <div className="hud-grid-bg" style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
      <header className="pine-header-band">
        <div className="pine-header-inner">
          <div className="brand-lockup">
            <div className="brand-orb">
              <Scale size={21} />
            </div>
            <div>
              <div className="brand-eyebrow">
                <span className="brand-eyebrow-dot" />
                Indian Moot Bench · BNS / BNSS / BSA 2023
              </div>
              <h1 className="brand-title">NyayaSetu</h1>
              <p className="brand-sub">
                Voice-Based Indian Moot-Court Mentor &amp; Statute-Grounded Research Bench
              </p>
            </div>
          </div>

          {user && (
            <div className="topbar-user-actions">
              <span className="pine-pill-meta">{user.full_name}</span>
              <span className="pine-pill-meta pine-pill-role">{user.role.toUpperCase()}</span>
              <button className="btn-hud btn-saffron" onClick={logout}>
                <LogOut size={15} /> Switch / Logout
              </button>
            </div>
          )}
        </div>
      </header>

      <main className="hud-shell" style={{ flex: 1, width: '100%' }}>
        {/* Voice & Authority Legend */}
        <div className="voice-legend">
          <span className="voice-pill"><span className="voice-dot dot-cyan" /> Advocate Submission</span>
          <span className="voice-pill"><span className="voice-dot dot-marigold" /> Court Holding (Ratio)</span>
          <span className="voice-pill"><span className="voice-dot dot-neem" /> Verified Indian Statute</span>
          <span className="voice-pill"><span className="voice-dot dot-gulmohar" /> Bench Challenge / Unverified Alert</span>
        </div>

        {!user ? (
          <div className="hud-card hud-card-accent-gulmohar auth-panel tab-stage">
            <span className="mono-tag tag-cyan">
              <KeyRound size={14} /> JWT AUTHENTICATION &amp; EVALUATOR DEMO LOGINS
            </span>
            <h2 style={{ margin: '12px 0 6px', fontFamily: 'var(--font-serif)', fontSize: '1.55rem' }}>
              Enter the Moot Courtroom
            </h2>
            <p style={{ color: 'var(--muted)', fontSize: '0.92rem', marginTop: 0 }}>
              1-click demo accounts seed automatically via Argon2 + JWT (Access + Refresh) on Auth Service.
            </p>

            <div className="auth-demo-row">
              {DEMO_USERS.map((d) => (
                <button
                  key={d.email}
                  className={`btn-hud ${d.cls}`}
                  disabled={authLoading}
                  onClick={() => {
                    setEmail(d.email);
                    setPassword(d.password);
                    doLogin(d.email, d.password);
                  }}
                >
                  {d.label}
                </button>
              ))}
            </div>

            {authError && <div className="verification-thread unverified">{authError}</div>}

            <form
              onSubmit={(e) => {
                e.preventDefault();
                doLogin(email, password);
              }}
              style={{ display: 'flex', flexDirection: 'column', gap: 10 }}
            >
              <input className="hud-input" value={email} onChange={(e) => setEmail(e.target.value)} placeholder="Email" />
              <input
                className="hud-input"
                type="password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Password"
              />
              <button className="btn-hud btn-marigold" type="submit" disabled={authLoading}>
                {authLoading ? 'Signing In...' : 'Sign In with Credentials'}
              </button>
            </form>
          </div>
        ) : (
          <>
            <nav className="hud-tabs" aria-label="Modules">
              <button
                className={`hud-tab ${activeTab === 'arena' ? 'active' : ''}`}
                onClick={() => setActiveTab('arena')}
              >
                <Mic size={16} /> Oral Moot Arena
              </button>
              <button
                className={`hud-tab ${activeTab === 'scanner' ? 'active' : ''}`}
                onClick={() => setActiveTab('scanner')}
              >
                <ScanText size={16} /> Judgment &amp; Video
              </button>
              <button
                className={`hud-tab ${activeTab === 'rag' ? 'active' : ''}`}
                onClick={() => setActiveTab('rag')}
              >
                <BookOpen size={16} /> Statute RAG
              </button>
              <button
                className={`hud-tab ${activeTab === 'models' ? 'active' : ''}`}
                onClick={() => setActiveTab('models')}
              >
                <Cpu size={16} /> Transformers &amp; QLoRA
              </button>
              <button
                className={`hud-tab ${activeTab === 'rbac' ? 'active' : ''}`}
                onClick={() => setActiveTab('rbac')}
              >
                <Shield size={16} /> Faculty &amp; Health
              </button>
            </nav>

            <div key={activeTab} className="tab-stage">
              {activeTab === 'arena' && <MootArenaTab role={user.role} />}
              {activeTab === 'scanner' && <ScannerAndVideoTab />}
              {activeTab === 'rag' && <StatuteRagTab />}
              {activeTab === 'models' && <TransformersAndFinetuneTab />}
              {activeTab === 'rbac' && <FacultyAdminTab role={user.role} />}
            </div>
          </>
        )}
      </main>

      <footer className="nyaya-footer">
        <div className="nyaya-footer-inner">
          <span>
            <strong style={{ color: 'var(--cream)' }}>NyayaSetu</strong> · Indian Legal Education AI
          </span>
          <span>Strict Citation Verification · Zero Fabricated Precedents</span>
        </div>
      </footer>
    </div>
  );
};

export default App;
