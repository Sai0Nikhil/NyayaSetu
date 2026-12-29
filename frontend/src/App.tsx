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
    <div className="hud-grid-bg" style={{ minHeight: '100vh' }}>
      <div className="hud-shell">
        <header className="hud-topbar">
          <div className="brand-lockup">
            <div className="brand-orb">
              <Scale size={22} />
            </div>
            <div>
              <h1 className="brand-title">NYAYASETU COMMAND HUD</h1>
              <p className="brand-sub">
                Voice-Based Indian Moot-Court Mentor · BNS/BNSS/BSA &amp; Supreme Court Grounded
              </p>
            </div>
          </div>

          {user && (
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <span className="mono-tag tag-cyan">{user.full_name}</span>
              <span className="mono-tag tag-marigold">ROLE: {user.role.toUpperCase()}</span>
              <button className="btn-hud btn-ghost" onClick={logout}>
                <LogOut size={15} /> Switch / Logout
              </button>
            </div>
          )}
        </header>

        {/* Color = Legal Voice Legend */}
        <div className="voice-legend">
          <span className="voice-pill"><span className="voice-dot dot-cyan" /> Arc Cyan = Advocate (You)</span>
          <span className="voice-pill"><span className="voice-dot dot-marigold" /> Marigold = Court Holding (Ratio)</span>
          <span className="voice-pill"><span className="voice-dot dot-neem" /> Neem = Verified Indian Statute</span>
          <span className="voice-pill"><span className="voice-dot dot-gulmohar" /> Gulmohar = Bench Challenge / Counsel / Unsupported Alert</span>
        </div>

        {!user ? (
          <div className="hud-card hud-card-accent-cyan" style={{ maxWidth: 580, margin: '36px auto' }}>
            <span className="mono-tag tag-cyan">
              <KeyRound size={14} /> JWT AUTHENTICATION &amp; EVALUATOR DEMO LOGINS
            </span>
            <h2 style={{ margin: '12px 0 6px' }}>Enter the Moot Courtroom</h2>
            <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem', marginTop: 0 }}>
              1-click demo accounts seed automatically via Argon2 + JWT (Access + Refresh) on Auth Service.
            </p>

            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, margin: '14px 0 18px' }}>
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
                <Mic size={16} /> Oral Moot Arena (M1)
              </button>
              <button
                className={`hud-tab ${activeTab === 'scanner' ? 'active' : ''}`}
                onClick={() => setActiveTab('scanner')}
              >
                <ScanText size={16} /> Judgment Scanner &amp; Video (M1)
              </button>
              <button
                className={`hud-tab ${activeTab === 'rag' ? 'active' : ''}`}
                onClick={() => setActiveTab('rag')}
              >
                <BookOpen size={16} /> Statute-Grounded RAG (M3)
              </button>
              <button
                className={`hud-tab ${activeTab === 'models' ? 'active' : ''}`}
                onClick={() => setActiveTab('models')}
              >
                <Cpu size={16} /> Custom Transformers &amp; QLoRA (M2/M4)
              </button>
              <button
                className={`hud-tab ${activeTab === 'rbac' ? 'active' : ''}`}
                onClick={() => setActiveTab('rbac')}
              >
                <Shield size={16} /> Faculty / Admin &amp; Health
              </button>
            </nav>

            {activeTab === 'arena' && <MootArenaTab role={user.role} />}
            {activeTab === 'scanner' && <ScannerAndVideoTab />}
            {activeTab === 'rag' && <StatuteRagTab />}
            {activeTab === 'models' && <TransformersAndFinetuneTab />}
            {activeTab === 'rbac' && <FacultyAdminTab role={user.role} />}
          </>
        )}
      </div>
    </div>
  );
};

export default App;
