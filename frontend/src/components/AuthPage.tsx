import React, { useState } from 'react';
import { ArrowLeft, KeyRound, UserPlus, LogIn } from 'lucide-react';
import { api, type UserPublic } from '../api/client';

interface Props {
  initialMode: 'signup' | 'login';
  onSuccess: (user: UserPublic) => void;
  onBack: () => void;
}

export const AuthPage: React.FC<Props> = ({ initialMode, onSuccess, onBack }) => {
  const [mode, setMode] = useState<'signup' | 'login'>(initialMode);
  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const pair =
        mode === 'signup'
          ? await api.signup(fullName, email, password)
          : await api.login(email, password);
      onSuccess(pair.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="auth-panel tab-stage">
      <button className="btn-hud btn-ghost" style={{ marginBottom: 14 }} onClick={onBack}>
        <ArrowLeft size={15} /> Back to Home
      </button>

      <div className="hud-card hud-card-accent-gulmohar">
        <span className="mono-tag tag-cyan">
          <KeyRound size={14} /> NYAYASETU ACCOUNT ACCESS
        </span>

        <h2 style={{ margin: '12px 0 6px', fontFamily: 'var(--font-serif)', fontSize: '1.6rem' }}>
          {mode === 'signup' ? 'Create Your Account' : 'Welcome Back'}
        </h2>
        <p style={{ color: 'var(--muted)', fontSize: '0.92rem', marginTop: 0 }}>
          {mode === 'signup'
            ? 'Sign up once to access NyayaSetu Local AI, downloadable court judgments, and Gemini comparison.'
            : 'Log in with your registered email and password.'}
        </p>

        {/* Clean segmented switcher */}
        <div className="hud-tabs" style={{ marginBottom: 18 }}>
          <button
            type="button"
            className={`hud-tab ${mode === 'signup' ? 'active' : ''}`}
            onClick={() => {
              setMode('signup');
              setError(null);
            }}
          >
            <UserPlus size={15} /> Sign Up
          </button>
          <button
            type="button"
            className={`hud-tab ${mode === 'login' ? 'active' : ''}`}
            onClick={() => {
              setMode('login');
              setError(null);
            }}
          >
            <LogIn size={15} /> Log In
          </button>
        </div>

        {error && <div className="verification-thread unverified">{error}</div>}

        <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          {mode === 'signup' && (
            <div>
              <label className="field-label" htmlFor="auth-fullname">
                Full Name
              </label>
              <input
                id="auth-fullname"
                className="hud-input"
                required
                minLength={2}
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="e.g., Sai Nikhil"
                autoComplete="name"
              />
            </div>
          )}

          <div>
            <label className="field-label" htmlFor="auth-email">
              Email Address
            </label>
            <input
              id="auth-email"
              className="hud-input"
              type="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@example.com"
              autoComplete="email"
            />
          </div>

          <div>
            <label className="field-label" htmlFor="auth-password">
              Password {mode === 'signup' && <span style={{ color: 'var(--muted)' }}>(min 6 chars)</span>}
            </label>
            <input
              id="auth-password"
              className="hud-input"
              type="password"
              required
              minLength={mode === 'signup' ? 6 : 4}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              autoComplete={mode === 'signup' ? 'new-password' : 'current-password'}
            />
          </div>

          <button className="btn-hud btn-marigold" type="submit" disabled={loading} style={{ marginTop: 4 }}>
            {loading
              ? 'Please wait...'
              : mode === 'signup'
              ? 'Create Account & Continue'
              : 'Log In to NyayaSetu'}
          </button>
        </form>
      </div>
    </div>
  );
};
