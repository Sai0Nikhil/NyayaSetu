import React, { useRef, useState } from 'react';
import { Mic, Square, Upload, Sparkles, ShieldCheck, AlertTriangle, Scale, BookOpen } from 'lucide-react';
import {
  api,
  type AudioEvaluationResponse,
  type RetrievedChunk,
  type TextQueryResponse,
  type UserRole,
} from '../api/client';

interface Props {
  role: UserRole;
}

const SAMPLE_PROMPTS = [
  'Whether prolonged internet suspension without publication violates Article 19(1)(a) under Anuradha Bhasin (2020)?',
  'Whether arrest without Section 35(3) BNSS notice for a 5-year cheating offence under Section 318 BNS is illegal per Arnesh Kumar?',
  'Whether an offence committed on 10 March 2023 should be prosecuted under Section 302 IPC or Section 103 BNS?',
];

export const MootArenaTab: React.FC<Props> = ({ role }) => {
  const [mootPrompt, setMootPrompt] = useState(SAMPLE_PROMPTS[0]);
  const [language, setLanguage] = useState('en');
  const [offenceDate, setOffenceDate] = useState('');

  // Oral Viva (Module 1 Audio)
  const [recording, setRecording] = useState(false);
  const [audioLoading, setAudioLoading] = useState(false);
  const [vivaResult, setVivaResult] = useState<AudioEvaluationResponse | null>(null);
  const [vivaError, setVivaError] = useState<string | null>(null);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  // Text Statute Query + Live Proof Rail
  const [question, setQuestion] = useState('');
  const [textLoading, setTextLoading] = useState(false);
  const [textResult, setTextResult] = useState<TextQueryResponse | null>(null);
  const [proofChunks, setProofChunks] = useState<RetrievedChunk[]>([]);
  const [threadChecks, setThreadChecks] = useState<
    Array<{ citation: string; verified: boolean; supportTitle?: string }>
  >([]);

  const runVerificationThread = async (textToCheck: string) => {
    const matches =
      textToCheck.match(
        /(?:Article\s+\d+[A-Za-z]?|Section\s+\d+(?:\(\d+\))?[A-Za-z]?(?:\s+(?:BNS|BNSS|BSA|IPC|CrPC|IEA))?|Maneka Gandhi|Puttaswamy|Arnesh Kumar|Bachan Singh|Lalita Kumari|Anuradha Bhasin|Kesavananda Bharati|Shreya Singhal|Sushila Aggarwal|Arjun Panditrao)/gi,
      ) || [];
    const unique = Array.from(new Set(matches.map((m) => m.trim()))).slice(0, 5);
    if (unique.length === 0) {
      setThreadChecks([]);
      return;
    }
    const checks = await Promise.all(
      unique.map(async (cit) => {
        try {
          const res = await api.verifyCitation(cit);
          return {
            citation: cit,
            verified: res.verified,
            supportTitle: res.supporting_chunks[0]?.citation_ref,
          };
        } catch {
          return { citation: cit, verified: false };
        }
      }),
    );
    setThreadChecks(checks);

    // Populate Proof Rail with grounded chunks from Module 3
    try {
      const rag = await api.queryRag({
        question: textToCheck.slice(0, 400),
        top_k: 4,
        offence_date: offenceDate || null,
        speaker_filter: 'court_and_statute',
      });
      setProofChunks(rag.retrieved_chunks);
    } catch {
      // ignore if Module 3 offline
    }
  };

  const startRecording = async () => {
    setVivaError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      rec.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: 'audio/webm' });
        await submitAudioBlob(blob, 'oral_submission.webm');
      };
      mediaRecRef.current = rec;
      rec.start();
      setRecording(true);
    } catch (err) {
      setVivaError(
        `Microphone unavailable (${err instanceof Error ? err.message : 'permission denied'}). Upload an audio clip or use the typed Statute Q&A fallback below.`,
      );
    }
  };

  const stopRecording = () => {
    mediaRecRef.current?.stop();
    setRecording(false);
  };

  const submitAudioBlob = async (blob: Blob, filename: string) => {
    setAudioLoading(true);
    setVivaError(null);
    try {
      const res = await api.submitAudioViva(blob, filename, mootPrompt, language);
      setVivaResult(res);
      await runVerificationThread(res.transcript);
    } catch (err) {
      setVivaError(err instanceof Error ? err.message : 'Audio viva failed');
    } finally {
      setAudioLoading(false);
    }
  };

  const handleAskText = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim()) return;
    setTextLoading(true);
    setVivaError(null);
    try {
      const res = await api.askText(question, language, offenceDate || undefined);
      setTextResult(res);
      await runVerificationThread(`${question} ${res.applicable_sections.join(' ')} ${res.landmark_case}`);
    } catch (err) {
      setVivaError(err instanceof Error ? err.message : 'Text mentor request failed');
    } finally {
      setTextLoading(false);
    }
  };

  return (
    <div>
      {/* Bench Prompt Banner */}
      <div className="hud-card hud-card-accent-gulmohar" style={{ marginBottom: 18 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <span className="mono-tag tag-gulmohar">
            <Scale size={14} /> BENCH PROPOSITION & CHALLENGE
          </span>
          <div style={{ display: 'flex', gap: 8, alignItems: 'center' }}>
            <select
              className="hud-select"
              style={{ width: 'auto' }}
              value={language}
              onChange={(e) => setLanguage(e.target.value)}
              aria-label="Language"
            >
              <option value="en">English (Indian Law)</option>
              <option value="hi">Hindi (हिन्दी)</option>
              <option value="ta">Tamil (தமிழ்)</option>
              <option value="te">Telugu (తెలుగు)</option>
              <option value="bn">Bengali (বাংলা)</option>
            </select>
            <input
              type="date"
              className="hud-input"
              style={{ width: 165 }}
              value={offenceDate}
              onChange={(e) => setOffenceDate(e.target.value)}
              title="Offence Date (routes < 2024-07-01 IPC vs >= BNS)"
            />
          </div>
        </div>
        <select
          className="hud-select"
          style={{ marginTop: 10 }}
          value={mootPrompt}
          onChange={(e) => setMootPrompt(e.target.value)}
        >
          {SAMPLE_PROMPTS.map((p) => (
            <option key={p} value={p}>
              {p}
            </option>
          ))}
        </select>
      </div>

      {vivaError && (
        <div className="verification-thread unverified" role="alert">
          <AlertTriangle size={16} />
          <span>{vivaError}</span>
        </div>
      )}

      <div className="arena-grid">
        {/* Left Column: Advocate Voice + Text Fallback */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          <div className="hud-card hud-card-accent-cyan">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
              <span className="mono-tag tag-cyan">ADVOCATE SUBMISSION (YOUR VOICE)</span>
              {role !== 'student' && (
                <span className="mono-tag tag-gulmohar">Student-only viva endpoint (current: {role})</span>
              )}
            </div>

            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
                {!recording ? (
                  <button
                    className="btn-hud btn-cyan"
                    onClick={startRecording}
                    disabled={audioLoading || role !== 'student'}
                  >
                    <Mic size={16} /> Speak Argument
                  </button>
                ) : (
                  <button className="btn-hud btn-gulmohar" onClick={stopRecording}>
                    <Square size={16} /> Stop & Evaluate
                  </button>
                )}

                <label className="btn-hud btn-ghost" style={{ cursor: role === 'student' ? 'pointer' : 'not-allowed' }}>
                  <Upload size={16} /> Upload Audio
                  <input
                    type="file"
                    accept="audio/*"
                    hidden
                    disabled={audioLoading || role !== 'student'}
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) submitAudioBlob(f, f.name);
                    }}
                  />
                </label>
              </div>

              <div className="waveform-bar-row" aria-hidden="true">
                {Array.from({ length: 14 }).map((_, i) => (
                  <div
                    key={i}
                    className={`waveform-bar ${recording || audioLoading ? 'active' : ''}`}
                    style={{ animationDelay: `${i * 0.06}s` }}
                  />
                ))}
              </div>
            </div>

            {audioLoading && <p style={{ color: 'var(--arc-cyan)', marginTop: 12 }}>Transcribing & scoring Indian citations...</p>}

            {vivaResult && (
              <div style={{ marginTop: 16 }}>
                <div className="paper-card advocate">
                  <strong>Live Oral Transcript:</strong>
                  <p style={{ margin: '6px 0 0' }}>{vivaResult.transcript}</p>
                </div>

                <div className="score-ring-grid">
                  <div className="metric-tile">
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Reasoning</div>
                    <div className="metric-value" style={{ color: 'var(--arc-cyan)' }}>
                      {vivaResult.reasoning_score}/10
                    </div>
                  </div>
                  <div className="metric-tile">
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>IRAC Structure</div>
                    <div className="metric-value" style={{ color: 'var(--marigold)' }}>
                      {vivaResult.structure_score}/10
                    </div>
                  </div>
                  <div className="metric-tile">
                    <div style={{ fontSize: '0.78rem', color: 'var(--text-muted)' }}>Deterministic Citations</div>
                    <div className="metric-value" style={{ color: 'var(--neem)' }}>
                      {vivaResult.citation_accuracy}/10
                    </div>
                  </div>
                </div>

                <ul style={{ marginTop: 12, paddingLeft: 18, color: '#e2e8ff' }}>
                  {vivaResult.feedback.map((fb, idx) => (
                    <li key={idx} style={{ marginBottom: 4 }}>{fb}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Typed Statute Q&A Fallback (Module 1 Text) */}
          <div className="hud-card hud-card-accent-neem">
            <span className="mono-tag tag-neem">
              <BookOpen size={14} /> MODULE 1 TEXT MENTOR (TYPED FALLBACK)
            </span>
            <form onSubmit={handleAskText} style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
              <textarea
                className="hud-textarea"
                rows={3}
                placeholder="Ask about an Indian Article, BNS/BNSS/BSA or IPC/CrPC section (e.g., Explain Section 103 BNS vs 302 IPC)..."
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
              />
              <button className="btn-hud btn-neem" type="submit" disabled={textLoading}>
                <Sparkles size={16} /> {textLoading ? 'Consulting Indian Statutes...' : 'Get Statute-Grounded Answer'}
              </button>
            </form>

            {textResult && (
              <div className="paper-card statute" style={{ marginTop: 14 }}>
                <p style={{ margin: '0 0 10px' }}>{textResult.explanation}</p>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 8 }}>
                  {textResult.applicable_sections.map((sec) => (
                    <span key={sec} className="mono-tag tag-neem" style={{ background: '#e5f9ef', color: '#065f46' }}>
                      {sec}
                    </span>
                  ))}
                </div>
                <p style={{ margin: '6px 0' }}>
                  <strong>Landmark Indian Precedent:</strong> {textResult.landmark_case}
                </p>
                <p style={{ margin: '6px 0 0', fontStyle: 'italic' }}>
                  <strong>Memory Hook:</strong> {textResult.memory_hook}
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Live Proof Rail & Signature Citation Verification Thread */}
        <div className="hud-card hud-card-accent-marigold">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
            <span className="mono-tag tag-marigold">PROOF RAIL & CITATION THREAD</span>
            <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>Court Holdings & Bare Acts</span>
          </div>

          {threadChecks.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>
              Speak an oral submission or ask a statutory question to trigger the live citation-verification thread and inspect grounded Supreme Court holdings.
            </p>
          ) : (
            <div style={{ marginBottom: 14 }}>
              {threadChecks.map((chk) => (
                <div key={chk.citation} className={`verification-thread ${chk.verified ? 'verified' : 'unverified'}`}>
                  {chk.verified ? <ShieldCheck size={16} /> : <AlertTriangle size={16} />}
                  <span>
                    <strong>{chk.citation}</strong> →{' '}
                    {chk.verified ? `Grounded in ${chk.supportTitle || 'Verified Corpus'}` : 'UNSUPPORTED IN SOURCES'}
                  </span>
                </div>
              ))}
            </div>
          )}

          <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
            {proofChunks.map((ch) => {
              const cls =
                ch.speaker_role === 'statute_provision'
                  ? 'statute'
                  : ch.speaker_role === 'counsel_submission'
                  ? 'challenge'
                  : '';
              const tagCls =
                ch.speaker_role === 'statute_provision'
                  ? 'tag-neem'
                  : ch.speaker_role === 'counsel_submission'
                  ? 'tag-gulmohar'
                  : 'tag-marigold';
              return (
                <div key={ch.chunk_id} className={`paper-card ${cls}`}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, flexWrap: 'wrap', marginBottom: 6 }}>
                    <span className={`mono-tag ${tagCls}`} style={{ background: '#141B4D' }}>
                      {ch.speaker_role.toUpperCase()}
                    </span>
                    <span className="mono-tag tag-cyan" style={{ background: '#141B4D' }}>
                      {ch.citation_ref}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.88rem' }}>{ch.text.slice(0, 280)}...</div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
