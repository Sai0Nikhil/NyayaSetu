import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Calendar,
  Cpu,
  Download,
  FileText,
  Gavel,
  Mic,
  Search,
  Sparkles,
  Square,
  Upload,
  Users,
  Volume2,
} from 'lucide-react';
import { api, type CaseSearchResponse, type CorpusStatsResponse } from '../api/client';
import { CaseChronologyTree } from './CaseChronologyTree';

interface Props {
  stats: CorpusStatsResponse | null;
}

const EXAMPLE_PROBLEMS = [
  'Police arrested a person without notice in a Section 498A IPC / Section 85 BNS matrimonial dispute.',
  'Landlord and tenant dispute over lease agreement and eviction.',
  'Municipal property tax deduction claim under Income Tax Act.',
  'Government ordered prolonged internet shutdown violating freedom of speech Article 19(1)(a).',
  'Right to privacy fundamental right violation under Article 21.',
];

export const CaseFinderPage: React.FC<Props> = ({ stats }) => {
  const [engine, setEngine] = useState<'nyayasetu' | 'gemini'>('nyayasetu');
  const [query, setQuery] = useState(EXAMPLE_PROBLEMS[0]);
  const [geminiKey, setGeminiKey] = useState('');
  const [loading, setLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CaseSearchResponse | null>(null);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    return () => {
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  const toggleReadAloud = (id: string, text: string) => {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      setError('Read Aloud is not supported in this browser.');
      return;
    }
    const synth = window.speechSynthesis;
    if (speakingId === id) {
      synth.cancel();
      setSpeakingId(null);
      return;
    }
    synth.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    const voices = synth.getVoices();
    const inVoice = voices.find((v) => v.lang.toLowerCase().startsWith('en-in')) || voices.find((v) => v.lang.toLowerCase().startsWith('en'));
    if (inVoice) utter.voice = inVoice;
    utter.lang = inVoice?.lang || 'en-IN';
    utter.rate = 0.98;
    utter.onend = () => setSpeakingId((cur) => (cur === id ? null : cur));
    utter.onerror = () => setSpeakingId((cur) => (cur === id ? null : cur));
    setSpeakingId(id);
    synth.speak(utter);
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    setVoiceStatus(null);
    try {
      const res =
        engine === 'nyayasetu'
          ? await api.searchNyayaSetu(query, 6)
          : await api.searchGemini(query, geminiKey, 5);
      setResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Search failed');
    } finally {
      setLoading(false);
    }
  };

  const sendAudioToBackend = async (blob: Blob, filename: string) => {
    setLoading(true);
    setError(null);
    setVoiceStatus('Processing voice on backend & searching Indian court files...');
    try {
      const res = await api.searchVoice(blob, filename, engine, geminiKey, 6);
      if (res.transcript) {
        setQuery(res.transcript);
      }
      setResult(res);
      setVoiceStatus(null);
    } catch (err) {
      setVoiceStatus(null);
      setError(err instanceof Error ? err.message : 'Backend voice search failed');
    } finally {
      setLoading(false);
    }
  };

  const startVoiceRecording = async () => {
    setError(null);
    setVoiceStatus(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const rec = new MediaRecorder(stream);
      chunksRef.current = [];
      rec.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      rec.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: rec.mimeType || 'audio/webm' });
        await sendAudioToBackend(blob, 'voice_query.webm');
      };
      recorderRef.current = rec;
      rec.start();
      setRecording(true);
    } catch (err) {
      setError(
        `Microphone unavailable (${err instanceof Error ? err.message : 'permission denied'}). You can upload an audio clip or type your query.`,
      );
    }
  };

  const stopVoiceRecording = () => {
    recorderRef.current?.stop();
    setRecording(false);
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* ONLY TWO SWITCHABLE MODE BUTTONS AT THE VERY TOP */}
      <div className="engine-switcher-card hud-card">
        <div className="engine-switcher-header">
          <div>
            <span className="voice-pill">
              <span className="voice-dot dot-marigold" /> Select AI Engine
            </span>
            <h2 className="finder-heading">Ask Your Legal Problem or Case Question</h2>
          </div>
          {stats && (
            <span className="mono-tag tag-neem">
              {stats.total_judgments.toLocaleString()} Court Files Ready
            </span>
          )}
        </div>

        <div className="engine-toggle-bar" role="tablist" aria-label="AI Engine Selector">
          <button
            type="button"
            role="tab"
            aria-selected={engine === 'nyayasetu'}
            className={`engine-btn ${engine === 'nyayasetu' ? 'active-nyaya' : ''}`}
            onClick={() => {
              setEngine('nyayasetu');
              setError(null);
            }}
          >
            <Cpu size={18} />
            <div className="engine-btn-text">
              <strong>NyayaSetu Local AI</strong>
              <span>Our AI · Downloadable SC Judgments &amp; Bare Acts</span>
            </div>
          </button>

          <button
            type="button"
            role="tab"
            aria-selected={engine === 'gemini'}
            className={`engine-btn ${engine === 'gemini' ? 'active-gemini' : ''}`}
            onClick={() => {
              setEngine('gemini');
              setError(null);
            }}
          >
            <Sparkles size={18} />
            <div className="engine-btn-text">
              <strong>Gemini</strong>
              <span>Cloud AI · General Legal Comparison</span>
            </div>
          </button>
        </div>

        <form onSubmit={handleSearch} style={{ display: 'flex', flexDirection: 'column', gap: 12, marginTop: 14 }}>
          <div className="prompt-box-wrap">
            <textarea
              className="hud-textarea"
              rows={3}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Describe your legal issue, section number, offence, dispute, or precedent you need — or use the voice recorder below..."
            />
          </div>

          <div className="example-chips-row">
            {EXAMPLE_PROBLEMS.map((sample, idx) => (
              <button
                key={idx}
                type="button"
                className="example-chip"
                onClick={() => setQuery(sample)}
              >
                {sample.slice(0, 52)}...
              </button>
            ))}
          </div>

          {engine === 'gemini' && !stats?.gemini_configured && (
            <div>
              <label className="field-label" htmlFor="gemini-key-input">
                Gemini API Key (server <code>.env</code> has no <code>GEMINI_API_KEY</code> set — paste yours to test Gemini)
              </label>
              <input
                id="gemini-key-input"
                type="password"
                className="hud-input"
                value={geminiKey}
                onChange={(e) => setGeminiKey(e.target.value)}
                placeholder="AIza..."
              />
            </div>
          )}

          <div className="finder-action-bar">
            <div className="finder-primary-actions">
              <button
                className={`btn-hud ${engine === 'nyayasetu' ? 'btn-neem' : 'btn-cyan'}`}
                type="submit"
                disabled={loading || recording}
              >
                <Search size={16} />
                {loading
                  ? voiceStatus
                    ? 'Processing Voice...'
                    : engine === 'nyayasetu'
                    ? 'Searching 7,140+ Indian Court Files...'
                    : 'Querying Gemini Cloud...'
                  : engine === 'nyayasetu'
                  ? 'Find Cases with NyayaSetu AI'
                  : 'Ask Gemini'}
              </button>

              {!recording ? (
                <button
                  type="button"
                  className="btn-hud btn-marigold"
                  onClick={startVoiceRecording}
                  disabled={loading}
                  title="Record spoken legal question and process cleanly on backend"
                >
                  <Mic size={16} /> Record Voice
                </button>
              ) : (
                <button
                  type="button"
                  className="btn-hud btn-gulmohar voice-recording-pulse"
                  onClick={stopVoiceRecording}
                >
                  <Square size={15} /> Stop &amp; Search
                </button>
              )}

              <label
                className="btn-hud btn-ghost"
                style={{ cursor: loading || recording ? 'not-allowed' : 'pointer', opacity: loading || recording ? 0.55 : 1 }}
                title="Upload an audio question (.wav, .mp3, .webm)"
              >
                <Upload size={15} /> Audio File
                <input
                  type="file"
                  accept="audio/*"
                  hidden
                  disabled={loading || recording}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) sendAudioToBackend(f, f.name);
                    e.target.value = '';
                  }}
                />
              </label>
            </div>

            <span style={{ fontSize: '0.82rem', color: 'var(--muted)' }}>
              {recording
                ? 'Listening... click Stop & Search to ingest on backend.'
                : voiceStatus ||
                  (engine === 'nyayasetu'
                    ? 'File Numbers, Judges, Lawyers, Years, Forwardings, Holdings & PDFs'
                    : 'Gemini parametric comparison')}
            </span>
          </div>
        </form>
      </div>

      {error && <div className="verification-thread unverified">{error}</div>}

      {result && (
        <div className="tab-stage" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
          {/* Grounding & Source Summary Banner */}
          <div className={`hud-card ${result.engine === 'nyayasetu' ? 'hud-card-accent-neem' : 'hud-card-accent-cyan'}`}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
              <span className={`mono-tag ${result.engine === 'nyayasetu' ? 'tag-neem' : 'tag-cyan'}`}>
                {result.engine === 'nyayasetu' ? 'NYAYASETU LOCAL AI DOSSIER' : 'GEMINI CLOUD RESPONSE'}
              </span>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
                <span className="mono-tag tag-marigold">
                  Sources Searched: {result.total_sources_searched.toLocaleString()}
                </span>
                <span className="mono-tag tag-neem">
                  Downloadable Case Files: {result.downloadable_papers_count}
                </span>
                <span className="mono-tag tag-cyan">{result.latency_ms} ms</span>
                <button
                  type="button"
                  className={`btn-hud btn-read-aloud ${speakingId === 'summary' ? 'btn-gulmohar' : 'btn-ghost'}`}
                  onClick={() =>
                    toggleReadAloud(
                      'summary',
                      `${result.analysis}. Applicable sections: ${result.applicable_sections.slice(0, 6).join(', ')}.`,
                    )
                  }
                >
                  {speakingId === 'summary' ? <Square size={14} /> : <Volume2 size={14} />}
                  {speakingId === 'summary' ? 'Stop Reading' : 'Read Aloud'}
                </button>
              </div>
            </div>

            {result.notice && (
              <div className="verification-thread verified" style={{ marginBottom: 12 }}>
                {result.notice}
              </div>
            )}

            <div className="paper-card statute">
              <p style={{ margin: 0 }}>{result.analysis}</p>
            </div>

            {result.applicable_sections.length > 0 && (
              <div style={{ marginTop: 14 }}>
                <div style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--muted)', marginBottom: 6 }}>
                  Applicable Sections &amp; Provisions
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                  {result.applicable_sections.map((sec) => (
                    <span key={sec} className="mono-tag tag-marigold">
                      {sec}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Bare Act Provision Details (from Local Statute DB) */}
          {result.statutes.length > 0 && (
            <div className="hud-card hud-card-accent-marigold">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
                <span className="mono-tag tag-marigold">
                  <BookOpen size={14} /> APPLICABLE INDIAN STATUTES ({result.statutes.length})
                </span>
                <button
                  type="button"
                  className={`btn-hud btn-read-aloud ${speakingId === 'statutes-all' ? 'btn-gulmohar' : 'btn-ghost'}`}
                  onClick={() =>
                    toggleReadAloud(
                      'statutes-all',
                      result.statutes.map((s) => `${s.section}. ${s.title}. ${s.summary}`).join(' '),
                    )
                  }
                >
                  {speakingId === 'statutes-all' ? <Square size={14} /> : <Volume2 size={14} />}
                  {speakingId === 'statutes-all' ? 'Stop Reading' : 'Read All Statutes'}
                </button>
              </div>
              <div className="statutes-grid" style={{ marginTop: 12 }}>
                {result.statutes.map((st, idx) => {
                  const stSpeakId = `statute-${idx}`;
                  return (
                    <div key={idx} className="metric-tile">
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
                        <strong style={{ fontSize: '0.94rem' }}>{st.section}</strong>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <span className="mono-tag tag-cyan">{st.era}</span>
                          <button
                            type="button"
                            className={`btn-hud btn-read-aloud ${speakingId === stSpeakId ? 'btn-gulmohar' : 'btn-ghost'}`}
                            onClick={() => toggleReadAloud(stSpeakId, `${st.section}. ${st.title}. ${st.summary}`)}
                          >
                            {speakingId === stSpeakId ? <Square size={13} /> : <Volume2 size={13} />}
                            {speakingId === stSpeakId ? 'Stop' : 'Read Aloud'}
                          </button>
                        </div>
                      </div>
                      <div style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--maroon)', marginBottom: 4 }}>
                        {st.title} — {st.act_name}
                      </div>
                      <div style={{ fontSize: '0.86rem', color: 'var(--ink)', lineHeight: 1.5 }}>{st.summary}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* Matched Court Cases & Downloadable Papers */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8 }}>
              <h3 style={{ margin: 0, fontFamily: 'var(--font-serif)', fontSize: '1.35rem' }}>
                Court Case Dossiers &amp; Rulings ({result.cases.length})
              </h3>
              <span style={{ fontSize: '0.84rem', color: 'var(--muted)' }}>
                Click Read Aloud or Download PDF / TXT on any NyayaSetu case.
              </span>
            </div>

            {result.cases.map((c) => {
              const caseSpeakId = `case-${c.case_id}`;
              const caseSpeechText = [
                c.case_title,
                c.file_number ? `File number ${c.file_number}` : '',
                c.court,
                c.judgment_year ? `Year ${c.judgment_year}` : '',
                c.judge ? `Judge: ${c.judge}` : '',
                c.forwardings ? `Appeal history: ${c.forwardings}` : '',
                `Court holding: ${c.holdings}`,
              ]
                .filter(Boolean)
                .join('. ');
              return (
              <article key={c.case_id} className="hud-card dossier-card">
                <div className="dossier-header">
                  <div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
                      {c.file_number && <span className="mono-tag tag-cyan">{c.file_number}</span>}
                      <span className="mono-tag tag-marigold">{c.court}</span>
                      {c.judgment_year && (
                        <span className="mono-tag tag-neem">
                          <Calendar size={12} /> Year: {c.judgment_year}
                          {c.years_elapsed ? ` (${c.years_elapsed} yrs span)` : ''}
                        </span>
                      )}
                    </div>
                    <h4 className="dossier-title">{c.case_title}</h4>
                  </div>

                  <div className="dossier-download-group">
                    <button
                      type="button"
                      className={`btn-hud btn-read-aloud ${speakingId === caseSpeakId ? 'btn-gulmohar' : 'btn-ghost'}`}
                      onClick={() => toggleReadAloud(caseSpeakId, caseSpeechText)}
                    >
                      {speakingId === caseSpeakId ? <Square size={14} /> : <Volume2 size={14} />}
                      {speakingId === caseSpeakId ? 'Stop Reading' : 'Read Aloud'}
                    </button>
                    {c.download_pdf_url ? (
                      <a
                        className="btn-hud btn-marigold"
                        href={c.download_pdf_url}
                        download
                      >
                        <Download size={15} /> Download PDF
                      </a>
                    ) : (
                      <span className="mono-tag tag-gulmohar">No downloadable PDF</span>
                    )}
                    {c.download_txt_url && (
                      <a
                        className="btn-hud btn-ghost"
                        href={c.download_txt_url}
                        download
                      >
                        <FileText size={15} /> Download TXT
                      </a>
                    )}
                  </div>
                </div>

                <div className="dossier-meta-grid">
                  <div className="dossier-meta-item">
                    <span className="dossier-meta-label">
                      <Gavel size={13} /> Hon&apos;ble Judge(s)
                    </span>
                    <span className="dossier-meta-val">{c.judge || 'See full judgment text'}</span>
                  </div>

                  <div className="dossier-meta-item">
                    <span className="dossier-meta-label">
                      <Calendar size={13} /> Case Years / Timeline
                    </span>
                    <span className="dossier-meta-val">{c.timeline || (c.judgment_year ? String(c.judgment_year) : 'See judgment text')}</span>
                  </div>

                  <div className="dossier-meta-item">
                    <span className="dossier-meta-label">
                      <Users size={13} /> Filed By (Petitioner) &amp; Lawyers
                    </span>
                    <span className="dossier-meta-val">
                      {c.petitioner ? <strong>{c.petitioner}</strong> : null}
                      {c.petitioner && c.petitioner_counsel ? ' · Counsel: ' : null}
                      {!c.petitioner && c.petitioner_counsel ? `Counsel: ${c.petitioner_counsel}` : c.petitioner_counsel || (!c.petitioner ? 'See judgment header' : '')}
                    </span>
                  </div>

                  <div className="dossier-meta-item">
                    <span className="dossier-meta-label">
                      <Users size={13} /> Opponent (Respondent) &amp; Lawyers
                    </span>
                    <span className="dossier-meta-val">
                      {c.respondent ? <strong>{c.respondent}</strong> : null}
                      {c.respondent && c.respondent_counsel ? ' · Counsel: ' : null}
                      {!c.respondent && c.respondent_counsel ? `Counsel: ${c.respondent_counsel}` : c.respondent_counsel || (!c.respondent ? 'See judgment header' : '')}
                    </span>
                  </div>
                </div>

                {c.forwardings && (
                  <div className="dossier-forwarding">
                    <strong>Lower-Court Forwardings / Appeal History:</strong> {c.forwardings}
                  </div>
                )}

                {c.chronology && c.chronology.length > 0 && (
                  <CaseChronologyTree steps={c.chronology} court={c.court} />
                )}

                <div className="paper-card" style={{ marginTop: 12 }}>
                  <strong>Court Holdings &amp; Ratio:</strong>
                  <p style={{ margin: '6px 0 0' }}>{c.holdings}</p>
                </div>

                {c.sections_cited.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }}>
                    {c.sections_cited.map((sec) => (
                      <span key={sec} className="mono-tag tag-neem">
                        {sec}
                      </span>
                    ))}
                  </div>
                )}
              </article>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
