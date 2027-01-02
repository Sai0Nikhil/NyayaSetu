import React, { useEffect, useRef, useState } from 'react';
import {
  BookOpen,
  Calendar,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  FileText,
  Gavel,
  GitBranch,
  MessageSquarePlus,
  Mic,
  PhoneCall,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  Users,
  Volume2,
  X,
} from 'lucide-react';
import {
  api,
  type CaseSearchResponse,
  type CorpusStatsResponse,
  type CourtCaseDossier,
  type StatuteMatch,
} from '../api/client';
import { CaseChronologyTree } from './CaseChronologyTree';

interface Props {
  stats: CorpusStatsResponse | null;
}

const EXAMPLE_PROBLEMS = [
  'Police arrested a person without notice in a Section 498A IPC / Section 85 BNS matrimonial dispute.',
  'Builder delayed flat handover for 3 years refund and compensation under Consumer Protection Act.',
  'Police caught me without driving license and asked Rs 2000 cash on spot without challan receipt.',
  'Government ordered prolonged internet shutdown violating freedom of speech Article 19(1)(a).',
  'Right to privacy fundamental right violation under Article 21.',
];

export const CaseFinderPage: React.FC<Props> = ({ stats }) => {
  const [engine, setEngine] = useState<'nyayasetu' | 'gemini'>('nyayasetu');
  const [query, setQuery] = useState(EXAMPLE_PROBLEMS[0]);
  const [voiceLang, setVoiceLang] = useState<'auto' | 'te' | 'hi' | 'en'>('auto');
  const [ttsLang, setTtsLang] = useState<'en' | 'te' | 'hi'>('en');
  const [courtFilter, setCourtFilter] = useState<'all' | 'supreme_court' | 'high_court'>('all');
  const [stateFilter, setStateFilter] = useState<string>('all');
  const [geminiKey, setGeminiKey] = useState('');
  const [loading, setLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState<string | null>(null);
  const [ttsStatus, setTtsStatus] = useState<string | null>(null);
  const [copiedCiteId, setCopiedCiteId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<CaseSearchResponse | null>(null);
  const [showLegalDetails, setShowLegalDetails] = useState(false);
  const [followUpText, setFollowUpText] = useState('');
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [loadingTtsId, setLoadingTtsId] = useState<string | null>(null);
  const [inspectorCase, setInspectorCase] = useState<CourtCaseDossier | null>(null);
  const [inspectorStatutes, setInspectorStatutes] = useState<{ query: string; items: StatuteMatch[] } | null>(null);
  const [inspectorLoading, setInspectorLoading] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const resultCacheRef = useRef<Record<string, CaseSearchResponse>>({});
  const searchSeqRef = useRef(0);
  const geminiInputRef = useRef<HTMLInputElement | null>(null);

  const closeInspector = () => {
    setInspectorCase(null);
    setInspectorStatutes(null);
    setInspectorLoading(false);
  };

  const openLinkedCase = async (caseId: string) => {
    setInspectorStatutes(null);
    setInspectorLoading(true);
    try {
      const dossier = await api.getCaseById(caseId);
      setInspectorCase(dossier);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load cited case dossier');
    } finally {
      setInspectorLoading(false);
    }
  };

  const openStatuteLookup = async (sectionLabel: string) => {
    setInspectorCase(null);
    setInspectorLoading(true);
    try {
      const items = await api.lookupStatutes(sectionLabel, 4);
      setInspectorStatutes({ query: sectionLabel, items });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to load Bare Act text');
    } finally {
      setInspectorLoading(false);
    }
  };

  const stopActiveSpeech = () => {
    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      audioPlayerRef.current.src = '';
      audioPlayerRef.current = null;
    }
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingId(null);
    setLoadingTtsId(null);
    setTtsStatus(null);
  };

  useEffect(() => {
    return () => {
      stopActiveSpeech();
    };
  }, []);

  const toggleReadAloud = async (id: string, text: string, overrideLang?: 'en' | 'te' | 'hi') => {
    const activeLang = overrideLang || ttsLang;
    if (speakingId === id || loadingTtsId === id) {
      stopActiveSpeech();
      return;
    }
    stopActiveSpeech();
    setLoadingTtsId(id);

    try {
      const { blob, provider, translatedText } = await api.synthesizeTTS(text, activeLang, 'auto');
      const url = URL.createObjectURL(blob);
      audioUrlRef.current = url;
      const audio = new Audio(url);
      audioPlayerRef.current = audio;
      setLoadingTtsId(null);
      setSpeakingId(id);
      const langLabel = activeLang === 'te' ? 'తెలుగు (Telugu)' : activeLang === 'hi' ? 'हिन्दी (Hindi)' : 'English (IN)';
      const snippet = translatedText ? ` · "${translatedText.slice(0, 90)}${translatedText.length > 90 ? '…' : ''}"` : '';
      setTtsStatus(`Reading in ${langLabel} via ${provider}${snippet}`);

      audio.onended = () => {
        setSpeakingId((cur) => (cur === id ? null : cur));
        setTtsStatus(null);
      };
      audio.onerror = () => {
        setSpeakingId((cur) => (cur === id ? null : cur));
        setTtsStatus(null);
      };
      await audio.play();
      return;
    } catch {
      // Fall back to browser SpeechSynthesis if backend TTS audio playback cannot start
      setLoadingTtsId(null);
    }

    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      setError('Read Aloud audio could not be started in this browser.');
      return;
    }
    const synth = window.speechSynthesis;
    const utter = new SpeechSynthesisUtterance(text);
    const voices = synth.getVoices();
    const langPrefix = activeLang === 'te' ? 'te' : activeLang === 'hi' ? 'hi' : 'en-in';
    const matchedVoice =
      voices.find((v) => v.lang.toLowerCase().startsWith(langPrefix)) ||
      (activeLang === 'en' ? voices.find((v) => v.lang.toLowerCase().startsWith('en')) : undefined);
    if (matchedVoice) utter.voice = matchedVoice;
    utter.lang = matchedVoice?.lang || (activeLang === 'te' ? 'te-IN' : activeLang === 'hi' ? 'hi-IN' : 'en-IN');
    utter.rate = 0.98;
    utter.onend = () => {
      setSpeakingId((cur) => (cur === id ? null : cur));
      setTtsStatus(null);
    };
    utter.onerror = () => {
      setSpeakingId((cur) => (cur === id ? null : cur));
      setTtsStatus(null);
    };
    setSpeakingId(id);
    synth.speak(utter);
  };

  const buildCacheKey = (
    targetEngine: 'nyayasetu' | 'gemini',
    targetQuery: string,
    targetCourt: 'all' | 'supreme_court' | 'high_court',
    targetState: string,
    targetLang: 'auto' | 'te' | 'hi' | 'en',
  ) =>
    targetEngine === 'gemini'
      ? `gemini|${targetQuery.trim()}|${targetLang}`
      : `nyayasetu|${targetQuery.trim()}|${targetCourt}|${targetState}|${targetLang}`;

  const executeSearch = async (
    targetEngine: 'nyayasetu' | 'gemini',
    targetQuery: string,
    targetCourt: 'all' | 'supreme_court' | 'high_court' = courtFilter,
    targetState: string = stateFilter,
    targetLang: 'auto' | 'te' | 'hi' | 'en' = voiceLang,
    forceRefresh = false,
  ) => {
    const cleanQ = targetQuery.trim();
    if (!cleanQ) return;
    const cacheKey = buildCacheKey(targetEngine, cleanQ, targetCourt, targetState, targetLang);
    if (!forceRefresh && resultCacheRef.current[cacheKey]) {
      searchSeqRef.current += 1;
      setLoading(false);
      setError(null);
      setVoiceStatus(null);
      setShowLegalDetails(false);
      setFollowUpText('');
      setResult(resultCacheRef.current[cacheKey]);
      return;
    }

    const seq = ++searchSeqRef.current;
    setLoading(true);
    setError(null);
    setVoiceStatus(null);
    setShowLegalDetails(false);
    setFollowUpText('');
    setResult(null);
    try {
      const res =
        targetEngine === 'nyayasetu'
          ? await api.searchNyayaSetu(cleanQ, 6, targetLang, targetCourt, targetState)
          : await api.searchGemini(cleanQ, geminiKey, 5, targetLang);
      if (seq !== searchSeqRef.current) return;
      resultCacheRef.current[cacheKey] = res;
      setResult(res);
    } catch (err) {
      if (seq !== searchSeqRef.current) return;
      setError(err instanceof Error ? err.message : 'Search failed');
    } finally {
      if (seq === searchSeqRef.current) {
        setLoading(false);
      }
    }
  };

  const handleEngineSwitch = (nextEngine: 'nyayasetu' | 'gemini') => {
    if (nextEngine === engine && (result || loading)) return;
    setEngine(nextEngine);
    setError(null);
    setVoiceStatus(null);

    const cleanQ = query.trim();
    if (!cleanQ) {
      searchSeqRef.current += 1;
      setLoading(false);
      setResult(null);
      return;
    }

    const cacheKey = buildCacheKey(nextEngine, cleanQ, courtFilter, stateFilter, voiceLang);
    const cached = resultCacheRef.current[cacheKey];
    if (cached) {
      searchSeqRef.current += 1;
      setLoading(false);
      setResult(cached);
      return;
    }

    if (nextEngine === 'gemini' && !geminiKey.trim() && !stats?.gemini_configured) {
      searchSeqRef.current += 1;
      setLoading(false);
      setResult(null);
      setTimeout(() => geminiInputRef.current?.focus(), 0);
      return;
    }

    void executeSearch(nextEngine, cleanQ, courtFilter, stateFilter, voiceLang);
  };

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    await executeSearch(engine, query, courtFilter, stateFilter, voiceLang, true);
  };

  const sendAudioToBackend = async (blob: Blob, filename: string) => {
    const seq = ++searchSeqRef.current;
    setLoading(true);
    setError(null);
    setResult(null);
    setVoiceStatus('Transcribing via SraVaani Trilingual AI (Te / Hi / En) & searching Indian court archive...');
    try {
      const res = await api.searchVoice(blob, filename, engine, geminiKey, 6, voiceLang, courtFilter, stateFilter);
      if (seq !== searchSeqRef.current) return;
      const effectiveQ = (res.transcript || query).trim();
      if (res.transcript) {
        setQuery(res.transcript);
      }
      if (res.detected_language === 'te' || res.detected_language === 'hi') {
        setTtsLang(res.detected_language);
      }
      if (effectiveQ) {
        const cacheKey = buildCacheKey(engine, effectiveQ, courtFilter, stateFilter, voiceLang);
        resultCacheRef.current[cacheKey] = res;
      }
      setResult(res);
      setVoiceStatus(null);
    } catch (err) {
      if (seq !== searchSeqRef.current) return;
      setVoiceStatus(null);
      setError(err instanceof Error ? err.message : 'Backend voice search failed');
    } finally {
      if (seq === searchSeqRef.current) {
        setLoading(false);
      }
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
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
              <span className="mono-tag tag-neem">
                {stats.total_judgments.toLocaleString()} Court Files Ready
              </span>
              {stats.newest_judgment_date && (
                <span className="mono-tag tag-marigold" title="Newest judgment date indexed from AWS S3 eSCR">
                  Newest Judgment: {stats.newest_judgment_date}
                </span>
              )}
            </div>
          )}
        </div>

        <div className="engine-toggle-bar" role="tablist" aria-label="AI Engine Selector">
          <button
            type="button"
            role="tab"
            aria-selected={engine === 'nyayasetu'}
            className={`engine-btn ${engine === 'nyayasetu' ? 'active-nyaya' : ''}`}
            onClick={() => handleEngineSwitch('nyayasetu')}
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
            onClick={() => handleEngineSwitch('gemini')}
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
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  void executeSearch(engine, query, courtFilter, stateFilter, voiceLang, true);
                }
              }}
              placeholder="Describe what happened in 1–2 sentences (who, notice/action, approximate date), or use Voice below..."
            />
          </div>

          <div className="example-chips-row">
            {EXAMPLE_PROBLEMS.map((sample, idx) => (
              <button
                key={idx}
                type="button"
                className="example-chip"
                onClick={() => {
                  setQuery(sample);
                  if (engine === 'nyayasetu' || geminiKey.trim() || stats?.gemini_configured) {
                    void executeSearch(engine, sample, courtFilter, stateFilter, voiceLang);
                  } else {
                    setResult(null);
                    setError(null);
                  }
                }}
              >
                {sample.slice(0, 52)}...
              </button>
            ))}
          </div>

          {engine === 'nyayasetu' && (stats?.high_court_count ?? 0) > 0 && (
            <div className="jurisdiction-bar" role="group" aria-label="Court and State Jurisdiction Filter">
              <span className="tts-lang-label">Jurisdiction:</span>
              {(
                [
                  { id: 'all', label: 'All Courts (SC + HC)' },
                  { id: 'supreme_court', label: 'Supreme Court (Art. 141)' },
                  { id: 'high_court', label: 'High Courts' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  className={`tts-lang-pill ${courtFilter === opt.id ? 'active' : ''}`}
                  onClick={() => {
                    const nextState = opt.id === 'supreme_court' ? 'all' : stateFilter;
                    setCourtFilter(opt.id);
                    if (opt.id === 'supreme_court') setStateFilter('all');
                    if (result || loading) {
                      void executeSearch('nyayasetu', query, opt.id, nextState, voiceLang);
                    }
                  }}
                >
                  {opt.label}
                </button>
              ))}
              {courtFilter !== 'supreme_court' && (
                <select
                  className="hud-lang-select"
                  aria-label="State High Court Filter"
                  value={stateFilter}
                  onChange={(e) => {
                    const nextState = e.target.value;
                    const nextCourt = nextState !== 'all' ? 'high_court' : courtFilter;
                    setStateFilter(nextState);
                    if (nextState !== 'all') setCourtFilter('high_court');
                    if (result || loading) {
                      void executeSearch('nyayasetu', query, nextCourt, nextState, voiceLang);
                    }
                  }}
                  style={{ padding: '5px 10px', fontSize: '0.78rem' }}
                >
                  <option value="all">State: All India</option>
                  <option value="Telangana">Telangana HC</option>
                  <option value="Andhra Pradesh">Andhra Pradesh HC</option>
                  <option value="Tamil Nadu">Madras HC (Madurai)</option>
                </select>
              )}
            </div>
          )}

          {engine === 'gemini' && (
            <div>
              {!stats?.gemini_configured && (
                <>
                  <label className="field-label" htmlFor="gemini-key-input">
                    Gemini API Key (server <code>.env</code> has no <code>GEMINI_API_KEY</code> set — paste yours to test Gemini)
                  </label>
                  <input
                    ref={geminiInputRef}
                    id="gemini-key-input"
                    type="password"
                    className="hud-input"
                    value={geminiKey}
                    onChange={(e) => setGeminiKey(e.target.value)}
                    placeholder="AIza..."
                  />
                </>
              )}
              <div className="key-security-note" style={{ marginTop: 6 }}>
                <ShieldCheck size={14} />
                <span>
                  Cloud Notice: Queries in Gemini mode are sent to Google servers (your API key stays only in browser RAM). Short 1–2 word queries are stopped locally so 0 cloud tokens are wasted.
                </span>
              </div>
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
                    ? `Searching ${stats ? stats.total_judgments.toLocaleString() : '17,000+'} Indian Court Files...`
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

              <select
                className="hud-lang-select"
                aria-label="Voice Input Language (SraVaani)"
                value={voiceLang}
                onChange={(e) => setVoiceLang(e.target.value as 'auto' | 'te' | 'hi' | 'en')}
                disabled={loading || recording}
                title="Multilingual speech recognition language (SraVaani-Legal-IN-v3)"
              >
                <option value="auto">Voice: Auto (Te / Hi / En)</option>
                <option value="te">Voice: తెలుగు (Telugu)</option>
                <option value="hi">Voice: हिन्दी (Hindi)</option>
                <option value="en">Voice: English (India)</option>
              </select>
            </div>

            <div className="tts-lang-bar" role="group" aria-label="Read Aloud Language">
              <span className="tts-lang-label">
                <Volume2 size={14} /> Read Aloud:
              </span>
              {(
                [
                  { code: 'en', label: 'English' },
                  { code: 'te', label: 'తెలుగు (Telugu)' },
                  { code: 'hi', label: 'हिन्दी (Hindi)' },
                ] as const
              ).map((item) => (
                <button
                  key={item.code}
                  type="button"
                  className={`tts-lang-pill ${ttsLang === item.code ? 'active' : ''}`}
                  onClick={() => {
                    if (ttsLang !== item.code) {
                      stopActiveSpeech();
                      setTtsLang(item.code);
                    }
                  }}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <span style={{ fontSize: '0.82rem', color: 'var(--muted)' }}>
              {recording
                ? 'Listening... click Stop & Search to transcribe with SraVaani Multilingual AI.'
                : voiceStatus ||
                  (engine === 'nyayasetu'
                    ? `Speak or type in తెలుగు, हिन्दी, or English — SraVaani GPU + ${stats ? stats.total_judgments.toLocaleString() : '12,000+'} ${(stats?.high_court_count ?? 0) > 0 ? 'SC & HC' : 'Supreme Court'} Files`
                    : 'Gemini cloud comparison (20s timeout + multi-model fallback)')}
            </span>
          </div>
        </form>
      </div>

      {error && (
        <div className="verification-thread unverified" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
          <span>{error}</span>
          {engine === 'gemini' && (
            <button
              type="button"
              className="btn-hud btn-neem btn-read-aloud"
              onClick={() => handleEngineSwitch('nyayasetu')}
            >
              <Cpu size={14} /> Fallback to NyayaSetu Local AI
            </button>
          )}
        </div>
      )}
      {ttsStatus && (
        <div className="verification-thread verified" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <span>{ttsStatus}</span>
          <button type="button" className="btn-hud btn-gulmohar btn-read-aloud" onClick={stopActiveSpeech}>
            <Square size={13} /> Stop Audio
          </button>
        </div>
      )}

      {loading && !result && (
        <div className="hud-card paper-card" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <span className="voice-dot dot-marigold" />
          <strong>
            {voiceStatus
              ? voiceStatus
              : engine === 'nyayasetu'
              ? `Querying NyayaSetu Local AI across ${stats ? stats.total_judgments.toLocaleString() : '11,604'} Indian court files...`
              : 'Querying Gemini Cloud AI (20s timeout + automatic model fallback)...'}
          </strong>
        </div>
      )}

      {engine === 'gemini' && !result && !loading && !error && !geminiKey.trim() && !stats?.gemini_configured && (
        <div className="hud-card paper-card">
          <strong>Gemini Mode Selected:</strong> Paste your Gemini API key above and click <strong>Ask Gemini</strong> (or switch back to <strong>NyayaSetu Local AI</strong> for instant offline dossiers).
        </div>
      )}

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
                      result.read_aloud_plain_text || result.analysis,
                    )
                  }
                >
                  {speakingId === 'summary' ? <Square size={14} /> : <Volume2 size={14} />}
                  {loadingTtsId === 'summary'
                    ? 'Synthesizing...'
                    : speakingId === 'summary'
                    ? 'Stop Reading'
                    : ttsLang === 'te'
                    ? 'Read Aloud (తెలుగు)'
                    : ttsLang === 'hi'
                    ? 'Read Aloud (हिन्दी)'
                    : 'Read Aloud'}
                </button>
              </div>
            </div>

            {result.notice && (
              <div className="verification-thread verified" style={{ marginBottom: 12 }}>
                {result.notice}
              </div>
            )}

            {result.needs_clarification ? (
              <div className="clarify-card">
                <p style={{ margin: '0 0 12px', fontWeight: 600, color: '#16352f' }}>{result.analysis}</p>
                {result.clarification_prompts && result.clarification_prompts.length > 0 && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <span className="verbatim-kicker">Pick a closer situation to ask immediately:</span>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                      {result.clarification_prompts.map((p, idx) => (
                        <button
                          key={idx}
                          type="button"
                          className="clarify-chip"
                          onClick={() => {
                            setQuery(p);
                            void executeSearch(engine, p, courtFilter, stateFilter, voiceLang);
                          }}
                        >
                          {p}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <>
                {result.urgent_helpline && (
                  <div className="helpline-strip" role="note">
                    <PhoneCall size={15} />
                    <span>{result.urgent_helpline}</span>
                  </div>
                )}

                {result.guide_what_it_looks_like ? (
                  <div className="guide-grid">
                    <div className="guide-tile">
                      <span className="guide-step-kicker">1. What this looks like</span>
                      <p>{result.guide_what_it_looks_like}</p>
                    </div>
                    {result.guide_what_to_do_now && result.guide_what_to_do_now.length > 0 && (
                      <div className="guide-tile guide-tile-steps">
                        <span className="guide-step-kicker">2. What you can do now</span>
                        <ol className="guide-steps-list">
                          {result.guide_what_to_do_now.map((step, i) => (
                            <li key={i}>{step}</li>
                          ))}
                        </ol>
                      </div>
                    )}
                    {result.guide_what_law_says && (
                      <div className="guide-tile">
                        <span className="guide-step-kicker">3. What the law says</span>
                        <p>{result.guide_what_law_says}</p>
                      </div>
                    )}
                    {result.guide_when_to_get_lawyer && (
                      <div className="guide-tile">
                        <span className="guide-step-kicker">4. When to get a lawyer</span>
                        <p>{result.guide_when_to_get_lawyer}</p>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="paper-card statute">
                    <p style={{ margin: 0 }}>{result.analysis}</p>
                  </div>
                )}

                {(result.coverage_disclaimer || (result.engine === 'nyayasetu' && stats?.newest_judgment_date)) && (
                  <div className="corpus-freshness-note" style={{ marginTop: 12 }}>
                    <strong>Coverage &amp; Verification Notice:</strong>{' '}
                    {result.coverage_disclaimer || (
                      <>
                        Supreme Court judgments — newest in our database is{' '}
                        <strong>{stats?.newest_judgment_date}</strong>. Recent weeks may be incomplete due to eSCR
                        reporting lag — check{' '}
                        <a href="https://www.sci.gov.in/" target="_blank" rel="noreferrer" style={{ color: '#16352F', fontWeight: 700 }}>
                          sci.gov.in
                        </a>{' '}
                        before relying on a result.
                      </>
                    )}
                    {result.engine === 'nyayasetu' && stats?.last_synced_at
                      ? ` (Last S3 check: ${new Date(stats.last_synced_at).toLocaleDateString('en-IN', {
                          day: '2-digit',
                          month: 'short',
                          year: 'numeric',
                        })})`
                      : ''}
                  </div>
                )}

                <form
                  className="followup-bar"
                  onSubmit={(e) => {
                    e.preventDefault();
                    const extra = followUpText.trim();
                    if (!extra) return;
                    const refined = `${query.trim()} Follow-up detail: ${extra}`;
                    setQuery(refined);
                    setFollowUpText('');
                    void executeSearch(engine, refined, courtFilter, stateFilter, voiceLang, true);
                  }}
                >
                  <MessageSquarePlus size={16} style={{ color: '#16352f', flexShrink: 0 }} />
                  <input
                    type="text"
                    className="hud-input"
                    value={followUpText}
                    onChange={(e) => setFollowUpText(e.target.value)}
                    placeholder="Add a detail to refine this answer (e.g., 'happened after July 2024', 'no FIR filed yet')..."
                  />
                  <button type="submit" className="btn-hud btn-neem" disabled={loading || !followUpText.trim()}>
                    Update Guide
                  </button>
                </form>

                {result.applicable_sections.length > 0 && (
                  <div style={{ marginTop: 12 }}>
                    <div style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--muted)', marginBottom: 6 }}>
                      Applicable Sections &amp; Provisions
                    </div>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                      {result.applicable_sections.map((sec) => (
                        <button
                          key={sec}
                          type="button"
                          className="mono-tag tag-marigold statute-link-btn"
                          onClick={() => openStatuteLookup(sec)}
                        >
                          {sec}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>

          {!result.needs_clarification && (result.statutes.length > 0 || result.cases.length > 0) && (
            <button
              type="button"
              className="legal-details-toggle"
              aria-expanded={showLegalDetails}
              onClick={() => setShowLegalDetails((prev) => !prev)}
            >
              <span>
                <strong>
                  {showLegalDetails ? 'Hide' : 'View'} Legal Details, Bare Acts &amp; Case Dossiers
                </strong>{' '}
                ({result.statutes.length} Statutes · {result.cases.length} Court Cases
                {result.cases[0] ? ` · Top: ${result.cases[0].case_title}` : ''})
              </span>
              {showLegalDetails ? <ChevronUp size={18} /> : <ChevronDown size={18} />}
            </button>
          )}

          {showLegalDetails && !result.needs_clarification && (
          <>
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
                  {loadingTtsId === 'statutes-all'
                    ? 'Synthesizing...'
                    : speakingId === 'statutes-all'
                    ? 'Stop Reading'
                    : ttsLang === 'te'
                    ? 'Read Statutes (తెలుగు)'
                    : ttsLang === 'hi'
                    ? 'Read Statutes (हिन्दी)'
                    : 'Read All Statutes'}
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
                            {loadingTtsId === stSpeakId
                              ? '...'
                              : speakingId === stSpeakId
                              ? 'Stop'
                              : ttsLang === 'te'
                              ? 'తెలుగు'
                              : ttsLang === 'hi'
                              ? 'हिन्दी'
                              : 'Read Aloud'}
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
                Click Read Aloud ({ttsLang === 'te' ? 'తెలుగు' : ttsLang === 'hi' ? 'हिन्दी' : 'English'}) or Download PDF / TXT on any NyayaSetu case.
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
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 6, alignItems: 'center' }}>
                      {c.neutral_citation && (
                        <button
                          type="button"
                          className="cite-copy-pill"
                          title="Copy Supreme Court Neutral Citation"
                          onClick={() => {
                            navigator.clipboard?.writeText(c.neutral_citation || '');
                            setCopiedCiteId(c.case_id);
                            setTimeout(() => setCopiedCiteId((cur) => (cur === c.case_id ? null : cur)), 1800);
                          }}
                        >
                          {copiedCiteId === c.case_id ? <Check size={12} /> : <Copy size={12} />}
                          {copiedCiteId === c.case_id ? `Copied ${c.neutral_citation}` : c.neutral_citation}
                        </button>
                      )}
                      {c.file_number && <span className="mono-tag tag-cyan">{c.file_number}</span>}
                      <span className="mono-tag tag-marigold">{c.court}</span>
                      {c.binding_scope && (
                        <span className={`mono-tag ${c.court_level === 'high_court' ? 'tag-cyan' : 'tag-neem'}`}>
                          {c.binding_scope}
                        </span>
                      )}
                      {c.judgment_year && (
                        <span className="mono-tag tag-neem">
                          <Calendar size={12} /> Year: {c.judgment_year}
                          {c.years_elapsed ? ` (${c.years_elapsed} yrs span)` : ''}
                        </span>
                      )}
                      {((c.cited_by_count ?? 0) > 0 || (c.cites_count ?? 0) > 0) && (
                        <span className="mono-tag tag-authority" title="Supreme Court Citation Graph Authority">
                          <GitBranch size={12} /> Cited by {c.cited_by_count ?? 0} · Cites {c.cites_count ?? 0}
                        </span>
                      )}
                      {c.citation_verified === false && (
                        <span className="mono-tag tag-gulmohar" title="Not cross-verified against our 11,604 SC SQLite archive">
                          Unverified Cloud Citation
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
                      {loadingTtsId === caseSpeakId
                        ? 'Synthesizing...'
                        : speakingId === caseSpeakId
                        ? 'Stop Reading'
                        : ttsLang === 'te'
                        ? 'Read Aloud (తెలుగు)'
                        : ttsLang === 'hi'
                        ? 'Read Aloud (हिन्दी)'
                        : 'Read Aloud'}
                    </button>
                    {c.download_pdf_url ? (
                      <>
                        <a
                          className="btn-hud btn-marigold"
                          href={c.download_pdf_url}
                          download
                        >
                          <Download size={15} /> Download PDF
                        </a>
                        {(c.judgment_year ?? 0) >= 2026 && (
                          <a
                            className="btn-hud btn-ghost"
                            href={`${c.download_pdf_url}&raw=true`}
                            download
                            title="Download original untouched Supreme Court PDF scan (preserves digital signature)"
                          >
                            <FileText size={15} /> Original SC PDF
                          </a>
                        )}
                      </>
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

                {c.state_submission && (
                  <div className="dossier-state-stand">
                    <strong>State Government / Respondent Counter Stand (Submission Only — Not Court Ratio):</strong>
                    <p style={{ margin: '4px 0 0' }}>{c.state_submission}</p>
                  </div>
                )}

                {c.verbatim_order && (
                  <div className="verbatim-order-box">
                    <div className="verbatim-order-head">
                      <span className="verbatim-kicker">What the Court Ordered (Verbatim)</span>
                      {c.verbatim_order_page && (
                        <span className="pinpoint-page-badge">{c.verbatim_order_page}</span>
                      )}
                    </div>
                    <p className="verbatim-order-quote">&ldquo;{c.verbatim_order}&rdquo;</p>
                  </div>
                )}

                <div className="paper-card" style={{ marginTop: 12 }}>
                  <strong>Court Holdings &amp; Ratio:</strong>
                  <p style={{ margin: '6px 0 0' }}>{c.holdings}</p>
                </div>

                {((c.cites_cases && c.cites_cases.length > 0) || (c.cited_by_cases && c.cited_by_cases.length > 0)) && (
                  <div className="citation-graph-row">
                    {c.cites_cases && c.cites_cases.length > 0 && (
                      <div className="citation-col">
                        <span className="verbatim-kicker" style={{ display: 'block', marginBottom: 6 }}>
                          Cites · Authorities Relied Upon ({c.cites_count ?? c.cites_cases.length})
                        </span>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {c.cites_cases.map((lk) => (
                            <button
                              key={`cites_${c.case_id}_${lk.case_id}`}
                              type="button"
                              className="citation-link-pill"
                              onClick={() => openLinkedCase(lk.case_id)}
                            >
                              <ExternalLink size={12} />
                              <span>
                                {lk.case_title}
                                {lk.judgment_year ? ` (${lk.judgment_year})` : ''}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                    {c.cited_by_cases && c.cited_by_cases.length > 0 && (
                      <div className="citation-col">
                        <span className="verbatim-kicker" style={{ display: 'block', marginBottom: 6 }}>
                          Cited By · Later SC Benches ({c.cited_by_count ?? c.cited_by_cases.length})
                        </span>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {c.cited_by_cases.map((lk) => (
                            <button
                              key={`citedby_${c.case_id}_${lk.case_id}`}
                              type="button"
                              className="citation-link-pill citation-link-citedby"
                              onClick={() => openLinkedCase(lk.case_id)}
                            >
                              <GitBranch size={12} />
                              <span>
                                {lk.case_title}
                                {lk.judgment_year ? ` (${lk.judgment_year})` : ''}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {c.authorities_cited && c.authorities_cited.length > 0 && (
                  <div className="authorities-row">
                    <span className="verbatim-kicker" style={{ display: 'block', marginBottom: 6 }}>
                      Authorities Built On ({c.authorities_cited.length})
                    </span>
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                      {c.authorities_cited.map((auth) => (
                        <span key={auth} className="mono-tag tag-cyan">
                          {auth}
                        </span>
                      ))}
                    </div>
                  </div>
                )}

                {c.sections_cited.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 10 }}>
                    {c.sections_cited.map((sec) => (
                      <button
                        key={sec}
                        type="button"
                        className="mono-tag tag-neem statute-link-btn"
                        title="Click to inspect Bare Act provision"
                        onClick={() => openStatuteLookup(sec)}
                      >
                        <BookOpen size={11} /> {sec}
                      </button>
                    ))}
                  </div>
                )}
              </article>
              );
            })}
          </div>
          </>
          )}
        </div>
      )}

      {(inspectorLoading || inspectorCase || inspectorStatutes) && (
        <div
          className="inspector-backdrop"
          role="dialog"
          aria-modal="true"
          onClick={(e) => {
            if (e.target === e.currentTarget) closeInspector();
          }}
        >
          <div className="inspector-modal">
            <div className="inspector-header">
              <div>
                <span className="verbatim-kicker" style={{ display: 'block' }}>
                  {inspectorLoading
                    ? 'Loading Grounded Record...'
                    : inspectorStatutes
                    ? 'Bare Act Provision Lookup'
                    : 'Linked Supreme Court Dossier'}
                </span>
                <h3 style={{ margin: '4px 0 0', fontFamily: 'var(--font-serif)', color: '#16352F' }}>
                  {inspectorStatutes
                    ? inspectorStatutes.query
                    : inspectorCase?.case_title || 'Fetching Case Dossier...'}
                </h3>
              </div>
              <button
                type="button"
                className="inspector-close"
                aria-label="Close inspector"
                onClick={closeInspector}
              >
                <X size={18} />
              </button>
            </div>

            {inspectorLoading && (
              <div className="paper-card" style={{ marginTop: 14 }}>
                Retrieving grounded Indian statutory &amp; Supreme Court dossier...
              </div>
            )}

            {!inspectorLoading && inspectorStatutes && (
              <div style={{ display: 'grid', gap: 10, marginTop: 14 }}>
                {inspectorStatutes.items.length === 0 ? (
                  <div className="paper-card">
                    No exact Bare Act section summary matched &ldquo;{inspectorStatutes.query}&rdquo; in local statutes table.
                  </div>
                ) : (
                  inspectorStatutes.items.map((st, idx) => (
                    <div key={`${st.section}_${idx}`} className="paper-card">
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
                        <span className="mono-tag tag-marigold">{st.section}</span>
                        <span className="mono-tag tag-cyan">{st.era}</span>
                      </div>
                      <strong style={{ display: 'block', marginBottom: 4 }}>
                        {st.title} — {st.act_name}
                      </strong>
                      <p style={{ margin: 0 }}>{st.summary}</p>
                    </div>
                  ))
                )}
              </div>
            )}

            {!inspectorLoading && inspectorCase && (
              <div style={{ display: 'grid', gap: 12, marginTop: 14 }}>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
                  {inspectorCase.neutral_citation && (
                    <span className="mono-tag tag-marigold">{inspectorCase.neutral_citation}</span>
                  )}
                  {inspectorCase.file_number && (
                    <span className="mono-tag tag-cyan">{inspectorCase.file_number}</span>
                  )}
                  {inspectorCase.judgment_year && (
                    <span className="mono-tag tag-neem">Year: {inspectorCase.judgment_year}</span>
                  )}
                  <span className="mono-tag tag-authority">
                    <GitBranch size={12} /> Cited by {inspectorCase.cited_by_count ?? 0} · Cites{' '}
                    {inspectorCase.cites_count ?? 0}
                  </span>
                </div>

                <div className="dossier-meta-grid">
                  <div className="dossier-meta-item">
                    <strong>Hon&apos;ble Judge(s)</strong>
                    <span>{inspectorCase.judge || 'See judgment text'}</span>
                  </div>
                  <div className="dossier-meta-item">
                    <strong>Timeline</strong>
                    <span>{inspectorCase.timeline || inspectorCase.judgment_year || 'N/A'}</span>
                  </div>
                  <div className="dossier-meta-item">
                    <strong>Petitioner &amp; Counsel</strong>
                    <span>
                      {inspectorCase.petitioner || 'On record'}
                      {inspectorCase.petitioner_counsel ? ` — ${inspectorCase.petitioner_counsel}` : ''}
                    </span>
                  </div>
                  <div className="dossier-meta-item">
                    <strong>Respondent &amp; Counsel</strong>
                    <span>
                      {inspectorCase.respondent || 'On record'}
                      {inspectorCase.respondent_counsel ? ` — ${inspectorCase.respondent_counsel}` : ''}
                    </span>
                  </div>
                </div>

                {inspectorCase.verbatim_order && (
                  <div className="verbatim-order-box">
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 4 }}>
                      <span className="verbatim-kicker">What the Court Ordered (Verbatim)</span>
                      {inspectorCase.verbatim_order_page && (
                        <span className="pinpoint-page-badge">{inspectorCase.verbatim_order_page}</span>
                      )}
                    </div>
                    <p className="verbatim-order-quote">&ldquo;{inspectorCase.verbatim_order}&rdquo;</p>
                  </div>
                )}

                <div className="paper-card">
                  <strong>Court Holdings &amp; Ratio:</strong>
                  <p style={{ margin: '6px 0 0' }}>{inspectorCase.holdings}</p>
                </div>

                {inspectorCase.chronology && inspectorCase.chronology.length > 0 && (
                  <CaseChronologyTree
                    steps={inspectorCase.chronology}
                    court={inspectorCase.court}
                  />
                )}

                {((inspectorCase.cites_cases && inspectorCase.cites_cases.length > 0) ||
                  (inspectorCase.cited_by_cases && inspectorCase.cited_by_cases.length > 0)) && (
                  <div className="citation-graph-row">
                    {inspectorCase.cites_cases && inspectorCase.cites_cases.length > 0 && (
                      <div className="citation-col">
                        <span className="verbatim-kicker" style={{ display: 'block', marginBottom: 6 }}>
                          Cites ({inspectorCase.cites_count ?? inspectorCase.cites_cases.length})
                        </span>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {inspectorCase.cites_cases.map((lk) => (
                            <button
                              key={`m_cites_${lk.case_id}`}
                              type="button"
                              className="citation-link-pill"
                              onClick={() => openLinkedCase(lk.case_id)}
                            >
                              <ExternalLink size={12} />
                              <span>
                                {lk.case_title}
                                {lk.judgment_year ? ` (${lk.judgment_year})` : ''}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                    {inspectorCase.cited_by_cases && inspectorCase.cited_by_cases.length > 0 && (
                      <div className="citation-col">
                        <span className="verbatim-kicker" style={{ display: 'block', marginBottom: 6 }}>
                          Cited By ({inspectorCase.cited_by_count ?? inspectorCase.cited_by_cases.length})
                        </span>
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                          {inspectorCase.cited_by_cases.map((lk) => (
                            <button
                              key={`m_citedby_${lk.case_id}`}
                              type="button"
                              className="citation-link-pill citation-link-citedby"
                              onClick={() => openLinkedCase(lk.case_id)}
                            >
                              <GitBranch size={12} />
                              <span>
                                {lk.case_title}
                                {lk.judgment_year ? ` (${lk.judgment_year})` : ''}
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 4 }}>
                  {inspectorCase.download_pdf_url && (
                    <a className="btn-hud btn-marigold" href={inspectorCase.download_pdf_url} download>
                      <Download size={15} /> Download Enriched PDF
                    </a>
                  )}
                  {inspectorCase.download_txt_url && (
                    <a className="btn-hud btn-ghost" href={inspectorCase.download_txt_url} download>
                      <FileText size={15} /> Download TXT
                    </a>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
