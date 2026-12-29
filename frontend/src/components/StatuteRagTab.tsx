import React, { useState } from 'react';
import { Search, ShieldAlert, ShieldCheck, Calendar } from 'lucide-react';
import { api, type RAGQueryResponse } from '../api/client';

export const StatuteRagTab: React.FC = () => {
  const [question, setQuestion] = useState(
    'Which section governs anticipatory bail for an FIR lodged in May 2024 vs August 2024?',
  );
  const [offenceDate, setOffenceDate] = useState('2024-05-10');
  const [speakerFilter, setSpeakerFilter] = useState<'court_and_statute' | 'all' | 'counsel_only'>('court_and_statute');
  const [topK, setTopK] = useState(5);
  const [loading, setLoading] = useState(false);
  const [res, setRes] = useState<RAGQueryResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoading(true);
    setErr(null);
    try {
      const out = await api.queryRag({
        question,
        top_k: topK,
        offence_date: offenceDate || null,
        speaker_filter: speakerFilter,
      });
      setRes(out);
    } catch (error) {
      setErr(error instanceof Error ? error.message : 'RAG query failed');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      <div className="hud-card hud-card-accent-neem">
        <span className="mono-tag tag-neem">
          MODULE 3: SPEAKER-PURE, OFFENCE-DATE-AWARE INDIAN STATUTE RAG
        </span>

        <form onSubmit={runSearch} style={{ marginTop: 12, display: 'flex', flexDirection: 'column', gap: 12 }}>
          <textarea
            className="hud-textarea"
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, alignItems: 'center' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.85rem' }}>
              <Calendar size={15} /> Offence Date:
              <input
                type="date"
                className="hud-input"
                style={{ width: 160 }}
                value={offenceDate}
                onChange={(e) => setOffenceDate(e.target.value)}
              />
            </label>

            <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.85rem' }}>
              Voice Purity:
              <select
                className="hud-select"
                style={{ width: 'auto' }}
                value={speakerFilter}
                onChange={(e) => setSpeakerFilter(e.target.value as typeof speakerFilter)}
              >
                <option value="court_and_statute">Court Holdings & Statutes Only (Voice-Pure)</option>
                <option value="all">Include Counsel Submissions</option>
                <option value="counsel_only">Opposing Counsel Submissions Only</option>
              </select>
            </label>

            <label style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: '0.85rem' }}>
              Top-K:
              <input
                type="number"
                min={1}
                max={10}
                className="hud-input"
                style={{ width: 70 }}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              />
            </label>

            <button className="btn-hud btn-neem" type="submit" disabled={loading}>
              <Search size={16} /> {loading ? 'Retrieving & Verifying...' : 'Run Grounded Query'}
            </button>
          </div>
        </form>
      </div>

      {err && <div className="verification-thread unverified">{err}</div>}

      {res && (
        <div className="arena-grid">
          <div className="hud-card hud-card-accent-marigold">
            <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
              <span className={`mono-tag ${res.abstained ? 'tag-gulmohar' : 'tag-neem'}`}>
                {res.abstained ? <ShieldAlert size={14} /> : <ShieldCheck size={14} />}
                {res.abstained ? 'ABSTAINED: NOT FOUND IN SOURCES' : 'VERIFIED CITATION GROUNDED'}
              </span>
              <span className="mono-tag tag-cyan">ERA: {res.offence_era_applied}</span>
            </div>

            <div className={`paper-card ${res.abstained ? 'challenge' : 'statute'}`}>
              <p style={{ margin: 0, fontSize: '1.02rem' }}>{res.answer}</p>
            </div>

            {res.citations.length > 0 && (
              <div style={{ marginTop: 12, display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {res.citations.map((c) => (
                  <span key={c} className="mono-tag tag-marigold">
                    {c}
                  </span>
                ))}
              </div>
            )}

            {res.sources.length > 0 && (
              <div style={{ marginTop: 12 }}>
                <strong style={{ fontSize: '0.84rem', color: 'var(--text-muted)' }}>Sources Cited:</strong>
                <ul style={{ margin: '6px 0 0', paddingLeft: 18, fontSize: '0.85rem' }}>
                  {res.sources.map((s) => (
                    <li key={s}>{s}</li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          <div className="hud-card hud-card-accent-cyan">
            <span className="mono-tag tag-cyan">RETRIEVED CHUNKS ({res.retrieved_chunks.length})</span>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 10, marginTop: 12 }}>
              {res.retrieved_chunks.map((c) => (
                <div key={c.chunk_id} className="metric-tile">
                  <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
                    <span className="mono-tag tag-marigold">{c.speaker_role}</span>
                    <span className="mono-tag tag-neem">{c.citation_ref}</span>
                    <span className="mono-tag tag-cyan">
                      {c.file_format.toUpperCase()} · {c.code_era}
                    </span>
                  </div>
                  <div style={{ fontSize: '0.85rem', color: '#e4ebff' }}>{c.text}</div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
