import React, { useEffect, useState } from 'react';
import { Activity, Database, Award, UploadCloud } from 'lucide-react';
import { api, type UserRole } from '../api/client';

interface Props {
  role: UserRole;
}

export const FacultyAdminTab: React.FC<Props> = ({ role }) => {
  const [health, setHealth] = useState<Record<string, unknown> | null>(null);
  const [scores, setScores] = useState<Array<Record<string, unknown>>>([]);
  const [sources, setSources] = useState<Array<Record<string, unknown>>>([]);
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [srcType, setSrcType] = useState('judgment');
  const [title, setTitle] = useState('');
  const [citRef, setCitRef] = useState('');
  const [codeEra, setCodeEra] = useState('bns_2023');
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const loadDashboard = async () => {
    setErr(null);
    try {
      const [h, srcRes] = await Promise.all([api.healthAll(), api.listRagSources()]);
      setHealth(h);
      setSources(srcRes.sources || []);
      if (role === 'faculty' || role === 'admin') {
        const sc = await api.getAllVivaScores();
        setScores(sc.scores || []);
      } else {
        const sc = await api.getMyVivaScores();
        setScores(sc.scores || []);
      }
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Failed loading role console');
    }
  };

  useEffect(() => {
    loadDashboard();
  }, [role]);

  const handleAdminUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadFile) return;
    setMsg(null);
    setErr(null);
    try {
      const res = await api.uploadAdminSource(
        uploadFile,
        srcType,
        title || uploadFile.name,
        citRef || 'Uploaded Indian Legal Source',
        codeEra,
      );
      setMsg(`Ingested ${res.chunks_added} chunks (total indexed: ${res.total_chunks}).`);
      await loadDashboard();
    } catch (e) {
      setErr(e instanceof Error ? e.message : 'Upload failed');
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {err && <div className="verification-thread unverified">{err}</div>}
      {msg && <div className="verification-thread verified">{msg}</div>}

      {/* Live Microservices Health */}
      <div className="hud-card hud-card-accent-cyan">
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <span className="mono-tag tag-cyan">
            <Activity size={14} /> DOCKER MICROSERVICES HEALTH MATRIX
          </span>
          <button className="btn-hud btn-ghost" onClick={loadDashboard}>
            Refresh
          </button>
        </div>
        <div className="score-ring-grid">
          {health &&
            Object.entries(health).map(([svc, info]) => {
              const obj = info as Record<string, unknown>;
              const ok = obj?.status === 'ok';
              return (
                <div key={svc} className="metric-tile">
                  <div style={{ fontSize: '0.82rem', color: 'var(--text-muted)' }}>{svc}</div>
                  <div
                    className="mono-tag"
                    style={{
                      marginTop: 6,
                      background: ok ? 'rgba(47,203,131,0.18)' : 'rgba(255,90,77,0.18)',
                      color: ok ? 'var(--neem)' : 'var(--gulmohar)',
                    }}
                  >
                    {String(obj?.status || 'unknown').toUpperCase()}
                  </div>
                </div>
              );
            })}
        </div>
      </div>

      {/* Viva Scores (Faculty reads all; Student reads own) */}
      <div className="hud-card hud-card-accent-marigold">
        <span className="mono-tag tag-marigold">
          <Award size={14} /> {role === 'student' ? 'MY VIVA SCORES' : 'FACULTY VIEW: ALL STUDENT VIVA SCORES'} ({scores.length})
        </span>
        {scores.length === 0 ? (
          <p style={{ color: 'var(--text-muted)', marginTop: 10 }}>
            No oral viva submissions recorded yet. Record or upload an audio submission in the Oral Moot Arena tab as a student.
          </p>
        ) : (
          <div style={{ display: 'grid', gap: 10, marginTop: 12 }}>
            {scores.slice(0, 12).map((s, idx) => (
              <div key={idx} className="paper-card">
                <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
                  <strong>{String(s.student_email || 'Student')}</strong>
                  <span className="mono-tag tag-cyan" style={{ background: '#141B4D' }}>
                    Reasoning {String(s.reasoning_score)}/10 · Structure {String(s.structure_score)}/10 · Citation{' '}
                    {String(s.citation_accuracy)}/10
                  </span>
                </div>
                <p style={{ margin: '6px 0 0', fontSize: '0.88rem' }}>{String(s.transcript || '').slice(0, 220)}</p>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Admin Source Ingestion */}
      <div className="hud-card hud-card-accent-neem">
        <span className="mono-tag tag-neem">
          <Database size={14} /> KNOWLEDGE CORPUS SOURCES ({sources.length} SOURCES)
        </span>
        {role === 'admin' ? (
          <form onSubmit={handleAdminUpload} style={{ marginTop: 12, display: 'grid', gap: 10 }}>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
              <input type="file" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} />
              <select className="hud-select" value={srcType} onChange={(e) => setSrcType(e.target.value)}>
                <option value="judgment">Judgment (TXT/PDF)</option>
                <option value="bare_act">Bare Act (JSON)</option>
                <option value="commentary">Commentary (HTML)</option>
                <option value="qa_record">Q&A Records (CSV)</option>
                <option value="lecture_transcript">Lecture Transcript (TXT)</option>
              </select>
              <input className="hud-input" placeholder="Source Title" value={title} onChange={(e) => setTitle(e.target.value)} />
              <input className="hud-input" placeholder="Citation Ref (e.g. Section 103 BNS)" value={citRef} onChange={(e) => setCitRef(e.target.value)} />
              <select className="hud-select" value={codeEra} onChange={(e) => setCodeEra(e.target.value)}>
                <option value="bns_2023">BNS / BNSS / BSA 2023</option>
                <option value="ipc_1860">Legacy IPC / CrPC / IEA</option>
                <option value="constitutional">Constitutional</option>
                <option value="cross_era">Cross-Era</option>
              </select>
            </div>
            <button className="btn-hud btn-neem" type="submit" disabled={!uploadFile}>
              <UploadCloud size={16} /> Admin Ingest into ChromaDB + BM25
            </button>
          </form>
        ) : (
          <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem', marginTop: 8 }}>
            Log in as <strong>Admin</strong> to upload or re-index legal sources (RBAC enforced with HTTP 403).
          </p>
        )}

        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 12 }}>
          {sources.map((s) => (
            <span key={String(s.source_id)} className="mono-tag tag-neem">
              {String(s.title)} [{String(s.file_format).toUpperCase()}] ({String(s.chunk_count)} chunks)
            </span>
          ))}
        </div>
      </div>
    </div>
  );
};
