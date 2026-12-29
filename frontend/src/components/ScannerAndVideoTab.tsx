import React, { useState } from 'react';
import { ScanText, Video, CheckCircle2, HelpCircle } from 'lucide-react';
import { api, type JudgmentPageResponse, type VideoLectureResponse } from '../api/client';

export const ScannerAndVideoTab: React.FC = () => {
  const [imgFile, setImgFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [scanning, setScanning] = useState(false);
  const [pageResult, setPageResult] = useState<JudgmentPageResponse | null>(null);
  const [imgErr, setImgErr] = useState<string | null>(null);

  const [vidFile, setVidFile] = useState<File | null>(null);
  const [vidLoading, setVidLoading] = useState(false);
  const [vidResult, setVidResult] = useState<VideoLectureResponse | null>(null);
  const [vidErr, setVidErr] = useState<string | null>(null);
  const [selectedAnswers, setSelectedAnswers] = useState<Record<number, string>>({});

  const runPageScan = async () => {
    if (!imgFile) return;
    setScanning(true);
    setImgErr(null);
    try {
      const res = await api.readJudgmentPage(imgFile);
      setPageResult(res);
    } catch (err) {
      setImgErr(err instanceof Error ? err.message : 'Judgment scan failed');
    } finally {
      setScanning(false);
    }
  };

  const runVideoAnalyze = async () => {
    if (!vidFile) return;
    setVidLoading(true);
    setVidErr(null);
    try {
      const res = await api.analyzeVideo(vidFile, 4, 'en');
      setVidResult(res);
      setSelectedAnswers({});
    } catch (err) {
      setVidErr(err instanceof Error ? err.message : 'Video analysis failed');
    } finally {
      setVidLoading(false);
    }
  };

  return (
    <div className="arena-grid">
      {/* Judgment Page Scanner */}
      <div className="hud-card hud-card-accent-marigold">
        <span className="mono-tag tag-marigold">
          <ScanText size={14} /> MODULE 1: JUDGMENT PAGE READER (OCR / VLM)
        </span>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
          Upload a scanned Indian court judgment page (PNG/JPG/PDF). Fields absent on that single page cleanly return <code>null</code> instead of fabricating holdings.
        </p>

        <div className="scanner-box">
          {scanning && <div className="scanner-beam" />}
          <input
            type="file"
            className="hud-file-input"
            accept="image/*,.pdf"
            onChange={(e) => {
              const f = e.target.files?.[0] || null;
              setImgFile(f);
              setPageResult(null);
              if (f && f.type.startsWith('image/')) {
                setPreviewUrl(URL.createObjectURL(f));
              } else {
                setPreviewUrl(null);
              }
            }}
          />
          {previewUrl && (
            <img
              src={previewUrl}
              alt="Scanned judgment preview"
              style={{ maxHeight: 220, maxWidth: '100%', marginTop: 12, borderRadius: 8, border: '1px solid var(--line-strong)' }}
            />
          )}
          <div style={{ marginTop: 12 }}>
            <button className="btn-hud btn-marigold" onClick={runPageScan} disabled={!imgFile || scanning}>
              {scanning ? 'Scanning Judicial Holding...' : 'Extract Parties, Issue, Ratio & Order'}
            </button>
          </div>
        </div>

        {imgErr && <div className="verification-thread unverified" style={{ marginTop: 12 }}>{imgErr}</div>}

        {pageResult && (
          <div className="paper-card" style={{ marginTop: 16 }}>
            <p style={{ margin: '0 0 8px' }}>
              <strong>Parties:</strong>{' '}
              {pageResult.parties.length ? pageResult.parties.join(' vs. ') : <em>Not visible on this page</em>}
            </p>
            <p style={{ margin: '0 0 8px' }}>
              <strong>Issue:</strong> {pageResult.issue ?? <span className="mono-tag tag-gulmohar">null (not on page)</span>}
            </p>
            <p style={{ margin: '0 0 8px' }}>
              <strong>Ratio Decidendi:</strong>{' '}
              {pageResult.ratio ?? <span className="mono-tag tag-gulmohar">null (not on page)</span>}
            </p>
            <p style={{ margin: 0 }}>
              <strong>Final Order:</strong>{' '}
              {pageResult.final_order ?? <span className="mono-tag tag-gulmohar">null (not on page)</span>}
            </p>
          </div>
        )}
      </div>

      {/* Court-Procedure Video Lecture Clip */}
      <div className="hud-card hud-card-accent-cyan">
        <span className="mono-tag tag-cyan">
          <Video size={14} /> MODULE 1: PROCEDURE LECTURE VIDEO &amp; MCQS
        </span>
        <p style={{ color: 'var(--text-muted)', fontSize: '0.88rem' }}>
          Upload an Indian court-procedure lecture clip (MP4/WebM). Audio is extracted via FFmpeg and MCQs are anchored to real transcript timestamps.
        </p>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <input
            type="file"
            className="hud-file-input"
            accept="video/*"
            onChange={(e) => setVidFile(e.target.files?.[0] || null)}
          />
          <button className="btn-hud btn-cyan" onClick={runVideoAnalyze} disabled={!vidFile || vidLoading}>
            {vidLoading ? 'Extracting Audio & Timestamping MCQs...' : 'Analyze Lecture Clip'}
          </button>
        </div>

        {vidErr && <div className="verification-thread unverified" style={{ marginTop: 12 }}>{vidErr}</div>}

        {vidResult && (
          <div style={{ marginTop: 16 }}>
            <div className="paper-card statute" style={{ marginBottom: 14 }}>
              <strong>Procedural Summary:</strong>
              <p style={{ margin: '6px 0 0' }}>{vidResult.summary}</p>
            </div>

            {vidResult.mcqs.map((m, idx) => {
              const chosen = selectedAnswers[idx];
              return (
                <div key={idx} className="metric-tile" style={{ marginBottom: 10 }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 6 }}>
                    <strong style={{ fontSize: '0.92rem' }}>
                      <HelpCircle size={14} style={{ verticalAlign: 'middle' }} /> {m.question}
                    </strong>
                    <span className="mono-tag tag-cyan">{m.timestamp}</span>
                  </div>
                  <div className="mcq-options-grid">
                    {m.options.map((opt) => {
                      const isCorrect = opt === m.answer;
                      const show = chosen !== undefined;
                      const cls = !show
                        ? 'btn-ghost'
                        : isCorrect
                        ? 'btn-neem'
                        : chosen === opt
                        ? 'btn-gulmohar'
                        : 'btn-ghost';
                      return (
                        <button
                          key={opt}
                          className={`btn-hud ${cls}`}
                          style={{ justifyContent: 'flex-start', textAlign: 'left', fontSize: '0.82rem' }}
                          onClick={() => setSelectedAnswers((prev) => ({ ...prev, [idx]: opt }))}
                        >
                          {show && isCorrect && <CheckCircle2 size={14} />}
                          {opt}
                        </button>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
