import React, { useState } from 'react';
import { Cpu, Sliders, FileText, GitCompare } from 'lucide-react';
import { api } from '../api/client';

export const TransformersAndFinetuneTab: React.FC = () => {
  // Module 2 state
  const [encQuery, setEncQuery] = useState(
    'Writ petition under Article 21 and Article 14 challenging arbitrary detention.',
  );
  const [encRes, setEncRes] = useState<{
    domain: string;
    domain_confidence: number;
    predicted_provision: string;
    top_provisions: Array<{ provision: string; probability: number }>;
  } | null>(null);

  const [petSub, setPetSub] = useState(
    'Counsel for the appellant submitted that the arrest without notice violated Section 41 CrPC and Article 21.',
  );
  const [temp, setTemp] = useState(0.7);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [decRes, setDecRes] = useState<{ counter_argument: string; disclaimer: string } | null>(null);

  const [excerpt, setExcerpt] = useState(
    'The appellant challenged the High Court order dismissing his writ petition under Article 226. After hearing both counsel, this Court holds that no violation of Article 14 is established. Appeal is dismissed.',
  );
  const [s2sRes, setS2sRes] = useState<{
    issue: string;
    ratio: string;
    decision: string;
    raw_structured_text: string;
  } | null>(null);

  // Module 4 state
  const [m4Topic, setM4Topic] = useState('Non-Bijective BNS Transition & Offence Date');
  const [m4Statute, setM4Statute] = useState('Section 152 & 304 BNS 2023 vs Section 124A & 304 IPC');
  const [m4Arg, setM4Arg] = useState(
    'My Lords, the accused should be charged under Section 124A IPC for a September 2024 speech, and Section 304 BNS is identical to Section 304 IPC.',
  );
  const [m4Loading, setM4Loading] = useState(false);
  const [m4Cmp, setM4Cmp] = useState<Awaited<ReturnType<typeof api.m4Compare>> | null>(null);
  const [err, setErr] = useState<string | null>(null);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
      {err && <div className="verification-thread unverified">{err}</div>}

      {/* Module 2: Custom From-Scratch Transformers */}
      <div className="hud-card hud-card-accent-cyan">
        <span className="mono-tag tag-cyan">
          <Cpu size={14} /> MODULE 2: 3 CUSTOM INDIAN LEGAL TRANSFORMERS (FROM SCRATCH)
        </span>
        <div className="arena-grid" style={{ marginTop: 14 }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            {/* 1. Encoder */}
            <div className="metric-tile">
              <strong style={{ color: 'var(--arc-cyan)' }}>1. Encoder-Only (Classify + Provision Tag)</strong>
              <input
                className="hud-input"
                style={{ marginTop: 8 }}
                value={encQuery}
                onChange={(e) => setEncQuery(e.target.value)}
              />
              <button
                className="btn-hud btn-cyan"
                style={{ marginTop: 8 }}
                onClick={async () => {
                  setErr(null);
                  try {
                    setEncRes(await api.m2Classify(encQuery));
                  } catch (e) {
                    setErr(e instanceof Error ? e.message : 'Encoder failed');
                  }
                }}
              >
                Classify Domain & Provision
              </button>
              {encRes && (
                <div style={{ marginTop: 10 }}>
                  <span className="mono-tag tag-marigold">
                    {encRes.domain.toUpperCase()} ({(encRes.domain_confidence * 100).toFixed(1)}%)
                  </span>{' '}
                  <span className="mono-tag tag-neem">{encRes.predicted_provision}</span>
                </div>
              )}
            </div>

            {/* 2. Decoder */}
            <div className="metric-tile">
              <strong style={{ color: 'var(--gulmohar)' }}>
                <Sliders size={14} style={{ verticalAlign: 'middle' }} /> 2. Decoder-Only Counter-Argument GPT
              </strong>
              <textarea
                className="hud-textarea"
                rows={2}
                style={{ marginTop: 8 }}
                value={petSub}
                onChange={(e) => setPetSub(e.target.value)}
              />
              <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 8, fontSize: '0.8rem' }}>
                <label>
                  Temp ({temp}):{' '}
                  <input type="range" min={0.1} max={1.5} step={0.1} value={temp} onChange={(e) => setTemp(Number(e.target.value))} />
                </label>
                <label>
                  Top-K ({topK}):{' '}
                  <input type="range" min={5} max={80} step={5} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
                </label>
                <label>
                  Top-P ({topP}):{' '}
                  <input type="range" min={0.5} max={1.0} step={0.05} value={topP} onChange={(e) => setTopP(Number(e.target.value))} />
                </label>
              </div>
              <button
                className="btn-hud btn-gulmohar"
                style={{ marginTop: 8 }}
                onClick={async () => {
                  setErr(null);
                  try {
                    setDecRes(
                      await api.m2CounterArg({
                        petitioner_submission: petSub,
                        temperature: temp,
                        top_k: topK,
                        top_p: topP,
                      }),
                    );
                  } catch (e) {
                    setErr(e instanceof Error ? e.message : 'Decoder failed');
                  }
                }}
              >
                Draft Counter-Argument
              </button>
              {decRes && (
                <div className="paper-card challenge" style={{ marginTop: 10, fontSize: '0.88rem' }}>
                  <p style={{ margin: 0 }}>{decRes.counter_argument}</p>
                  <small style={{ color: '#6b7280', display: 'block', marginTop: 6 }}>{decRes.disclaimer}</small>
                </div>
              )}
            </div>
          </div>

          {/* 3. Seq2Seq */}
          <div className="metric-tile">
            <strong style={{ color: 'var(--marigold)' }}>
              <FileText size={14} style={{ verticalAlign: 'middle' }} /> 3. Encoder-Decoder Summarizer (Issue / Ratio / Decision)
            </strong>
            <textarea
              className="hud-textarea"
              rows={5}
              style={{ marginTop: 8 }}
              value={excerpt}
              onChange={(e) => setExcerpt(e.target.value)}
            />
            <button
              className="btn-hud btn-marigold"
              style={{ marginTop: 8 }}
              onClick={async () => {
                setErr(null);
                try {
                  setS2sRes(await api.m2Summarize(excerpt));
                } catch (e) {
                  setErr(e instanceof Error ? e.message : 'Summarizer failed');
                }
              }}
            >
              Summarize Into Issue | Ratio | Decision
            </button>
            {s2sRes && (
              <div className="paper-card" style={{ marginTop: 12, fontSize: '0.88rem' }}>
                <p style={{ margin: '0 0 6px' }}><strong>Issue:</strong> {s2sRes.issue}</p>
                <p style={{ margin: '0 0 6px' }}><strong>Ratio:</strong> {s2sRes.ratio}</p>
                <p style={{ margin: 0 }}><strong>Decision:</strong> {s2sRes.decision}</p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Module 4: Offline Qwen3-1.7B Base vs QLoRA Fine-Tuned Showcase */}
      <div className="hud-card hud-card-accent-marigold">
        <span className="mono-tag tag-marigold">
          <GitCompare size={14} /> MODULE 4: OFFLINE QWEN3-1.7B (APACHE-2.0) — BASE VS. QLORA FINE-TUNED DEMO
        </span>
        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10, marginTop: 12 }}>
          <input className="hud-input" value={m4Topic} onChange={(e) => setM4Topic(e.target.value)} placeholder="Topic" />
          <input className="hud-input" value={m4Statute} onChange={(e) => setM4Statute(e.target.value)} placeholder="Statute(s)" />
        </div>
        <textarea
          className="hud-textarea"
          rows={2}
          style={{ marginTop: 10 }}
          value={m4Arg}
          onChange={(e) => setM4Arg(e.target.value)}
        />
        <button
          className="btn-hud btn-marigold"
          style={{ marginTop: 10 }}
          disabled={m4Loading}
          onClick={async () => {
            setM4Loading(true);
            setErr(null);
            try {
              setM4Cmp(await api.m4Compare(m4Topic, m4Statute, m4Arg));
            } catch (e) {
              setErr(e instanceof Error ? e.message : 'Module 4 compare failed');
            } finally {
              setM4Loading(false);
            }
          }}
        >
          {m4Loading ? 'Running Offline Base & QLoRA Models...' : 'Compare Base vs. QLoRA Critique Live'}
        </button>

        {m4Cmp && (
          <div className="arena-grid" style={{ marginTop: 14 }}>
            <div className="paper-card challenge">
              <span className="mono-tag tag-gulmohar" style={{ background: '#141B4D' }}>
                BASE QWEN3-1.7B (Score: {m4Cmp.base_critique.faculty_rubric_score}/10)
              </span>
              <p><strong>Strengths:</strong> {m4Cmp.base_critique.strengths.join(' • ')}</p>
              <p><strong>Gaps:</strong> {m4Cmp.base_critique.gaps.join(' • ')}</p>
              <p style={{ margin: 0 }}><strong>Missing Precedent:</strong> {m4Cmp.base_critique.missing_precedent}</p>
            </div>
            <div className="paper-card statute">
              <span className="mono-tag tag-neem" style={{ background: '#141B4D' }}>
                QLORA FINE-TUNED (Score: {m4Cmp.finetuned_critique.faculty_rubric_score}/10)
              </span>
              <p><strong>Strengths:</strong> {m4Cmp.finetuned_critique.strengths.join(' • ')}</p>
              <p><strong>Gaps:</strong> {m4Cmp.finetuned_critique.gaps.join(' • ')}</p>
              <p style={{ margin: 0 }}><strong>Missing Precedent:</strong> {m4Cmp.finetuned_critique.missing_precedent}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
