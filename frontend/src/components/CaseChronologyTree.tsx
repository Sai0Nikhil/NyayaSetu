import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from 'react';
import { GitBranch, Move, RotateCcw, Sparkles, X } from 'lucide-react';
import type { ChronologyStep } from '../api/client';

interface Props {
  steps: ChronologyStep[];
  court: string;
}

interface Point {
  x: number;
  y: number;
}

const NODE_W = 192;
const NODE_H = 88;
const CANVAS_H = 244;
const BASE_CANVAS_W = 856;

const DEFAULT_POSITIONS: Point[] = [
  { x: 14, y: 24 },
  { x: 226, y: 126 },
  { x: 438, y: 24 },
  { x: 650, y: 126 },
];

function getInitialPositions(count: number): Point[] {
  return Array.from({ length: count }, (_, idx) => {
    const preset = DEFAULT_POSITIONS[idx];
    if (preset) return { ...preset };
    // Position linked parallel/branching court proceedings on lower row
    return {
      x: 438 + (idx - 4) * 212,
      y: 232,
    };
  });
}

export const CaseChronologyTree: React.FC<Props> = ({ steps, court }) => {
  const markerUid = useId().replace(/:/g, '');
  const markerId = `chrono-arrow-${markerUid}`;
  const canvasRef = useRef<HTMLDivElement | null>(null);
  const rafRef = useRef<number | null>(null);
  const canvasH = steps.length > 4 ? 338 : CANVAS_H;

  const [positions, setPositions] = useState<Point[]>(() => getInitialPositions(steps.length));
  const positionsRef = useRef<Point[]>(positions);
  const [draggingIdx, setDraggingIdx] = useState<number | null>(null);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(0);
  const [springMode, setSpringMode] = useState<boolean>(false);

  const commitPositions = useCallback((next: Point[]) => {
    positionsRef.current = next;
    setPositions(next);
  }, []);

  const dragRef = useRef<{
    idx: number;
    pointerId: number;
    startClientX: number;
    startClientY: number;
    origX: number;
    origY: number;
    moved: boolean;
  } | null>(null);

  useEffect(() => {
    commitPositions(getInitialPositions(steps.length));
    setSelectedIdx(steps.length > 0 ? 0 : null);
    setDraggingIdx(null);
  }, [steps, commitPositions]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
      }
    };
  }, []);

  const stopAnimation = useCallback(() => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
  }, []);

  const animateBackToAnchor = useCallback(
    (targetIdx?: number) => {
      stopAnimation();
      const targets = getInitialPositions(steps.length);
      const stepFrame = () => {
        let done = true;
        const next = positionsRef.current.map((pt, idx) => {
          if (targetIdx !== undefined && idx !== targetIdx) return pt;
          const anchor = targets[idx] || pt;
          const dx = anchor.x - pt.x;
          const dy = anchor.y - pt.y;
          if (Math.hypot(dx, dy) < 0.75) {
            return { ...anchor };
          }
          done = false;
          return {
            x: pt.x + dx * 0.24,
            y: pt.y + dy * 0.24,
          };
        });
        commitPositions(next);
        if (!done) {
          rafRef.current = requestAnimationFrame(stepFrame);
        } else {
          rafRef.current = null;
        }
      };
      rafRef.current = requestAnimationFrame(stepFrame);
    },
    [steps.length, stopAnimation, commitPositions],
  );

  const handleReset = () => {
    animateBackToAnchor(undefined);
  };

  const handlePointerDown = (idx: number, e: React.PointerEvent<HTMLDivElement>) => {
    stopAnimation();
    const pt = positionsRef.current[idx];
    if (!pt) return;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Synthetic PointerEvents without a registered pointerId may ignore capture safely
    }
    dragRef.current = {
      idx,
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      origX: pt.x,
      origY: pt.y,
      moved: false,
    };
    setDraggingIdx(idx);
  };

  const handlePointerMove = (idx: number, e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.idx !== idx || drag.pointerId !== e.pointerId) return;

    const dx = e.clientX - drag.startClientX;
    const dy = e.clientY - drag.startClientY;
    if (!drag.moved && Math.hypot(dx, dy) > 6) {
      drag.moved = true;
    }

    const canvasW = Math.max(BASE_CANVAS_W, canvasRef.current?.clientWidth || BASE_CANVAS_W);
    const nextX = Math.min(Math.max(8, drag.origX + dx), canvasW - NODE_W - 8);
    const nextY = Math.min(Math.max(8, drag.origY + dy), canvasH - NODE_H - 8);

    const next = positionsRef.current.map((pt, i) => (i === idx ? { x: nextX, y: nextY } : pt));
    commitPositions(next);
  };

  const finishPointerDrag = (idx: number, e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.idx !== idx || drag.pointerId !== e.pointerId) return;
    try {
      if (e.currentTarget.hasPointerCapture(e.pointerId)) {
        e.currentTarget.releasePointerCapture(e.pointerId);
      }
    } catch {
      // Ignore synthetic capture cleanup errors
    }

    const wasTap = !drag.moved;
    dragRef.current = null;
    setDraggingIdx(null);

    if (wasTap) {
      setSelectedIdx((prev) => (prev === idx ? null : idx));
    } else if (springMode) {
      animateBackToAnchor(idx);
    }
  };

  const edges = useMemo(() => {
    const idToIdx = new Map<string, number>();
    steps.forEach((s, idx) => idToIdx.set(s.step_id, idx));

    const list: Array<{ key: string; d: string; sx: number; sy: number; tx: number; ty: number; active: boolean }> = [];
    for (let j = 1; j < steps.length; j += 1) {
      const targetStep = steps[j];
      const pIdx =
        targetStep.parent_id && idToIdx.has(targetStep.parent_id)
          ? (idToIdx.get(targetStep.parent_id) as number)
          : j - 1;
      const a = positions[pIdx];
      const b = positions[j];
      if (!a || !b) continue;
      const sx = a.x + NODE_W;
      const sy = a.y + NODE_H / 2;
      const tx = b.x;
      const ty = b.y + NODE_H / 2;
      const curve = Math.max(46, Math.abs(tx - sx) * 0.48);
      const cx1 = sx + curve;
      const cx2 = tx - curve;
      const d = `M ${sx} ${sy} C ${cx1} ${sy}, ${cx2} ${ty}, ${tx} ${ty}`;
      const active =
        draggingIdx === pIdx ||
        draggingIdx === j ||
        selectedIdx === pIdx ||
        selectedIdx === j;
      list.push({
        key: `${steps[pIdx].step_id}-${targetStep.step_id}`,
        d,
        sx,
        sy,
        tx,
        ty,
        active,
      });
    }
    return list;
  }, [steps, positions, draggingIdx, selectedIdx]);

  if (!steps || steps.length === 0) return null;

  const isSupremeCourt = court.toLowerCase().includes('supreme court');
  const selectedStep = selectedIdx !== null ? steps[selectedIdx] : null;
  const minWidth = Math.max(BASE_CANVAS_W, steps.length > 4 ? 868 : steps.length * 214);

  return (
    <section className="chrono-tree-wrap" aria-label="Interactive Chronological Case Tree">
      <div className="chrono-header">
        <div className="chrono-title-group">
          <span className="chrono-badge">
            <GitBranch size={13} />
            {steps.length > 4
              ? 'Cross-Court Matter Lineage'
              : isSupremeCourt
              ? 'Supreme Court Chronology'
              : `${court} Chronology`}
          </span>
          <span className="chrono-hint">Drag nodes to move · Tap a node for details</span>
        </div>

        <div className="chrono-controls">
          <button
            type="button"
            className={`chrono-ctrl-btn ${springMode ? 'active' : ''}`}
            onClick={() => setSpringMode((prev) => !prev)}
            title="Toggle between Free Move and Spring Bounce"
          >
            {springMode ? <Sparkles size={13} /> : <Move size={13} />}
            {springMode ? 'Spring Bounce' : 'Free Move'}
          </button>
          <button
            type="button"
            className="chrono-ctrl-btn"
            onClick={handleReset}
            title="Reset tree layout"
          >
            <RotateCcw size={13} />
            Reset Tree
          </button>
        </div>
      </div>

      <div className="chrono-scroll-track">
        <div
          ref={canvasRef}
          className="chrono-canvas"
          style={{ minWidth: `${minWidth}px`, height: `${canvasH}px` }}
        >
          <svg className="chrono-svg" viewBox={`0 0 ${minWidth} ${canvasH}`} preserveAspectRatio="none">
            <defs>
              <marker
                id={markerId}
                markerWidth="8"
                markerHeight="8"
                refX="7"
                refY="4"
                orient="auto"
              >
                <path d="M 0 1 L 7 4 L 0 7 z" fill="#1F5146" />
              </marker>
            </defs>

            {edges.map((edge) => (
              <g key={edge.key}>
                <path
                  d={edge.d}
                  className={`chrono-edge-base ${edge.active ? 'active' : ''}`}
                  markerEnd={`url(#${markerId})`}
                />
                <path d={edge.d} className="chrono-edge-flow" />
                <circle cx={edge.sx} cy={edge.sy} r={3.5} className="chrono-port-dot" />
                <circle cx={edge.tx} cy={edge.ty} r={3.5} className="chrono-port-dot" />
              </g>
            ))}
          </svg>

          {steps.map((step, idx) => {
            const pt = positions[idx] || { x: 14 + idx * 212, y: 24 };
            const isDragging = draggingIdx === idx;
            const isSelected = selectedIdx === idx;
            return (
              <div
                key={step.step_id}
                role="button"
                tabIndex={0}
                data-node-idx={idx}
                data-step-id={step.step_id}
                aria-pressed={isSelected}
                aria-label={`${step.stage} (${step.year_label}): ${step.short_label}`}
                className={`chrono-node chrono-node-${step.step_id} ${isDragging ? 'dragging' : ''} ${
                  isSelected ? 'selected' : ''
                }`}
                style={{
                  width: `${NODE_W}px`,
                  height: `${NODE_H}px`,
                  transform: `translate3d(${pt.x}px, ${pt.y}px, 0)`,
                }}
                onPointerDown={(e) => handlePointerDown(idx, e)}
                onPointerMove={(e) => handlePointerMove(idx, e)}
                onPointerUp={(e) => finishPointerDrag(idx, e)}
                onPointerCancel={(e) => finishPointerDrag(idx, e)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    setSelectedIdx((prev) => (prev === idx ? null : idx));
                  }
                }}
              >
                <div className="chrono-node-top">
                  <span className="chrono-node-stage">{step.stage}</span>
                  <span className="chrono-node-year">{step.year_label}</span>
                </div>
                <div className="chrono-node-label">{step.short_label}</div>
              </div>
            );
          })}
        </div>
      </div>

      {selectedStep && (
        <div className="chrono-detail-box" role="region" aria-label="Selected Chronology Node Detail">
          <div className="chrono-detail-head">
            <div>
              <span className="mono-tag tag-pine" style={{ marginRight: 8 }}>
                {selectedStep.year_label}
              </span>
              <strong>{selectedStep.stage}:</strong> {selectedStep.short_label}
            </div>
            <button
              type="button"
              className="chrono-detail-close"
              onClick={() => setSelectedIdx(null)}
              aria-label="Close stage detail"
            >
              <X size={14} />
            </button>
          </div>
          <p className="chrono-detail-text">{selectedStep.detail}</p>
        </div>
      )}
    </section>
  );
};
