"use client";

/** How well an uploaded portrait or voice sample will work (backend persona_grade). */
export type GradeFactor = { key: string; label: string; score: number; weight: number; value: string; tip: string };
export type Grade = { score: number; label: "Excellent" | "Good" | "Fair" | "Poor"; summary: string; tips: string[]; factors: GradeFactor[] };

const TONE: Record<Grade["label"], string> = { Excellent: "is-excellent", Good: "is-good", Fair: "is-fair", Poor: "is-poor" };

export default function GradeCard({ title, grade, pending, problems }: { title: string; grade?: Grade | null; pending?: boolean; problems?: string[] }) {
  if (pending) return <div className="aurora-grade" aria-live="polite"><p className="aurora-grade-title">{title}</p><p className="text-ink-400">Grading…</p></div>;
  if (!grade) return null;
  return <div className={`aurora-grade ${TONE[grade.label]}`} aria-live="polite">
    <div className="aurora-grade-head">
      <p className="aurora-grade-title">{title}</p>
      <span className="aurora-grade-badge">{grade.label} · {grade.score}</span>
    </div>
    <p className="aurora-grade-summary">{grade.summary}</p>
    {problems?.length ? <ul className="aurora-grade-problems">{problems.map((p, i) => <li key={i}>{p}</li>)}</ul> : null}
    <ul className="aurora-grade-factors">
      {grade.factors.map(f => <li key={f.key} title={f.tip || undefined}>
        <span className="aurora-grade-factor">{f.label}</span>
        <span className="aurora-grade-bar"><span style={{ width: `${Math.round(f.score * 100)}%` }} className={f.score >= 0.7 ? "is-ok" : f.score >= 0.4 ? "is-meh" : "is-bad"} /></span>
        <span className="aurora-grade-value">{f.value}</span>
      </li>)}
    </ul>
    {grade.tips.length ? <ul className="aurora-grade-tips">{grade.tips.map((t, i) => <li key={i}>{t}</li>)}</ul> : null}
  </div>;
}
