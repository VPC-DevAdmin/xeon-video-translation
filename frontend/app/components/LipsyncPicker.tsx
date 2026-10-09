"use client";

import type { LipsyncBackend } from "../lib/api";

const OPTIONS: {
  code: LipsyncBackend;
  label: string;
  blurb: string;
}[] = [
  { code: "tbdub", label: "TBDub · temporal lip sync", blurb: "New GPU renderer. Consistent face motion; experimental, facial texture can soften." },
  { code: "none", label: "None (dub over)", blurb: "Instant, no lipsync. Mouth stays in source language." },
  { code: "wav2lip", label: "Wav2Lip", blurb: "2020. ~30–60s for a 3s clip on Xeon. Mediocre quality." },
  { code: "musetalk", label: "MuseTalk", blurb: "V1.5 on CPU. Better quality than Wav2Lip but slow — projected ~6–18 min per 3s clip." },
  { code: "latentsync", label: "LatentSync", blurb: "Legacy GPU renderer. Available for comparisons; difficult turns can retain the original mouth." },
];

export function LipsyncPicker({
  value,
  onChange,
}: {
  value: LipsyncBackend;
  onChange: (backend: LipsyncBackend) => void;
}) {
  const current = OPTIONS.find((o) => o.code === value);
  return (
    <div className="flex flex-col gap-2">
      <label className="text-sm font-medium text-ink-300">Lipsync backend</label>
      <select
        className="bg-ink-700 border border-ink-600 rounded px-3 py-2 text-ink-200
                   focus:outline-none focus:ring-2 focus:ring-accent"
        value={value}
        onChange={(e) => onChange(e.target.value as LipsyncBackend)}
      >
        {OPTIONS.map((o) => (
          <option key={o.code} value={o.code}>
            {o.label}
          </option>
        ))}
      </select>
      {current && (
        <p className="text-xs text-ink-400">{current.blurb}</p>
      )}
    </div>
  );
}
