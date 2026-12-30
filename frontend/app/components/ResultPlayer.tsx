"use client";

import { StreamPlayer } from "./StreamPlayer";
import type { JobRecord } from "../lib/api";

export function ResultPlayer({ job }: { job: JobRecord | null }) {
  return job?.status === "completed" ? <StreamPlayer key={job.job_id} job={job} progress={null} ended /> : null;
}
