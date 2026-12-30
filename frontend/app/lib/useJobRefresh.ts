"use client";

import { useEffect, type Dispatch, type SetStateAction } from "react";
import { getJob, type JobRecord } from "./api";

/** Completion fallback when an SSE connection drops during export. */
export function useJobRefresh(job: JobRecord | null, setJob: Dispatch<SetStateAction<JobRecord | null>>) {
  const id = job?.job_id;
  const active = !!job && ["queued", "running", "cancelling"].includes(job.status);
  useEffect(() => {
    if (!id || !active) return;
    let alive = true;
    let pending = false;
    const timer = setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        const next = await getJob(id);
        if (alive) setJob(previous => previous?.job_id === id && ["queued", "running", "cancelling"].includes(previous.status) ? next : previous);
      } catch { /* EventSource and the next poll can recover transient outages. */ }
      finally { pending = false; }
    }, 5000);
    return () => { alive = false; clearInterval(timer); };
  }, [id, active, setJob]);
}
