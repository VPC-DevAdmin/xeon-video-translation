"use client";
import { useEffect, useState } from "react";
export function SourcePreview({file}: {file: File}) {
  const [url,setUrl] = useState("");
  useEffect(()=>{const next=URL.createObjectURL(file);setUrl(next);return()=>URL.revokeObjectURL(next);},[file]);
  return <video aria-label="Source video preview" className="project-source-preview" controls preload="metadata" src={url||undefined} />;
}
