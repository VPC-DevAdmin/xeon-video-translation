export const translationModes = {
  stream: { label: "Preview · early playback", description: "TBDub temporal lip sync (experimental) with playback as segments finish. Uses Fast speech settings. Rendering can take longer than the video." },
  fast: { label: "Fast · fewer speech retries", description: "TBDub temporal lip sync (experimental) with fewer speech retries. Faster completion; translated speech may finish early or leave longer pauses." },
  quality: { label: "Quality · refined speech", description: "TBDub temporal lip sync (experimental) with multiple verified speech takes. With MOSS, GPU checks flag delivery faults and request new takes. Actual speech endings and pauses guide faithful wording retries. Extra passes take longer. Review voice delivery and demanding poses before sharing." },
  dub: { label: "Audio only · preserve original video", description: "Translated speech with the original face and motion. Mouth movements remain in the source language." },
} as const;
export const mouthFallbackNotice = "The legacy renderer preserves the original mouth during difficult turns or occlusions. Those moments may not match the translated speech.";
export const tbdubNotice = "New TBDub renderer · experimental. Consistent temporal face generation; skin and facial hair can soften. Review speaker identity, head turns and lip timing before sharing.";
