export const translationModes = {
  stream: { label: "Preview · early playback", description: "Start watching as sections finish. Uses faster speech settings; pauses and delivery may be less refined. Processing can still take longer than the source video." },
  fast: { label: "Fast · fewer speech retries", description: "Fewer speech retries for faster completion. Translated speech may finish early or leave longer pauses." },
  quality: { label: "Quality · refined speech", description: "Extra speech takes and timing checks for more natural delivery. Play completed sections while rendering continues; download after final export. Takes longer; review pronunciation, speaker identity and head turns before sharing." },
  dub: { label: "Audio only · preserve original video", description: "Translate the speech while keeping every original video frame. Mouth movements remain in the source language." },
} as const;
export const mouthFallbackNotice = "During difficult head turns or occlusions, the legacy renderer may retain original mouth movements that do not match the translated speech.";
export const tbdubNotice = "AI lip sync can soften skin and facial hair or introduce artifacts during head turns. Review the result before sharing.";
