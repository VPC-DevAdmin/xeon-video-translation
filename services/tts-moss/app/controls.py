"""Validated text conditioning; display/verification text remains unchanged."""
import re


def conditioned_text(text, phonemes, pauses):
    words=text.split()
    inserts={p.after_word:p.seconds for p in pauses}
    if len(inserts)!=len(pauses) or any(not 0<i<len(words) for i in inserts):
        raise ValueError("Pause anchors must be unique internal word boundaries")
    replace=lambda value:value
    if phonemes:
        pattern=re.compile(r"(?<!\w)(?:"+"|".join(re.escape(k) for k in sorted(phonemes,key=len,reverse=True))+r")(?!\w)",re.I)
        hints={k.casefold():v for k,v in phonemes.items()}
        replace=lambda value:pattern.sub(lambda m:"/"+hints[m.group().casefold()]+"/",value)
    if not pauses:return replace(text)
    # Apply term hints to speech chunks before adding reserved pause markers.
    # A perfectly ordinary hint for the word "pause" must not edit a control.
    chunks=[];first=0
    for index in sorted(inserts):
        chunks.extend([replace(' '.join(words[first:index])),f"[pause {inserts[index]:.2f}s]"])
        first=index
    chunks.append(replace(' '.join(words[first:])))
    return ' '.join(chunks)


def messages(processor, text, reference, language, *, style, tokens, mode, reference_text):
    instruction="Speak naturally, warmly and conversationally." if style=="conversational" else None
    kwargs=dict(text=text,reference=[reference],language=language)
    if instruction: kwargs["instruction"]=instruction
    if tokens is not None: kwargs["tokens"]=tokens
    if mode=="continuation":
        if not reference_text.strip():raise ValueError("Continuation requires the exact reference transcript")
        kwargs["text"]=reference_text.strip()+" "+text
        if tokens is not None:kwargs["tokens"]+=len(reference)
        return [processor.build_user_message(**kwargs),processor.build_assistant_message(audio_codes_list=[reference])]
    return [processor.build_user_message(**kwargs)]
