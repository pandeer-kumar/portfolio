---
title: "How speech models stream: chunked encoders, latency budgets, and the end-of-turn problem"
hook: "People answer each other after about 230 ms; a voice agent built from batch components takes seconds. Streaming each stage fixes most of the gap, but the biggest remaining wait is deciding the user has finished speaking, and silence alone is a poor signal."
domain: "Multimodal"
format: deep-dive
tags: [speech, streaming-asr, voice-agents, latency, turn-taking]
readTime: "17 min"
date: 2026-12-15
aiGenerated: true
---

A voice conversation is unforgiving about time. In natural conversation, the average gap between one person finishing and the other starting is about 230 milliseconds, measured across ten languages by Stivers and colleagues in 2009 and cited by the Moshi paper as its target. Text chat tolerates a second or two of delay; speech does not. A voice agent that pauses for two seconds before answering feels broken, and one that starts answering while the user is still thinking feels rude.

Speech models were mostly not designed for this. Whisper, one of the most widely used open speech recognizers, processes 30-second windows of audio at once. Most language models generate a full reply before anything else happens, and most speech synthesizers turn a full text into audio. Chaining batch components gives a system whose latency is the sum of every stage's full processing time.

Making speech systems stream means three separate things: making each model produce output before its input is complete, overlapping the stages so each starts as soon as the previous one has something to give it, and deciding when the user has finished speaking. This article covers each of them: how streaming speech recognizers process audio in chunks, how a batch model like Whisper can be made to stream, where the time goes in a cascaded voice agent, why end-of-turn detection is the hardest part, and how full-duplex models like Moshi remove the idea of turns altogether.

```mermaid
flowchart LR
    U["User speaks"] -->|"audio frames"| A["Streaming ASR"]
    A -->|"partial words"| E["End-of-turn detector"]
    E -->|"turn is over"| L["LLM"]
    L -->|"first clause"| T["Streaming TTS"]
    T -->|"audio chunks"| P["Playback"]
    U -->|"audio in, audio out together"| D["Full-duplex model"]
    D -->|"speech or silence every frame"| P
```

*Two architectures: a cascade of streaming components with an explicit end-of-turn decision, and a single full-duplex model that listens and speaks continuously.*

## Part 1: Streaming speech recognition

### What streaming means for an encoder

A speech recognizer's encoder turns audio features into representations that a decoder maps to text. An offline encoder sees the whole utterance, so the representation of each moment can draw on everything said before and after it. A streaming encoder must produce representations while the audio is still arriving, which means each moment can only use what has already been heard plus, at most, a small amount of the future.

The standard way to do this with transformer encoders is chunking. Audio is split into fixed chunks, and attention for frames in a chunk is restricted to the chunk itself, some number of previous chunks (left context) and optionally a little of the next chunk (right context, or lookahead). The left context gives the model history; the lookahead gives it a glimpse of what comes next, at the cost of waiting for it to arrive.

### The algorithmic latency of a chunk

The minimum time between a word being spoken and the recognizer being able to emit it is set by the chunk structure before any computation happens. A word at the start of a chunk has to wait for the rest of the chunk to arrive, then for the lookahead. Larger chunks and more lookahead improve accuracy, because the model sees more context, and increase latency, because it waits longer. Compute time adds on top.

### Emformer: an example of the trade-off

Emformer, from Meta, is an encoder designed for low-latency streaming recognition. It distills long-range history into an augmented memory bank, so attention over the past stays cheap, and caches the keys and values computed for the left context, so they are not recomputed with each chunk. On LibriSpeech, it reported a word error rate of 2.50% on test-clean and 5.62% on test-other at an average latency of 960 ms. At an average latency of 80 ms, the error rates rose to 3.01% and 7.09%. That is the trade-off in one model: an eighth of the latency for about a fifth more errors on clean speech and a quarter more on harder speech.

```mermaid
flowchart LR
    M["Memory bank: summary of older audio"] -->|"attended cheaply"| C["Current chunk"]
    LC["Left context: recent chunks, cached K and V"] -->|"attended"| C
    R["Lookahead: a little future audio"] -->|"attended, costs waiting"| C
    C -->|"encoder output"| D["Decoder emits words"]
    D -->|"next chunk arrives"| C
```

*A chunked streaming encoder: each chunk attends to cached recent history, a compact memory of older audio, and optionally a little lookahead, which buys accuracy at the price of waiting.*

### Partial and final results

Streaming recognizers usually emit two kinds of output: partial hypotheses, which may change as more audio arrives, and final results, which will not. A user interface can show partials as the user speaks. Downstream components that act on text, such as an LLM or a tool call, generally need finals, or need to tolerate revision. The delay between a word being spoken and it becoming final is the latency that matters for the pipeline.

> **What to remember:** Streaming encoders process audio in chunks with limited left context and optional lookahead. Chunk size and lookahead trade accuracy for latency: Emformer went from 2.50% to 3.01% word error on LibriSpeech test-clean when its average latency fell from 960 ms to 80 ms.

## Part 2: Making a batch model stream

### Whisper's shape

Whisper was trained on sequences of up to 30 seconds that contain one full sentence, and it produces punctuation and word-level timestamps. It has no native streaming mode. Running it on short fixed segments works poorly: a content-unaware split can cut a word in the middle, and a model trained on whole sentences behaves worse on fragments.

### Whisper-Streaming and local agreement

Whisper-Streaming (Macháček, Dabre and Bojar, 2023) turns Whisper into a streaming recognizer without retraining it. It keeps an audio buffer that always starts at the beginning of a sentence. Each time a new chunk of audio arrives, it appends the chunk and re-transcribes the whole buffer. The previously confirmed text is passed as a prompt, so the model continues from it.

Deciding what to confirm uses a policy called LocalAgreement-2: the longest common prefix of the transcripts from two consecutive updates is confirmed and emitted. If two runs over growing audio agree on a stretch of words, those words are unlikely to change. When a sentence is confirmed, the buffer is trimmed past it, keeping the re-transcription cost bounded.

The cost is latency. Because confirmation needs two consecutive updates to agree, the paper found the average latency, ignoring compute time, was about twice the chunk size. On an unsegmented long-form test set, the full system reached 3.3 seconds of latency. That is fine for live captions of a conference talk, the use case the authors demonstrated, and much too slow for a conversational turn.

```mermaid
flowchart TD
    N["New audio chunk"] -->|"append"| B["Buffer from sentence start"]
    B -->|"re-run Whisper, confirmed text as prompt"| H["New hypothesis"]
    H -->|"compare with previous hypothesis"| LA["Longest common prefix"]
    LA -->|"emit as confirmed"| O["Final words"]
    LA -->|"sentence complete"| TR["Trim buffer past it"]
    TR -->|"wait for next chunk"| N
```

*Local agreement: re-transcribe a growing buffer and confirm only what two consecutive runs agree on, which costs about two chunks of delay.*

### When this approach is the right one

Wrapping a batch model in a streaming policy is attractive because it keeps the batch model's accuracy and language coverage without training a streaming model. It fits captioning, meeting transcription and any setting where a few seconds of delay are acceptable. For an interactive agent, where every hundred milliseconds counts, natively streaming recognizers with small chunks are the usual choice, accepting some accuracy loss.

> **What to remember:** Whisper is a 30-second batch model. Whisper-Streaming re-transcribes a growing buffer and confirms words when two consecutive runs agree, reaching 3.3 s latency on long-form speech; that suits captioning, not conversation.

## Part 3: Where the time goes in a voice agent

### The cascade

A cascaded voice agent has four stages: speech recognition, a decision that the user has finished, a language model generating a reply, and speech synthesis. The Moshi paper describes this structure, with voice activity detection, speech recognition, text dialogue and text-to-speech as independent components, and notes that its complexity leads to latencies of several seconds between interactions.

The script below adds up the time from the user's last word to the first audio of the reply under three designs. Every component time is an assumed, illustrative figure, chosen to be plausible for a hosted system, not a measurement of any product. What the sums show is the structure, not the exact totals.

```python
stages = {
  "batch everything": [
    ("silence timeout before endpoint", 800),
    ("ASR on the whole utterance", 400),
    ("LLM full reply, 150 tokens at 60 tok/s + 300 ms first token", 300 + 150 / 60 * 1000),
    ("TTS on the whole reply", 600),
    ("network and playback buffer", 100),
  ],
  "stream every stage": [
    ("silence timeout before endpoint", 800),
    ("ASR finalizes last partial", 100),
    ("LLM first clause, 12 tokens at 60 tok/s + 300 ms first token", 300 + 12 / 60 * 1000),
    ("TTS first audio chunk", 150),
    ("network and playback buffer", 100),
  ],
  "stream + semantic endpoint": [ ... same, with a 650 ms endpoint wait ... ],
}
```

```text
batch everything: 4,700 ms
       800 ms   17%  silence timeout before endpoint
       400 ms    9%  ASR on the whole utterance
      2800 ms   60%  LLM full reply, 150 tokens at 60 tok/s + 300 ms first token
       600 ms   13%  TTS on the whole reply
       100 ms    2%  network and playback buffer
stream every stage: 1,650 ms
       800 ms   48%  silence timeout before endpoint
       100 ms    6%  ASR finalizes last partial
       500 ms   30%  LLM first clause, 12 tokens at 60 tok/s + 300 ms first token
       150 ms    9%  TTS first audio chunk
       100 ms    6%  network and playback buffer
stream + semantic endpoint: 1,500 ms
       650 ms   43%  endpoint wait with completeness classifier
       100 ms    7%  ASR finalizes last partial
       500 ms   33%  LLM first clause, 12 tokens at 60 tok/s + 300 ms first token
       150 ms   10%  TTS first audio chunk
       100 ms    7%  network and playback buffer
```

### Streaming every stage

In the batch design, the LLM's full reply dominates: the agent waits for 150 tokens before saying anything. Streaming removes this. The LLM's output is cut at the first clause or sentence boundary and sent to synthesis while the rest is still being generated; synthesis emits its first audio chunk while it works on the remainder. The recognizer, having streamed partials throughout the utterance, only needs to finalize its last words. The total falls from 4.7 seconds to 1.65.

Streaming has costs. Synthesizing clause by clause can produce prosody that does not fit the whole sentence. If the LLM's reply needs a tool call, the first clause may have to be a filler. And the pipeline must handle the user interrupting the reply, by stopping playback and discarding the rest of the generation.

### What remains

After streaming, the largest single item is the endpoint wait: the time between the user's last word and the system deciding they are done. At 800 ms, it is nearly half the total, and it is pure waiting; nothing in the pipeline can start a reply until it is over. It is also the item that cannot be fixed by faster hardware. The next part is about why it is hard to shorten.

```mermaid
flowchart LR
    W["User's last word"] -->|"endpoint wait: 650 to 800 ms"| E["Turn declared over"]
    E -->|"ASR final: 100 ms"| A["Text ready"]
    A -->|"LLM first clause: 500 ms"| L["Clause ready"]
    L -->|"TTS first chunk: 150 ms"| T["Audio ready"]
    T -->|"network: 100 ms"| P["User hears reply"]
```

*Once every stage streams, the endpoint wait is the largest item, and it is waiting rather than computing, so faster models do not shorten it.*

> **What to remember:** In a batch cascade, waiting for the full LLM reply dominates; streaming each stage and synthesizing from the first clause cuts the illustrative total from 4.7 s to 1.65 s. What remains largest is the endpoint wait, which is a decision, not a computation.

## Part 4: The end-of-turn problem

### Why silence is a poor signal

The simplest endpoint detector is a silence timeout: when voice activity detection sees no speech for some threshold, the turn is over. The Voice Activity Projection paper (Ekstedt and Skantze, 2022) names the problem with this policy: silences inside a speaker's turn are often longer than silences between turns. People pause to think, to breathe, to find a word. Any fixed threshold either cuts them off during a hesitation or makes every reply wait for the threshold.

### A simulation of the trade-off

The script simulates 20,000 user turns. Each has a Poisson-distributed number of mid-turn pauses, on average two, with lengths drawn from a log-normal distribution with a median of 350 ms and a long tail. These distributions are assumptions, chosen to have the property the VAP paper describes; real distributions depend on the speaker, the language and the task. A turn is "cut off" if any of its mid-turn pauses exceeds the detector's threshold, because the agent would start talking during the hesitation.

```text
mid-turn pauses: mean 445 ms, 31% over 500 ms, 7% over 1 s; 86% of turns have at least one

silence timeout only:
  timeout  turns cut off  added wait at end
    300 ms          68.9%             300 ms
    500 ms          45.7%             500 ms
    800 ms          20.9%             800 ms
   1200 ms           7.5%            1200 ms
   2000 ms           1.2%            2000 ms
```

No threshold is good. At 300 ms, close to human response timing, the agent interrupts more than two thirds of turns. At 2 seconds, it almost never interrupts but every reply waits 2 seconds. The commonly used values around 500–800 ms are compromises that are both slow and rude: they add most of a second to every reply and still cut off a fifth to nearly half of turns.

### Adding what the words say

Humans do not wait for silence. They predict the end of a turn from what is being said and how: whether the sentence is grammatically complete, whether the intonation falls, whether a question has been asked. A detector can use some of the same signals. The simplest version is a classifier that reads the transcript so far and judges whether it is a complete utterance. When it judges the utterance complete, the system waits only a short time; when not, it waits longer.

The simulation adds such a classifier with varying accuracy. One assumption matters: a quarter of mid-turn pauses come after text that genuinely looks complete, as in "I want to book a flight." followed by "To Paris, on Tuesday." A classifier that reads only words cannot tell those pauses from a real end.

```text
silence + completeness classifier (250 ms if 'complete', 1,500 ms otherwise):
 accuracy  turns cut off  mean wait at end
      70%          42.9%            628 ms
      85%          37.4%            439 ms
      95%          33.1%            312 ms
      99%          31.2%            263 ms

silence + completeness classifier (600 ms if 'complete', 1,500 ms otherwise):
 accuracy  turns cut off  mean wait at end
      70%          18.2%            873 ms
      85%          15.1%            734 ms
      95%          13.6%            648 ms
      99%          13.0%            610 ms
```

Two things show up. First, a good classifier with a moderate short wait improves on silence alone in both respects at once: at 95% accuracy and 600 ms, it cuts off 13.6% of turns with a mean wait of 648 ms, against 20.9% and 800 ms for an 800 ms silence timeout. Second, accuracy has a floor. Even a 99% accurate classifier cuts off 13% of turns at 600 ms and 31% at 250 ms, because the pauses after complete-looking sentences are indistinguishable from turn ends by the words alone. Getting below that floor needs other signals: prosody, such as falling or rising pitch; dialogue context, such as whether the agent asked a question that has now been answered; and predictions about what the speaker will do next.

```mermaid
flowchart TD
    S["Silence detected"] -->|"how long?"| T{"Past threshold?"}
    T -->|"no"| K["Keep listening"]
    T -->|"yes, check words"| C{"Transcript looks complete?"}
    C -->|"yes"| Short["Short wait, then reply"]
    C -->|"no"| Long["Long wait, then reply"]
    P["Prosody and dialogue context"] -->|"adjust confidence"| C
    Short -->|"user resumes speaking"| I["Stop, yield the turn"]
```

*A practical end-of-turn detector: silence starts the decision, a completeness judgement sets how long to wait, other signals adjust it, and resumed speech must cancel the reply.*

### Predicting instead of detecting

Voice Activity Projection reframes the problem. Instead of deciding after the fact whether a silence ends a turn, a model predicts, at every frame, the voice activity of both speakers over the next 2 seconds. The paper discretizes this window into four bins per speaker, of 200, 400, 600 and 800 ms, giving 256 possible future states, and trains the model on recorded conversations from the Switchboard corpus without any labels beyond who was speaking when. Turn shifts and backchannels, short responses like "mm-hm" that do not take the turn, fall out as predictions about who will be speaking shortly. Because it is trained on audio, the model can use prosody as well as content.

The idea generalizes: the end-of-turn decision is a prediction about the near future of a conversation, and the best signal for it is a model of how conversations go, not a timer. A predictive model can also act early: if it is confident the user is about to finish, the pipeline can start preparing a reply speculatively during the final words, and discard the work if the user keeps going, trading some wasted computation for a shorter visible gap.

### Handling mistakes

No detector will be perfect, so the system must recover when it is wrong. If the agent starts speaking and the user resumes, it should stop quickly and listen, which requires the speech recognizer and voice activity detection to keep running during playback, with echo cancellation so the agent does not hear itself. If the agent waits too long, there is little to recover; the latency has already been spent. This asymmetry is why many systems err toward waiting, and why better detectors matter.

> **What to remember:** Pauses inside a turn are often longer than the gap at its end, so any silence timeout trades interruptions against delay. In the simulation, 800 ms of silence cut off 21% of turns; a 95%-accurate completeness classifier with a 600 ms wait cut off 14% with a 648 ms mean wait. Words alone hit a floor; prosody, context and prediction (as in Voice Activity Projection) go further.

## Part 5: Full-duplex models remove the turn

### Moshi's design

Moshi, from Kyutai, takes a different approach. Rather than a cascade with explicit turns, it is a single model that processes the user's audio and generates its own audio at the same time, as two parallel token streams. It always listens and always generates sound, either speech or silence. There is no end-of-turn decision: whether to speak at any moment is part of what the model generates, learned from natural conversations with overlaps and interruptions.

Its components are designed for streaming. Mimi, its neural audio codec, is causal for both encoding and decoding, with an initial frame size and overall stride of 80 ms: given the first 80 ms of audio, it produces one latent timestep, which decodes to 80 ms of output audio. Its token streams run at 12.5 Hz, one step per 80 ms. Moshi also predicts time-aligned text tokens before its audio tokens, which the authors call Inner Monologue; it improves the linguistic quality of the generated speech, and the same mechanism can provide streaming speech recognition and text-to-speech.

The paper reports a theoretical latency of 160 ms, with the final model trained with an acoustic delay of one step, and 200 ms in practice. That is below the 230 ms average human gap it cites.

```mermaid
flowchart LR
    UA["User audio, every 80 ms"] -->|"Mimi encoder"| UT["User token stream"]
    UT -->|"read jointly"| M["Moshi: one model, two streams"]
    M -->|"text token first"| TX["Inner Monologue text"]
    TX -->|"then audio tokens"| MT["Moshi token stream"]
    MT -->|"Mimi decoder"| MA["Moshi audio, speech or silence"]
    MT -->|"fed back each step"| M
```

*A full-duplex model reads the user's audio stream and writes its own every 80 ms; whether to speak, stay silent or backchannel is generated, not decided by a separate detector.*

### What full duplex gains and gives up

The gains are the ones the Moshi paper lists against cascades. Latency drops from seconds to a fraction of a second. Non-linguistic information that changes meaning, such as emotion, tone and non-speech sounds, is not discarded at a text bottleneck. And overlapping speech, interruptions and interjections are modelled rather than forced into turns.

What it gives up is the modularity of the cascade. A cascade can swap in a stronger text LLM, call tools between recognition and synthesis, log and inspect the text of every turn, and apply text-based safety filters at a clear point. A single speech-to-speech model has to provide reasoning, knowledge and control itself; Moshi's paper reports its spoken question-answering accuracy below that of its own text backbone, Helium, on the same questions. Many production systems therefore keep a cascade for its controllability and spend their engineering effort on streaming and end-of-turn detection, while full-duplex models are adopted where natural conversational dynamics matter most.

> **What to remember:** Moshi processes user and system audio as two simultaneous streams at 12.5 Hz with an 80 ms causal codec, with no explicit turns, and reports 160 ms theoretical and 200 ms practical latency. It keeps tone and handles overlap, at the cost of a cascade's modularity, tool use and text-level control.

## Part 6: The output side, interruptions and measurement

### Streaming synthesis

Speech synthesis has the same structure as recognition in reverse. A streaming synthesizer takes text in pieces and produces audio in chunks, and its key number is the time to the first audio chunk rather than the time to synthesize a whole reply. Two choices set it. The first is how much text to wait for before starting. Sending single words gives the earliest start but the worst prosody, because the synthesizer cannot know whether the sentence will end in a question or a statement; sending whole sentences gives natural prosody but waits for the LLM to finish each sentence. Most systems cut at clause or sentence boundaries, sometimes using a shorter first chunk to start quickly and longer later chunks to sound natural.

The second choice is how audio is produced from the model's internal representation. Neural codecs and vocoders that are causal, like Mimi, can emit audio frame by frame. Non-causal ones need some future context and so add a delay of their own. Either way, the synthesizer must produce audio faster than real time with margin, or playback will stall when the buffer runs dry; a pipeline that starts quickly but stutters is worse than one that starts slightly later and plays smoothly.

### What the agent actually said

Interruptions create a bookkeeping problem that is easy to miss. When the user cuts in, the agent stops playback, but the LLM may have generated, and the synthesizer may have rendered, several sentences that the user never heard. If the conversation history records the full generated reply, the next turn proceeds as if the user heard everything. The model may refer back to a point it never actually made, or the user may repeat a question the model believes it answered.

The fix is to track playback position and truncate the agent's turn in the history to what was actually played, ideally to the last word boundary before the interruption. This needs a mapping from audio time back to text, which word-level timestamps from the synthesizer, or alignment of the text to the audio, can provide. A cascade can do this precisely because it has text at every stage; a full-duplex model handles it implicitly, since its own output stream is part of its input.

### Measuring latency honestly

Latency numbers for voice systems are easy to state in ways that flatter them. A few practices make them comparable.

- **Measure voice to voice.** The number that matters is the time from the end of the user's speech to the start of audible reply audio, measured from recordings of both sides. Component timings logged by the server miss network, buffering and playback delays.
- **Define the end of speech carefully.** Measuring from when the voice activity detector fired, rather than from the user's last word, hides the endpoint wait, which Part 3 showed is the largest item.
- **Report percentiles, not means.** A system with a 700 ms mean and a 3-second 95th percentile feels unreliable. Tails come from long LLM first tokens, tool calls, cold starts and network jitter.
- **Measure interruptions alongside latency.** Shortening the endpoint wait always improves latency; the cost appears as the rate of cutting users off, which has to be measured on real or realistic speech, with hesitations, rather than on read sentences.
- **Test with real pauses.** Benchmarks of clean, read speech contain few hesitations, so they make silence-based detectors look better than they are in conversation.

> **What to remember:** Streaming synthesis trades prosody against time to first audio, and must stay faster than real time to avoid stalls. After an interruption, truncate the agent's turn in the history to what was actually played. Measure voice to voice from the user's last word, report percentiles, and track the cut-off rate alongside latency.

## Trade-offs and limitations

- **Chunk size against accuracy.** Smaller chunks and less lookahead lower latency and raise error rates, as Emformer's 80 ms and 960 ms configurations show.
- **Batch models wrapped for streaming.** Local agreement keeps Whisper's quality but costs about two chunks of delay plus compute; good for captions, too slow for turn-taking.
- **Clause-level synthesis.** Starting speech from the first clause hides LLM latency but can produce prosody that does not fit the whole reply, and requires handling interruptions mid-reply.
- **Endpoint thresholds.** Any fixed silence timeout trades interruptions against delay. Completeness classifiers help but hit a floor where complete-looking sentences are followed by more speech.
- **The simulations are illustrative.** The latency budget's component times and the pause distributions are assumptions; they show the structure of the trade-offs, not the numbers of any real system or population of speakers.
- **Full-duplex models.** They remove turn detection and reach human-like latency, but give up the cascade's swappable components, tool calls and text-level inspection.
- **Echo and barge-in.** Listening while speaking needs echo cancellation; without it, the agent's own voice triggers its turn detector.

## Common misconceptions or mistakes

- **"Faster models fix voice latency."** Once stages stream, the largest wait is the endpoint decision, which is waiting, not computing.
- **"Silence means the user is done."** Silences inside turns are often longer than silences between them; a timeout either interrupts or delays.
- **"Whisper can stream if you feed it short segments."** Cutting audio blindly splits words and gives the model fragments it was not trained on; streaming wrappers re-transcribe and confirm, at a latency cost.
- **"Streaming ASR output is final."** Partials change as more audio arrives; acting on them requires tolerating revisions.
- **"A completeness classifier solves end-of-turn."** It cannot distinguish a complete sentence followed by more speech from a real end; prosody and context are needed too.
- **"Full duplex is strictly better."** It wins on latency and conversational dynamics, and loses the modularity, tool use and control of a cascade.

## Sources

- Défossez et al., "Moshi: a speech-text foundation model for real-time dialogue" (Kyutai, 2024): https://arxiv.org/abs/2410.00037
- Macháček, Dabre and Bojar, "Turning Whisper into Real-Time Transcription System" (IJCNLP-AACL 2023 demo): https://arxiv.org/abs/2307.14743
- Shi et al., "Emformer: Efficient Memory Transformer Based Acoustic Model For Low Latency Streaming Speech Recognition" (ICASSP 2021): https://arxiv.org/abs/2010.10759
- Ekstedt and Skantze, "Voice Activity Projection: Self-supervised Learning of Turn-taking Events" (Interspeech 2022): https://arxiv.org/abs/2205.09812
- Stivers et al., "Universals and cultural variation in turn-taking in conversation," PNAS 106(26), 2009, as cited in the Moshi paper for the 230 ms average gap: https://doi.org/10.1073/pnas.0903616106
