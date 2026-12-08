# Recording guide: your own complaint recordings

These recordings test Whisper on what the app will really receive: short, informal,
often mixed-language complaints recorded on an ordinary microphone. They complement
FLEURS, which is clean read speech.

## How to record

1. Use your phone's voice recorder or the Windows **Sound Recorder** app.
2. Speak naturally, as a customer would. Small hesitations are fine, that is realistic.
3. Record in a normal room. For 5 of them, record with background noise on purpose
   (a fan, TV, traffic, or people talking), and mark them in the `note` column.
4. Keep each clip under 30 seconds.
5. Save the files as `own_01.m4a`, `own_02.m4a`, ... (WAV, MP3, M4A, OGG all work;
   M4A/MP3 need ffmpeg installed, otherwise export as WAV).
6. Put them in `data/own_recordings/` (this folder is never uploaded to GitHub).
7. Copy `speech/own_recordings_template.csv` to `data/own_recordings/metadata.csv`.
   If you said a sentence differently from the script, edit its `transcript` to
   match exactly what you said.

Then run:

```
python -m speech.prepare_data --own data/own_recordings/metadata.csv
python -m speech.evaluate_asr --manifests data/manifests/own.csv --model openai/whisper-small --name whisper-small_own --classify
```

`--classify` also sends each transcript through the complaint classifier and reports
how many spoken complaints still got the right category (it uses the Gemini quota).

## How the transcripts are written

Hindi and Marathi words are written in Devanagari, and English words in English
letters (`Pump का motor चालू ही नहीं हो रहा`). That is how Whisper writes mixed speech.
A reference in Roman letters (`Pump ka motor chalu hi nahi ho raha`) would mark every
Hindi word as wrong even when Whisper heard it perfectly, which would make the
evaluation unfair.

Whisper may still write an English word in Devanagari (`मोटर` instead of `motor`).
That counts as an error in WER, and the error analysis tags such clips as
`english_words`, so this kind of mismatch can be reported separately.

## Consent and privacy

These recordings contain your voice. They stay on your laptop in `data/`, are excluded
from Git, and are used only for this evaluation. Delete `data/audio/own/` and
`data/own_recordings/` at any time to remove them.

## The sentences

The full list, with the language and the expected complaint category for each, is in
`speech/own_recordings_template.csv`. It has 30 complaints: 10 Hindi, 10 Marathi and
10 mixed (Hindi+English or Marathi+English), covering all seven categories, farm and
general products.
