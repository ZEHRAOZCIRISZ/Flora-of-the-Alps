"""English text-to-speech with pluggable backends.

Order tried in --tts auto mode:
  1. pyttsx3   (offline; Windows SAPI5 / macOS NSSpeech / Linux espeak)
  2. gTTS      (online, Google voice)          pip install gTTS
  3. edge-tts  (online, Microsoft neural voice) pip install edge-tts
  4. espeak-ng / espeak / macOS `say` command line
  5. none      -> silent track with *estimated* durations (captions still shown)
"""
import os
import shutil
import subprocess
import wave
import asyncio

WPS = 2.55          # estimated words per second for the silent fallback
GAP = 0.35          # pause between segments (s)
SR = 22050


def _run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _to_wav(src, dst):
    _run(['ffmpeg', '-y', '-i', src, '-ar', str(SR), '-ac', '1', '-sample_fmt', 's16', dst])


def _silence(dst, dur):
    _run(['ffmpeg', '-y', '-f', 'lavfi', '-i', f'anullsrc=r={SR}:cl=mono', '-t', f'{dur:.3f}',
          '-sample_fmt', 's16', dst])


def _dur(path):
    with wave.open(path, 'rb') as w:
        return w.getnframes() / float(w.getframerate())


class Backend:
    name = 'none'

    def available(self):
        return True

    def synth(self, text, out_wav, tmp):
        raise NotImplementedError


class Pyttsx3(Backend):
    name = 'pyttsx3'

    def __init__(self, rate=165, voice_hint='english'):
        self.rate, self.voice_hint = rate, voice_hint
        self.engine = None

    def available(self):
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty('rate', self.rate)
            for v in self.engine.getProperty('voices'):
                if self.voice_hint in (v.name + ' ' + str(v.languages)).lower():
                    self.engine.setProperty('voice', v.id)
                    break
            return True
        except Exception:
            return False

    def synth(self, text, out_wav, tmp):
        raw = tmp + '.aiff' if os.uname().sysname == 'Darwin' else tmp + '.wav'
        self.engine.save_to_file(text, raw)
        self.engine.runAndWait()
        _to_wav(raw, out_wav)


class GTTS(Backend):
    name = 'gtts'

    def available(self):
        try:
            import gtts  # noqa
            return True
        except Exception:
            return False

    def synth(self, text, out_wav, tmp):
        from gtts import gTTS
        gTTS(text=text, lang='en').save(tmp + '.mp3')
        _to_wav(tmp + '.mp3', out_wav)


class EdgeTTS(Backend):
    name = 'edge'

    def __init__(self, voice='en-US-AriaNeural'):
        self.voice = voice

    def available(self):
        try:
            import edge_tts  # noqa
            return True
        except Exception:
            return False

    def synth(self, text, out_wav, tmp):
        import edge_tts

        async def go():
            await edge_tts.Communicate(text, self.voice).save(tmp + '.mp3')
        asyncio.run(go())
        _to_wav(tmp + '.mp3', out_wav)


class CLI(Backend):
    name = 'cli'

    def __init__(self):
        self.exe = shutil.which('espeak-ng') or shutil.which('espeak')
        self.say = shutil.which('say')

    def available(self):
        return bool(self.exe or self.say)

    def synth(self, text, out_wav, tmp):
        if self.exe:
            _run([self.exe, '-s', '150', '-w', out_wav, text])
            _to_wav(out_wav, out_wav + '.tmp.wav')
            os.replace(out_wav + '.tmp.wav', out_wav)
        else:
            _run([self.say, '-o', tmp + '.aiff', text])
            _to_wav(tmp + '.aiff', out_wav)


class Silent(Backend):
    name = 'none'

    def synth(self, text, out_wav, tmp):
        n = len(text.split())
        _silence(out_wav, n / WPS + 0.5)


def pick_backend(choice='auto'):
    table = {'pyttsx3': Pyttsx3, 'gtts': GTTS, 'edge': EdgeTTS, 'espeak': CLI, 'none': Silent}
    if choice != 'auto':
        b = table[choice]()
        if not b.available():
            raise RuntimeError(f'TTS backend "{choice}" is not available on this machine')
        return b
    for cls in (Pyttsx3, GTTS, EdgeTTS, CLI):
        b = cls()
        if b.available():
            return b
    return Silent()


def build_track(texts, workdir, backend):
    """Synthesize each text, return (wav_path, [(start, end), ...], total_duration)."""
    os.makedirs(workdir, exist_ok=True)
    wavs, times, t = [], [], 0.0
    for i, tx in enumerate(texts):
        out = os.path.join(workdir, f'seg{i:02d}.wav')
        try:
            backend.synth(tx, out, os.path.join(workdir, f'tmp{i:02d}'))
        except Exception as e:        # one failed segment must not kill the video
            print(f'  [tts] segment {i} failed ({e}); using silence')
            Silent().synth(tx, out, '')
        d = _dur(out)
        times.append((t, t + d))
        wavs.append(out)
        t += d + GAP
    final = os.path.join(workdir, 'narration.wav')
    gap = os.path.join(workdir, 'gap.wav')
    _silence(gap, GAP)
    with wave.open(final, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        for p in wavs:
            for src in (p, gap):
                with wave.open(src, 'rb') as r:
                    w.writeframes(r.readframes(r.getnframes()))
    return final, times, t
