/** Browser text-to-speech via the Web Speech API (speechSynthesis). */
import { useCallback, useEffect, useState } from 'react';

export function useSpeech(voiceURI: string, rate: number) {
  const supported = typeof window !== 'undefined' && 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;
  const [voices, setVoices] = useState<SpeechSynthesisVoice[]>([]);
  const [speaking, setSpeaking] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!supported) return;
    const load = () => setVoices(window.speechSynthesis.getVoices());
    load();
    window.speechSynthesis.addEventListener('voiceschanged', load);
    return () => {
      window.speechSynthesis.removeEventListener('voiceschanged', load);
      window.speechSynthesis.cancel();
    };
  }, [supported]);

  const stop = useCallback(() => {
    if (!supported) return;
    window.speechSynthesis.cancel();
    setSpeaking(false);
  }, [supported]);

  const speak = useCallback(
    (text: string) => {
      if (!supported) {
        setError('Text-to-speech is not supported in this browser.');
        return;
      }
      const clean = text.trim();
      if (!clean) return;
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(clean);
      const voice = voices.find((v) => v.voiceURI === voiceURI);
      if (voice) {
        u.voice = voice;
        u.lang = voice.lang;
      }
      u.rate = rate;
      u.onstart = () => setSpeaking(true);
      u.onend = () => setSpeaking(false);
      u.onerror = (e) => {
        setSpeaking(false);
        if (e.error !== 'canceled' && e.error !== 'interrupted') setError(`Speech failed: ${e.error}`);
      };
      setError(null);
      setSpeaking(true);
      window.speechSynthesis.speak(u);
    },
    [supported, voices, voiceURI, rate],
  );

  const toggle = useCallback(
    (text: string) => {
      if (speaking) stop();
      else speak(text);
    },
    [speaking, speak, stop],
  );

  return { supported, voices, speaking, error, speak, stop, toggle };
}

export type SpeechApi = ReturnType<typeof useSpeech>;
