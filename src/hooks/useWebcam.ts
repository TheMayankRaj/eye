import { useCallback, useEffect, useRef, useState } from 'react';

export type CameraStatus = 'off' | 'starting' | 'on' | 'error';

function describeError(err: unknown): string {
  const name = err instanceof DOMException || err instanceof Error ? err.name : '';
  switch (name) {
    case 'NotAllowedError':
    case 'SecurityError':
      return 'Camera permission was denied. Allow camera access in your browser’s site settings, then press Start camera again.';
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'No webcam was found. Connect a camera, or switch to Mouse Simulation mode.';
    case 'NotReadableError':
    case 'AbortError':
      return 'The camera is in use by another application or could not be started. Close other apps using the camera and try again.';
    default:
      return `Could not start the camera${err instanceof Error && err.message ? `: ${err.message}` : '.'}`;
  }
}

/** Webcam access with clean resource release. Frames stay on this device. */
export function useWebcam(resolution: '640x480' | '1280x720' = '1280x720') {
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [status, setStatus] = useState<CameraStatus>('off');
  const [error, setError] = useState<string | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const release = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => {
      t.onended = null;
      t.stop();
    });
    streamRef.current = null;
    setStream(null);
  }, []);

  const stop = useCallback(() => {
    release();
    setStatus('off');
    setError(null);
  }, [release]);

  const start = useCallback(async () => {
    if (streamRef.current) return;
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setStatus('error');
      setError('Camera access needs a secure context. Open the app via http://localhost or HTTPS in a modern browser.');
      return;
    }
    setStatus('starting');
    setError(null);
    try {
      const media = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: 'user',
          width: { ideal: resolution === '1280x720' ? 1280 : 640 },
          height: { ideal: resolution === '1280x720' ? 720 : 480 },
          frameRate: { ideal: 30 },
        },
        audio: false,
      });
      streamRef.current = media;
      media.getVideoTracks().forEach((track) => {
        track.onended = () => {
          release();
          setStatus('error');
          setError('The webcam was disconnected. Reconnect it and press Start camera.');
        };
      });
      setStream(media);
      setStatus('on');
    } catch (err) {
      release();
      setStatus('error');
      setError(describeError(err));
    }
  }, [release, resolution]);

  useEffect(() => release, [release]);

  return { stream, status, error, start, stop };
}
