import { useCallback, useEffect, useRef, useState } from "react";
import { FilesetResolver, ObjectDetector } from "@mediapipe/tasks-vision";

/**
 * Fresh, strict-typed implementation
 * - React + TS + Tailwind
 * - MediaPipe Tasks ObjectDetector (EfficientDet Lite0)
 * - Shows "You passed" when a person is detected with score >= 0.90
 */
export default function PersonCheck() {
  // --- Refs (strictly typed) ---
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const detectorRef = useRef<ObjectDetector | null>(null);
  const rafRef = useRef<number | null>(null);

  // --- UI state ---
  const [ready, setReady] = useState(false);
  const [passed, setPassed] = useState(false);
  const [error, setError] = useState<string>("");
  const [screenshot, setScreenshot] = useState<string | null>(null);

  // --- Detection loop ---
  const detectLoop = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    const detector = detectorRef.current;
    if (!video || !canvas || !detector) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const frame = () => {
      // Draw current frame
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const now = performance.now();
      const result = detector.detectForVideo(video, now);

      let hasHighConfPerson = false;

      if (result?.detections) {
        for (const det of result.detections) {
          const box = det.boundingBox; // {originX, originY, width, height}
          const top = det.categories?.[0];
          const name = (top?.categoryName ?? "").toLowerCase();
          const score = top?.score ?? 0;

          // Draw bbox & label (default canvas colors)
          if (box) {
            ctx.lineWidth = 3;
            ctx.strokeStyle = "rgba(0,0,0,1)";
            ctx.strokeRect(box.originX, box.originY, box.width, box.height);

            const label = `${top?.categoryName ?? "obj"} ${(
              score * 100
            ).toFixed(0)}%`;
            ctx.font = "16px sans-serif";
            const pad = 4;
            const txtW = ctx.measureText(label).width;

            ctx.fillStyle = "rgba(255,255,255,0.85)";
            ctx.fillRect(
              box.originX,
              Math.max(0, box.originY - 22),
              txtW + pad * 2,
              20
            );
            ctx.fillStyle = "rgba(0,0,0,1)";
            ctx.fillText(
              label,
              box.originX + pad,
              Math.max(14, box.originY - 8)
            );
          }

          if (name === "person" && score >= 0.9) {
            hasHighConfPerson = true;

            //check for the screenshot
            if (!screenshot && canvas) {
              const imgData = canvas.toDataURL("image/png");
              setScreenshot(imgData);
            }
          }
        }
      }

      setPassed(hasHighConfPerson);
      rafRef.current = requestAnimationFrame(frame);
    };

    frame();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // --- Start camera ---
  const start = useCallback(async () => {
    setError("");
    setPassed(false);

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user", // For example, on mobile devices, the following will prefer the front camera (if one is available) over the rear one:
          width: { ideal: 640 },
          height: { ideal: 480 },
        },
        audio: false,
      });

      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas) return;

      video.srcObject = stream;
      await video.play();

      // Ensure canvas matches the actual video size
      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      canvas.width = w;
      canvas.height = h;

      detectLoop();
    } catch (e) {
      console.error(e);
      setError("Failed to access the camera.");
    }
  }, [detectLoop]);

  // --- Stop camera & animation ---
  const stop = useCallback(() => {
    const video = videoRef.current;
    if (video && video.srcObject instanceof MediaStream) {
      video.srcObject.getTracks().forEach((t) => t.stop());
      video.srcObject = null;
    }
    if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
  }, []);

  // --- Load model & wasm once ---
  useEffect(() => {
    let cancelled = false;

    (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          // Public CDN for wasm assets
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision/wasm"
        );

        const detector = await ObjectDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath:
              "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float16/1/efficientdet_lite0.tflite",
          },
          runningMode: "VIDEO",
          scoreThreshold: 0.5, // general threshold; we will still check 0.90 for person
        });

        if (!cancelled) {
          detectorRef.current = detector;
          setReady(true);
        }
      } catch (e) {
        console.error(e);
        if (!cancelled) setError("Failed to initialize MediaPipe models.");
      }
    })();

    return () => {
      cancelled = true;
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  // --- Cleanup on unmount (capture current refs to avoid stale warnings) ---
  useEffect(() => {
    return () => {
      // eslint-disable-next-line react-hooks/exhaustive-deps
      const videoEl = videoRef.current; // <- snapshot
      if (videoEl && videoEl.srcObject instanceof MediaStream) {
        videoEl.srcObject.getTracks().forEach((t) => t.stop());
        videoEl.srcObject = null;
      }
      if (rafRef.current != null) cancelAnimationFrame(rafRef.current);
    };
  }, []);

  return (
    <div className="min-h-screen flex flex-col items-center justify-center gap-4 bg-gray-50 p-6">
      <h1 className="text-2xl font-bold">
        MediaPipe Object Detection — Person Check
      </h1>

      <div className="relative rounded-2xl overflow-hidden shadow-lg border bg-black">
        <video
          ref={videoRef}
          className="w-[640px] h-[480px] object-cover"
          playsInline
          muted
        />
        <canvas ref={canvasRef} className="absolute inset-0" />
        {passed && (
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="px-6 py-3 rounded-xl bg-green-500 text-white text-3xl font-extrabold shadow">
              You passed
            </div>
          </div>
        )}
      </div>

      <div className="flex gap-3">
        <button
          className="px-4 py-2 rounded-xl bg-blue-600 text-white disabled:opacity-50"
          onClick={start}
          disabled={!ready}
        >
          {ready ? "Start Camera" : "Loading Model..."}
        </button>
        <button className="px-4 py-2 rounded-xl bg-gray-200" onClick={stop}>
          Stop
        </button>
      </div>

      {error && <p className="text-red-600 text-sm">{error}</p>}

      {screenshot && (
        <div className="mt-4">
          <h2 className="font-bold">Screenshot:</h2>
          <img
            src={screenshot}
            alt="Screenshot"
            className="border rounded-lg mt-2"
          />
          <a
            href={screenshot}
            download="screenshot.png"
            className="block mt-2 text-blue-600 underline"
          >
            Download Screenshot
          </a>
        </div>
      )}

      <ul className="text-sm text-gray-600 max-w-[640px] list-disc pl-5">
        <li>Model: EfficientDet Lite0 (MediaPipe).</li>
        <li>
          “You passed” condition: <code>categoryName === "person"</code> and{" "}
          <code>score ≥ 0.90</code>.
        </li>
        <li>Camera permission required.</li>
      </ul>
    </div>
  );
}
