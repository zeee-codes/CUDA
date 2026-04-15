"use client";

import { type ComponentType, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown, Cpu, LoaderCircle, Mic, MicOff, Radio, Volume2, Waves } from "lucide-react";

import { cn } from "@/lib/utils";

const DEFAULT_WS_URL = "ws://127.0.0.1:8765";
const RECONNECT_DELAY_MS = 2200;
const WAVE_BAR_COUNT = 20;

const RUNTIME_STATES = [
  "IDLE",
  "ACTIVE",
  "LISTENING",
  "THINKING",
  "EXECUTING",
  "SPEAKING"
] as const;

type RuntimeState = (typeof RUNTIME_STATES)[number];
type VisualState = RuntimeState | "DISCONNECTED";

type RealtimePayload = {
  ok?: boolean;
  error?: string;
  message?: string;
  state?: string;
  amplitude?: number;
  transcript?: string;
  response?: string;
  wake_word_enabled?: boolean;
  model?: string;
  models?: string[];
};

type StateMeta = {
  label: string;
  detail: string;
  orbClass: string;
  ringClass: string;
  glowClass: string;
  Icon: ComponentType<{ className?: string }>;
};

const STATE_META: Record<VisualState, StateMeta> = {
  IDLE: {
    label: "Idle",
    detail: "Standing by for wake phrase.",
    orbClass: "bg-gradient-to-br from-violet-400/90 via-fuchsia-500/70 to-indigo-700/90",
    ringClass: "border-violet-200/40",
    glowClass: "bg-violet-400/35",
    Icon: Radio
  },
  ACTIVE: {
    label: "Active",
    detail: "Session is open and ready.",
    orbClass: "bg-gradient-to-br from-cyan-300/90 via-sky-500/80 to-indigo-700/90",
    ringClass: "border-cyan-200/45",
    glowClass: "bg-cyan-300/35",
    Icon: Waves
  },
  LISTENING: {
    label: "Listening",
    detail: "Capturing your command.",
    orbClass: "bg-gradient-to-br from-emerald-300/95 via-teal-500/80 to-cyan-700/90",
    ringClass: "border-emerald-100/50",
    glowClass: "bg-emerald-300/40",
    Icon: Mic
  },
  THINKING: {
    label: "Thinking",
    detail: "Reasoning over your request.",
    orbClass: "bg-gradient-to-br from-amber-300/95 via-orange-500/85 to-rose-600/90",
    ringClass: "border-amber-100/50",
    glowClass: "bg-orange-300/40",
    Icon: LoaderCircle
  },
  EXECUTING: {
    label: "Executing",
    detail: "Running tools and actions.",
    orbClass: "bg-gradient-to-br from-orange-300/95 via-red-500/85 to-rose-700/90",
    ringClass: "border-orange-100/50",
    glowClass: "bg-orange-400/40",
    Icon: Cpu
  },
  SPEAKING: {
    label: "Speaking",
    detail: "Streaming response audio/text.",
    orbClass: "bg-gradient-to-br from-pink-300/95 via-fuchsia-500/80 to-violet-700/90",
    ringClass: "border-pink-100/50",
    glowClass: "bg-pink-300/40",
    Icon: Volume2
  },
  DISCONNECTED: {
    label: "Disconnected",
    detail: "Waiting for websocket link.",
    orbClass: "bg-gradient-to-br from-slate-400/70 via-slate-500/70 to-slate-700/90",
    ringClass: "border-slate-200/30",
    glowClass: "bg-slate-400/30",
    Icon: MicOff
  }
};

function normalizeState(value: string): RuntimeState | null {
  const upper = value.trim().toUpperCase();
  if ((RUNTIME_STATES as readonly string[]).includes(upper)) {
    return upper as RuntimeState;
  }
  return null;
}

function clampAmplitude(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function toModelList(models: unknown): string[] {
  if (!Array.isArray(models)) {
    return [];
  }
  return models.filter((model): model is string => typeof model === "string" && model.trim().length > 0);
}

export function CUDAControls({ className }: { className?: string }) {
  const wsUrl = useMemo(
    () => process.env.NEXT_PUBLIC_CUDA_WS_URL || DEFAULT_WS_URL,
    []
  );
  const socketRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const waveBars = useMemo(() => Array.from({ length: WAVE_BAR_COUNT }, (_, index) => index), []);

  const [connected, setConnected] = useState(false);
  const [wakeEnabled, setWakeEnabled] = useState(false);
  const [models, setModels] = useState<string[]>([]);
  const [activeModel, setActiveModel] = useState("");
  const [assistantState, setAssistantState] = useState<RuntimeState>("IDLE");
  const [amplitude, setAmplitude] = useState(0);
  const [waveLevel, setWaveLevel] = useState(0);
  const [transcript, setTranscript] = useState("");
  const [response, setResponse] = useState("");
  const [showDetails, setShowDetails] = useState(false);
  const [statusText, setStatusText] = useState("Connecting to CUDA...");
  const [updatingModel, setUpdatingModel] = useState(false);

  const applyPayload = useCallback((payload: RealtimePayload) => {
    if (typeof payload.state === "string") {
      const normalized = normalizeState(payload.state);
      if (normalized) {
        setAssistantState(normalized);
      }
    }
    if (typeof payload.amplitude === "number" && Number.isFinite(payload.amplitude)) {
      setAmplitude(clampAmplitude(payload.amplitude));
    }
    if (typeof payload.transcript === "string") {
      setTranscript(payload.transcript.trim());
    }
    if (typeof payload.response === "string") {
      setResponse(payload.response.trim());
    }
    if (typeof payload.wake_word_enabled === "boolean") {
      setWakeEnabled(payload.wake_word_enabled);
    }
    if (typeof payload.model === "string" && payload.model.trim()) {
      setActiveModel(payload.model);
    }
    if (payload.models !== undefined) {
      setModels(toModelList(payload.models));
    }
    if (typeof payload.error === "string" && payload.error.trim()) {
      setStatusText(payload.error);
      setUpdatingModel(false);
      return;
    }
    if (payload.ok) {
      if (typeof payload.model === "string" && payload.model.trim()) {
        setStatusText(`Model set to ${payload.model}`);
      } else {
        setStatusText("Settings updated.");
      }
      setUpdatingModel(false);
      return;
    }
    if (typeof payload.message === "string" && payload.message.trim()) {
      setStatusText(payload.message);
    }
  }, []);

  useEffect(() => {
    let disposed = false;

    const clearReconnectTimer = () => {
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
        reconnectTimerRef.current = null;
      }
    };

    const connect = () => {
      if (disposed) {
        return;
      }
      setStatusText("Connecting to CUDA...");
      const socket = new WebSocket(wsUrl);
      socketRef.current = socket;

      socket.onopen = () => {
        if (disposed) {
          return;
        }
        clearReconnectTimer();
        setConnected(true);
        setStatusText("Connected to CUDA.");
        socket.send(JSON.stringify({ action: "get_settings" }));
      };

      socket.onclose = () => {
        if (socketRef.current === socket) {
          socketRef.current = null;
        }
        if (disposed) {
          return;
        }
        setConnected(false);
        setUpdatingModel(false);
        setAmplitude(0);
        setStatusText("CUDA websocket disconnected. Retrying...");
        clearReconnectTimer();
        reconnectTimerRef.current = window.setTimeout(connect, RECONNECT_DELAY_MS);
      };

      socket.onerror = () => {
        if (disposed) {
          return;
        }
        setConnected(false);
        setStatusText("Unable to reach CUDA websocket. Retrying...");
      };

      socket.onmessage = (event) => {
        try {
          const parsed = JSON.parse(event.data) as unknown;
          if (!parsed || typeof parsed !== "object") {
            setStatusText("Received unexpected websocket payload.");
            return;
          }
          const packet = parsed as Record<string, unknown>;
          if (
            packet.type === "ack" &&
            packet.payload &&
            typeof packet.payload === "object"
          ) {
            applyPayload(packet.payload as RealtimePayload);
            return;
          }
          if (packet.type === "error" && typeof packet.message === "string") {
            setStatusText(packet.message);
            return;
          }
          applyPayload(packet as RealtimePayload);
        } catch {
          setStatusText("Received unexpected websocket payload.");
        }
      };
    };

    connect();

    return () => {
      disposed = true;
      clearReconnectTimer();
      const socket = socketRef.current;
      socketRef.current = null;
      socket?.close();
    };
  }, [applyPayload, wsUrl]);

  useEffect(() => {
    setWaveLevel((current) => current * 0.62 + (connected ? amplitude : 0) * 0.38);
  }, [amplitude, connected]);

  const sendControl = useCallback((payload: Record<string, unknown>) => {
    const socket = socketRef.current;
    if (!socket || socket.readyState !== WebSocket.OPEN) {
      setStatusText("CUDA websocket is not connected.");
      return;
    }
    socket.send(JSON.stringify(payload));
  }, []);

  const onWakeToggle = () => {
    if (!connected) {
      setStatusText("CUDA websocket is not connected.");
      return;
    }
    const next = !wakeEnabled;
    setWakeEnabled(next);
    setStatusText(next ? "Wake phrase enabled." : "Wake phrase disabled.");
    sendControl({ action: "set_wake_word", enabled: next });
  };

  const onModelChange = (modelName: string) => {
    if (!modelName || modelName === activeModel) {
      return;
    }
    setUpdatingModel(true);
    setStatusText(`Switching model to ${modelName}...`);
    sendControl({ action: "set_model", model: modelName });
  };

  const visualState: VisualState = connected ? assistantState : "DISCONNECTED";
  const stateMeta = STATE_META[visualState];
  const waveformStrength = clampAmplitude(connected ? waveLevel : 0);
  const selectedModel = activeModel || models[0] || "";

  return (
    <section
      className={cn(
        "w-full max-w-3xl rounded-2xl border border-violet-300/30 bg-slate-900/45 p-4 text-left backdrop-blur-md sm:p-5",
        className
      )}
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-xs uppercase tracking-[0.2em] text-violet-200">CUDA cinematic control</p>
        <span
          className={cn(
            "inline-flex items-center gap-2 rounded-full border px-3 py-1 text-[11px] font-medium uppercase tracking-[0.12em]",
            connected
              ? "border-emerald-300/60 bg-emerald-500/15 text-emerald-100"
              : "border-rose-300/45 bg-rose-500/15 text-rose-100"
          )}
        >
          <span
            className={cn(
              "h-2 w-2 rounded-full",
              connected ? "bg-emerald-200 shadow-[0_0_10px_rgba(167,243,208,0.8)]" : "bg-rose-200"
            )}
          />
          {connected ? "Live websocket" : "Disconnected"}
        </span>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-[1.15fr_0.85fr]">
        <div className="rounded-xl border border-violet-300/20 bg-slate-950/55 p-4">
          <div className="flex items-center gap-4">
            <div className="relative h-16 w-16 shrink-0">
              <div className={cn("absolute inset-0 rounded-full blur-xl", stateMeta.glowClass)} />
              <div className={cn("absolute inset-[5px] rounded-full border", stateMeta.ringClass)} />
              <div
                className={cn(
                  "CUDA-orb relative flex h-16 w-16 items-center justify-center rounded-full border border-white/15",
                  stateMeta.orbClass
                )}
              >
                <stateMeta.Icon
                  className={cn("h-5 w-5 text-white", visualState === "THINKING" && "animate-spin")}
                />
              </div>
            </div>
            <div className="min-w-0">
              <p className="text-xs uppercase tracking-[0.18em] text-violet-200/90">State</p>
              <p className="text-xl font-semibold text-slate-50">{stateMeta.label}</p>
              <p className="text-sm text-slate-300">{stateMeta.detail}</p>
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-violet-300/15 bg-slate-950/70 px-2 py-3">
            <div className="flex h-10 items-end gap-1">
              {waveBars.map((index) => {
                const center = (WAVE_BAR_COUNT - 1) / 2;
                const distance = Math.abs(index - center) / center;
                const taper = 1 - Math.min(0.95, distance);
                const intensity = waveformStrength * (0.45 + taper * 0.55);
                const scale = 0.22 + intensity * 1.9;
                return (
                  <span
                    key={index}
                    className="CUDA-wave-bar w-[4px] rounded-full bg-gradient-to-t from-violet-400/80 via-fuchsia-300/90 to-cyan-200/95"
                    style={{
                      transform: `scaleY(${scale.toFixed(3)})`,
                      opacity: 0.2 + intensity * 0.8
                    }}
                  />
                );
              })}
            </div>
            <p className="mt-2 text-xs text-slate-300">
              Input level {Math.round(waveformStrength * 100)}%
            </p>
          </div>

          <button
            type="button"
            onClick={() => setShowDetails((open) => !open)}
            aria-expanded={showDetails}
            aria-controls="CUDA-live-details"
            className={cn(
              "mt-4 inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium uppercase tracking-[0.12em] transition",
              "border-violet-300/40 bg-violet-500/10 text-violet-100 hover:bg-violet-500/20"
            )}
          >
            {showDetails ? "Hide details" : "Show details"}
            <ChevronDown className={cn("h-3.5 w-3.5 transition-transform", showDetails && "rotate-180")} />
          </button>

          <div
            id="CUDA-live-details"
            className={cn(
              "grid transition-all duration-300 ease-out",
              showDetails ? "mt-3 grid-rows-[1fr] opacity-100" : "grid-rows-[0fr] opacity-0"
            )}
          >
            <div className="min-h-0 overflow-hidden">
              <div className="space-y-3 rounded-lg border border-violet-300/15 bg-slate-900/55 p-3">
                <div className="space-y-1">
                  <p className="text-[11px] uppercase tracking-[0.14em] text-violet-200/90">Transcript</p>
                  <p className="max-h-20 overflow-y-auto text-sm text-slate-100/90">
                    {transcript || "Waiting for voice input..."}
                  </p>
                </div>
                <div className="h-px bg-violet-100/10" />
                <div className="space-y-1">
                  <p className="text-[11px] uppercase tracking-[0.14em] text-violet-200/90">Response</p>
                  <p className="max-h-24 overflow-y-auto text-sm text-slate-100/90">
                    {response || "No response streamed yet."}
                  </p>
                </div>
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-xl border border-violet-300/20 bg-slate-950/55 p-4">
          <div className="space-y-2">
            <p className="text-xs uppercase tracking-[0.18em] text-violet-200">Wake Mode</p>
            <button
              type="button"
              onClick={onWakeToggle}
              aria-pressed={wakeEnabled}
              aria-label={wakeEnabled ? "Disable wake phrase" : "Enable wake phrase"}
              disabled={!connected}
              className={cn(
                "inline-flex w-full items-center justify-center gap-2 rounded-full border px-4 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-60",
                wakeEnabled
                  ? "border-emerald-300/60 bg-emerald-500/15 text-emerald-100 hover:bg-emerald-500/25"
                  : "border-slate-500/60 bg-slate-700/30 text-slate-200 hover:bg-slate-700/45"
              )}
            >
              {wakeEnabled ? <Mic className="h-4 w-4" /> : <MicOff className="h-4 w-4" />}
              {wakeEnabled ? "Wake: OK CUDA (ON)" : "Wake: OK CUDA (OFF)"}
            </button>
          </div>

          <div className="mt-4 space-y-2">
            <label
              htmlFor="model-select"
              className="block text-xs uppercase tracking-[0.18em] text-violet-200"
            >
              LLM Model
            </label>
            <select
              id="model-select"
              className="w-full rounded-lg border border-violet-300/35 bg-slate-950/80 px-3 py-2 text-sm text-slate-100 outline-none ring-violet-400/40 transition focus:ring-2 disabled:opacity-50"
              value={selectedModel}
              onChange={(event) => onModelChange(event.target.value)}
              disabled={!connected || updatingModel || models.length === 0}
            >
              {models.length === 0 ? (
                <option value="">No models detected</option>
              ) : (
                models.map((model) => (
                  <option key={model} value={model}>
                    {model}
                  </option>
                ))
              )}
            </select>
          </div>

          <p role="status" aria-live="polite" className="mt-4 text-xs text-slate-300">
            {statusText}
          </p>
        </div>
      </div>
    </section>
  );
}

