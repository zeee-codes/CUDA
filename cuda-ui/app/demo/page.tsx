import { Sparkles } from "lucide-react";

import { BackgroundSnippets } from "@/components/ui/background-snippets";
import { CUDAControls } from "@/components/ui/cuda-controls";

export default function DemoPage() {
  return (
    <BackgroundSnippets className="min-h-screen">
      <main className="relative z-10 mx-auto flex min-h-screen w-full max-w-5xl flex-col items-center justify-center gap-8 px-6 text-center text-white">
        <div className="inline-flex items-center gap-2 rounded-full border border-violet-300/30 bg-slate-900/30 px-4 py-1.5 text-xs uppercase tracking-[0.2em] text-violet-200 backdrop-blur-sm">
          <Sparkles className="h-3.5 w-3.5" />
          CUDA UI v5
        </div>
        <h1 className="text-balance text-4xl font-semibold tracking-tight md:text-5xl">
          Adaptive cinematic controls
        </h1>
        <p className="max-w-2xl text-sm text-violet-100/80 md:text-base">
          Live assistant state, subtle waveform motion, and collapsible transcript/response details stay
          clean by default while preserving wake + model controls.
        </p>
        <CUDAControls />
      </main>
    </BackgroundSnippets>
  );
}

