import type { ReactNode } from "react";

import { cn } from "@/lib/utils";

import ShaderBackground from "./shader-background";

type BackgroundSnippetsProps = {
  children?: ReactNode;
  className?: string;
};

export function BackgroundSnippets({ children, className }: BackgroundSnippetsProps) {
  return (
    <div className={cn("relative overflow-hidden bg-slate-950", className)}>
      <ShaderBackground />
      <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(circle_at_top,_rgba(167,139,250,0.16),_rgba(2,6,23,0.88)_55%)]" />
      {children}
    </div>
  );
}
