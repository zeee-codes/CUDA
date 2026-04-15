"use client";

import { cn } from "@/lib/utils";

type AILoaderProps = {
  className?: string;
  text?: string;
};

function AILoader({ className, text = "Generating" }: AILoaderProps) {
  const letters = text.split("");

  return (
    <div className={cn("loader-wrapper", className)}>
      {letters.map((letter, index) => (
        <span
          key={`${letter}-${index}`}
          className="loader-letter"
          style={{ animationDelay: `${index * 0.08}s` }}
        >
          {letter}
        </span>
      ))}
      <div className="loader" />
    </div>
  );
}

// Keep exported name compatible with provided prompt usage.
export { AILoader as Component };
