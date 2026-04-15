import Link from "next/link";

export default function HomePage() {
  return (
    <main className="flex min-h-screen items-center justify-center bg-slate-950 px-6 text-slate-100">
      <div className="space-y-4 text-center">
        <h1 className="text-3xl font-semibold tracking-tight">CUDA UI v3</h1>
        <p className="text-sm text-slate-300">
          Structured component integration for shader background and loader demos.
        </p>
        <Link
          href="/demo"
          className="inline-flex rounded-md border border-slate-600 px-4 py-2 text-sm font-medium text-slate-100 transition hover:border-violet-400 hover:text-violet-300"
        >
          Open Demo
        </Link>
      </div>
    </main>
  );
}

